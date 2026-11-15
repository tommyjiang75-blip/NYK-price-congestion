"""Reproducible development, frozen evaluation, and policy forecasts."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd
import rolling_tensor_backtest as old
from structured_tensor import TensorConfig, fit, predict, prepare

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/tensor_revision'
CACHE = ROOT/'data/processed/daily_od_20zone_2021_2025.parquet'


def run_one(job):
    cfg_dict, month, stage, save = job
    cfg = TensorConfig(**cfg_dict)
    daily = pd.read_parquet(CACHE)
    window = old.make_backtest_window(month, 365)
    started = time.perf_counter()
    y, dates, lag, target, future_lag = prepare(daily, window, 20, cfg.seasonal, cfg.annual_prior>0)
    model = fit(y, dates, lag, cfg, target, future_lag)
    training_seconds = time.perf_counter()-started
    started = time.perf_counter()
    pred, clipped = predict(model, target, future_lag)
    inference_seconds = time.perf_counter()-started
    actual, _ = old.dense_actual(daily, window.target_start, window.target_end_exclusive, 20)
    row = dict(asdict(cfg), model=cfg.name, month=month, stage=stage,
               **old.forecast_metrics(actual, pred), training_seconds=training_seconds,
               inference_seconds=inference_seconds, optimizer_seconds=model['fit_seconds'],
               beta=model['beta'], iterations_run=model['iterations'],
               converged=model['success'], optimizer_message=model['message'],
               initial_loss=model['objective_history'][0], final_loss=model['objective_history'][-1],
               max_loss_increase=max(np.diff(model['objective_history']), default=0.0),
               negative_fraction=clipped, parameters=model['parameters'])
    if save:
        directory = OUT/stage/'forecasts'
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory/f'{cfg.name}_seed{cfg.seed}_{month}.npz',
                            prediction=pred, actual=actual,
                            history=np.asarray(model['objective_history']),
                            a=model['a'], b=model['b'], c=model['c'], beta=model['beta'])
    return row


def run_jobs(jobs, stage, workers):
    folder = OUT/stage
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/'folds.csv'
    existing = pd.read_csv(path).to_dict('records') if path.exists() else []
    # Older exploratory stages predate optional configuration fields. Canonical
    # names prevent duplicate fits when those archived stages are resumed.
    fields=TensorConfig.__dataclass_fields__
    done = {(TensorConfig(**{k:r[k] for k in fields if k in r and pd.notna(r[k])}).name,
             r['seed'],r['month']) for r in existing}
    jobs = [j for j in jobs if (TensorConfig(**j[0]).name, j[0]['seed'], j[1]) not in done]
    rows = existing
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_one, job) for job in jobs]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            pd.DataFrame(rows).to_csv(path, index=False)
            print(f"{stage} {len(rows)}: {row['model']} {row['month']} OD={100*row['od_wape']:.3f}%", flush=True)
    frame = pd.DataFrame(rows)
    metrics = ['od_wape','daily_wape','origin_wape','destination_wape',
               'poisson_deviance_per_trip','training_seconds','inference_seconds','beta','converged']
    summary = frame.groupby('model')[metrics].mean().sort_values('od_wape')
    summary.to_csv(folder/'summary.csv')
    return frame, summary


def development_configs():
    # Declared before any revised-model evaluation on 2024 or 2025.
    configs = []
    for seasonal in [False, True]:
        for rank in [4, 8, 12, 20, 32]:
            for spatial, temporal in [(0,0), (0.001,0.001), (0.01,0.01)]:
                configs.append(TensorConfig(rank=rank, spatial=spatial, temporal=temporal,
                                            seasonal=seasonal))
    # Weighted count losses, graph sparsity, and separated priors at reference rank.
    for seasonal in [False, True]:
        for spatial, temporal, power, neighbors in [(0.001,0,0,0), (0,0.001,0,0),
                (0.001,0.001,0.5,0),(0.001,0.001,1,0),(0.001,0.001,0,5),
                (0.1,0.001,0,0),(0.001,0.1,0,0)]:
            configs.append(TensorConfig(rank=12, spatial=spatial, temporal=temporal,
                                        weight_power=power, seasonal=seasonal, graph_neighbors=neighbors))
    return configs


def refinement_configs():
    configs = []
    for rank in [8,12,20,32,48]:
        for prior in [0,0.03,0.1,0.3,1,3]:
            configs.append(TensorConfig(rank=rank,annual_prior=prior,iterations=1500))
    for spatial,temporal,power,neighbors in [(0,0,0,0),(0,0.001,0,0),
             (0.001,0,0,0),(0.01,0.001,0,0),(0.1,0.001,0,0),
             (0.001,0.01,0,0),(0.001,0.1,0,0),(0.001,0.001,0.5,0),
             (0.001,0.001,1,0),(0.001,0.001,0,5)]:
        configs.append(TensorConfig(rank=32,annual_prior=0.3,iterations=1500,
                    spatial=spatial,temporal=temporal,weight_power=power,graph_neighbors=neighbors))
    return configs


def final_grid():
    configs = []
    for nonnegative in [False,True]:
        for rank in [12,20,32,48]:
            for ridge in [0.1,1,10]:
                configs.append(TensorConfig(rank=rank,calendar_ridge=ridge,
                    nonnegative_spatial=nonnegative,iterations=2000))
    for prior in [0.003,0.01,0.03,0.1]:
        configs.append(TensorConfig(rank=32,annual_prior=prior,calendar_ridge=1,
                       nonnegative_spatial=False,iterations=2000))
    for spatial,temporal,power in [(0,0,0),(0.001,0,0),(0,0.001,0),
                                   (0.01,0.001,0),(0.1,0.001,0),
                                   (0.001,0.01,0),(0.001,0.1,0),
                                   (0.001,0.001,0.5),(0.001,0.001,1)]:
        configs.append(TensorConfig(rank=32,calendar_ridge=1,nonnegative_spatial=False,
                 iterations=2000,spatial=spatial,temporal=temporal,weight_power=power))
    return configs


def regularization_grid():
    configs = []
    for rank in [12,20,32,48]:
        for ridge in [30,100]:
            configs.append(TensorConfig(rank=rank,calendar_ridge=ridge,
                         nonnegative_spatial=False,iterations=2000))
    for spatial,temporal,power in [(0,0,0),(0.001,0,0),(0,0.001,0),
                                   (0.01,0.001,0),(0.1,0.001,0),
                                   (0.001,0.01,0),(0.001,0.1,0),
                                   (0.001,0.001,0.5),(0.001,0.001,1)]:
        configs.append(TensorConfig(rank=32,calendar_ridge=10,nonnegative_spatial=False,
                     iterations=2000,spatial=spatial,temporal=temporal,weight_power=power))
    return configs


def balanced_grid():
    configs=[]
    for rank in [8,12,20,32,48]:
        for ridge in [1,10,30]:
            configs.append(TensorConfig(rank=rank,calendar_ridge=ridge,nonnegative_spatial=False,
                           balanced_initialization=True,iterations=2000))
    for spatial,temporal,power in [(0,0,0),(0.001,0,0),(0,0.001,0),(0.01,0.001,0),
                                (0.1,0.001,0),(0.001,0.01,0),(0.001,0.1,0),
                                (0.001,0.001,0.5),(0.001,0.001,1)]:
        configs.append(TensorConfig(rank=32,calendar_ridge=10,nonnegative_spatial=False,
              balanced_initialization=True,iterations=2000,spatial=spatial,temporal=temporal,weight_power=power))
    return configs


def baseline_jobs(months, stage):
    daily = pd.read_parquet(CACHE)
    rows = []
    folder = OUT/stage/'baseline_forecasts'
    folder.mkdir(parents=True, exist_ok=True)
    for month in months:
        w = old.make_backtest_window(month, 365)
        actual, target = old.dense_actual(daily, w.target_start, w.target_end_exclusive, 20)
        preds = {}
        calls = [('annual_seasonal', lambda: old.seasonal_yoy_baseline(daily,w,20)),
                 ('weekday_mean', lambda: old.weekday_mean_baseline(daily,w,20)),
                 ('calendar_ridge',lambda: old.calendar_ridge_baseline(daily,w,20)),
                 ('graph_calendar',lambda: old.graph_calendar_ridge_baseline(daily,w,20,0.1))]
        times = {}
        for name, call in calls:
            start = time.perf_counter()
            pred = call()[0]
            times[name] = time.perf_counter()-start
            preds[name] = pred
        preds['balanced_ensemble'] = 0.3*preds['annual_seasonal']+0.7*preds['graph_calendar']
        times['balanced_ensemble'] = times['annual_seasonal']+times['graph_calendar']
        for name, pred in preds.items():
            rows.append(dict(model=name,month=month,seed=0,training_seconds=times[name],
                             **old.forecast_metrics(actual,pred)))
            np.savez_compressed(folder/f'{name}_{month}.npz', prediction=pred,actual=actual)
        for spatial, temporal, name in [(0,0,'cp_vanilla'),(0.1,0,'cp_spatial'),
                                        (0,1,'cp_temporal'),(0.1,1,'cp_both')]:
            for seed in [101,202,303]:
                cfg = old.ModelConfig(12,spatial,temporal,365,seed,100,0)
                start = time.perf_counter()
                tensor = old.sparse_training_tensor(daily,w,20)
                model = old.fit_graph_cp(tensor,cfg)
                train = time.perf_counter()-start
                start = time.perf_counter()
                pred = old.predict_cp(model,tensor,target,0)
                inference = time.perf_counter()-start
                rows.append(dict(model=name,month=month,seed=seed,training_seconds=train,
                                 inference_seconds=inference,**old.forecast_metrics(actual,pred)))
        print(f'baselines {stage} {month}',flush=True)
        pd.DataFrame(rows).to_csv(OUT/stage/'baselines.csv',index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['development','refinement','final_grid','regularization','balanced','freeze','evaluation','policy','baselines'])
    parser.add_argument('--workers',type=int,default=6)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage in ['development','refinement','final_grid','regularization','balanced']:
        configs = {'development':development_configs,'refinement':refinement_configs,
                   'final_grid':final_grid,'regularization':regularization_grid,'balanced':balanced_grid}[args.stage]()
        (OUT/f'{args.stage}_grid.json').write_text(json.dumps([asdict(c) for c in configs],indent=2))
        months = [f'2023-{m:02d}' for m in range(2,13)]
        run_jobs([(asdict(c),m,args.stage,False) for c in configs for m in months],args.stage,args.workers)
    elif args.stage == 'freeze':
        frame = pd.read_csv(OUT/'balanced/folds.csv')
        candidates = balanced_grid()
        expected = {(c.name, f'2023-{m:02d}') for c in candidates for m in range(2,13)}
        if set(zip(frame.model,frame.month)) != expected:
            raise ValueError('development grid is incomplete')
        winner = frame.groupby('model').od_wape.mean().idxmin()
        cfg = next(c for c in candidates if c.name == winner)
        freeze = dict(configuration=asdict(cfg), selection='minimum 2023 mean monthly OD WAPE',
                      timestamp_utc=datetime.now(timezone.utc).isoformat(),
                      development_sha256={s:hashlib.sha256((OUT/f'{s}/folds.csv').read_bytes()).hexdigest()
                                          for s in ['balanced']},
                      source_sha256=hashlib.sha256((ROOT/'scripts/structured_tensor.py').read_bytes()).hexdigest(),
                      evaluation_status='2024 reused benchmark; January 2024 additional target',
                      policy_outcomes_used=False)
        path = OUT/'frozen_model.json'
        if path.exists():
            raise FileExistsError('refusing to replace an existing frozen specification')
        path.write_text(json.dumps(freeze,indent=2)+'\n')
        print(json.dumps(freeze,indent=2))
    elif args.stage in ['evaluation','policy']:
        freeze = json.loads((OUT/'frozen_model.json').read_text())
        if hashlib.sha256((ROOT/'scripts/structured_tensor.py').read_bytes()).hexdigest() != freeze['source_sha256']:
            raise ValueError('model source changed after specification freeze')
        cfg = freeze['configuration']
        months = [f'2024-{m:02d}' for m in range(1,13)] if args.stage == 'evaluation' else ['2025-02']
        configs = [dict(cfg,seed=s) for s in [101,202,303]]
        run_jobs([(c,m,args.stage,True) for c in configs for m in months],args.stage,args.workers)
    else:
        baseline_jobs([f'2024-{m:02d}' for m in range(1,13)],'evaluation')
        baseline_jobs(['2025-02'],'policy')


if __name__ == '__main__':
    main()
