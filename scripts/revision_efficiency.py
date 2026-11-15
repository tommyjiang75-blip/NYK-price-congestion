"""Serial timing and isolated-process peak RSS measurements on pre-policy data."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from run_tensor_revision import ROOT,OUT
import rolling_tensor_backtest as old
from structured_tensor import TensorConfig,prepare,fit,predict,design


def worker(n,method,repeat):
    cfg=TensorConfig(**json.loads((OUT/'frozen_model.json').read_text())['configuration'])
    if n==20:
        daily=pd.read_parquet(ROOT/'data/processed/daily_od_20zone_2021_2025.parquet')
    else:
        # Contiguous TLC IDs are merged only for the scaling benchmark, not policy analysis.
        daily=pd.read_parquet(ROOT/'data/processed/daily_od_265zone_2022_2025.parquet')
        daily=daily[(daily.date>='2022-01-01')&(daily.date<'2024-03-01')].copy()
        daily['pickup']=(daily.pickup.astype(int)*n//265)
        daily['dropoff']=(daily.dropoff.astype(int)*n//265)
        daily=daily.groupby(['date','pickup','dropoff'],as_index=False).trips.sum()
    w=old.make_backtest_window('2024-02',365)
    started=time.perf_counter()
    inference=float('nan')
    if method=='structured_tensor':
        y,dates,lag,target,prior=prepare(daily,w,n,cfg.seasonal,cfg.annual_prior>0)
        model=fit(y,dates,lag,cfg,target,prior)
        training=time.perf_counter()-started
        started=time.perf_counter();pred,_=predict(model,target,prior);inference=time.perf_counter()-started
        parameters=cfg.rank*(2*n+15)
    elif method=='original_cp':
        t=old.sparse_training_tensor(daily,w,n)
        model=old.fit_graph_cp(t,old.ModelConfig(12,.1,1,365,101,100,0))
        training=time.perf_counter()-started
        target=pd.date_range(w.target_start,periods=28)
        started=time.perf_counter();pred=old.predict_cp(model,t,target,0);inference=time.perf_counter()-started
        parameters=12*(2*n+365)
    elif method=='tuned_calendar_ridge':
        y,dates=old.dense_actual(daily,w.training_start,w.cutoff,n)
        x=design(dates,dates.min());penalty=np.eye(15)*10;penalty[0,0]=0
        coefficients=np.linalg.solve(x.T@x+penalty,x.T@np.moveaxis(y,2,0).reshape(365,-1))
        training=time.perf_counter()-started;started=time.perf_counter()
        target=pd.date_range(w.target_start,periods=28)
        pred=np.moveaxis(np.maximum(design(target,dates.min())@coefficients,0).reshape(28,n,n),0,2)
        inference=time.perf_counter()-started;parameters=15*n*n
    elif method=='calendar_ridge':
        pred=old.calendar_ridge_baseline(daily,w,n)[0]
        training=time.perf_counter()-started;parameters=16*n*n
    else:
        g=old.graph_calendar_ridge_baseline(daily,w,n,.1)[0]
        s=old.seasonal_yoy_baseline(daily,w,n)[0]
        pred=.3*s+.7*g
        training=time.perf_counter()-started;parameters=16*n*n
    actual,_=old.dense_actual(daily,w.target_start,w.target_end_exclusive,n)
    return dict(zones=n,model=method,repeat=repeat,fit_or_baseline_end_to_end_seconds=training,
      inference_seconds=inference,parameters=parameters,dense_tensor_entries=n*n*365,
      output_bytes=pred.nbytes,process_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
      **old.forecast_metrics(actual,pred))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--worker',action='store_true')
    parser.add_argument('--zones',type=int);parser.add_argument('--model');parser.add_argument('--repeat',type=int,default=0)
    args=parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args.zones,args.model,args.repeat)));return
    folder=OUT/'efficiency';folder.mkdir(parents=True,exist_ok=True)
    path=folder/'measurements.csv'
    rows=pd.read_csv(path).to_dict('records') if path.exists() else []
    done={(r['zones'],r['model'],r['repeat']) for r in rows}
    for n in [20,53,133,265]:
        for method in ['structured_tensor','calendar_ridge','balanced_ensemble','original_cp','tuned_calendar_ridge']:
            for repeat in range(3 if n==20 else 1):
                if (n,method,repeat) in done:continue
                command=[sys.executable,__file__,'--worker','--zones',str(n),'--model',method,'--repeat',str(repeat)]
                result=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,check=True)
                row=json.loads(result.stdout);rows.append(row)
                pd.DataFrame(rows).to_csv(path,index=False)
                print(n,method,round(row['fit_or_baseline_end_to_end_seconds'],3),flush=True)


if __name__=='__main__':main()
