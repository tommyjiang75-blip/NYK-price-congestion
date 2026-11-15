"""Numerical audit of the preserved CP solver on development data only."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import rolling_tensor_backtest as old


def main():
    root = Path(__file__).resolve().parents[1]
    out = root/'outputs/tensor_revision/audit'
    out.mkdir(parents=True,exist_ok=True)
    daily = pd.read_parquet(root/'data/processed/daily_od_20zone_2021_2025.parquet')
    rows, trace = [], []
    original = old.normalize_cp
    for month in ['2023-02','2023-06','2023-10']:
        w = old.make_backtest_window(month,365)
        tensor = old.sparse_training_tensor(daily,w,20)
        graph = old.build_mobility_graph(tensor)
        actual, target = old.dense_actual(daily,w.target_start,w.target_end_exclusive,20)
        for iterations in [100,500,1500]:
            def instrument(a,b,h):
                before = old.total_loss(tensor,a,b,h,graph,0.1,1)
                a,b,h = original(a,b,h)
                after = old.total_loss(tensor,a,b,h,graph,0.1,1)
                trace.append(dict(month=month,iterations=iterations,before=before,
                                  after=after,normalization_change=after-before))
                return a,b,h
            old.normalize_cp = instrument
            model = old.fit_graph_cp(tensor,old.ModelConfig(12,0.1,1,365,101,iterations,0))
            old.normalize_cp = original
            pred = old.predict_cp(model,tensor,target,0)
            rows.append(dict(month=month,iterations=iterations,forecast='weekday',
                             objective=model.final_loss,**old.forecast_metrics(actual,pred)))
            x = old.calendar_design(tensor.dates,tensor.dates.min())
            xt = old.calendar_design(target,tensor.dates.min())
            penalty = np.eye(x.shape[1]); penalty[0,0] = 0
            c = np.linalg.solve(x.T@x+penalty,x.T@model.time_factor)
            h = np.maximum(xt@c,0)
            pred = np.einsum('ir,jr,tr->ijt',model.pickup_factor,
                             model.dropoff_factor,h,optimize=True)*tensor.value_scale
            rows.append(dict(month=month,iterations=iterations,forecast='calendar_postfit',
                             objective=model.final_loss,**old.forecast_metrics(actual,pred)))
    pd.DataFrame(rows).to_csv(out/'convergence_and_extrapolation.csv',index=False)
    pd.DataFrame(trace).to_csv(out/'normalization_trace.csv',index=False)
    rng = np.random.default_rng(7)
    a,b,h = rng.random((20,3))*100,rng.random((20,3))*.01,rng.random((365,3))
    before = old.total_loss(tensor,a,b,h,graph,.1,1)
    a,b,h = original(a,b,h)
    after = old.total_loss(tensor,a,b,h,graph,.1,1)
    summary = dict(normalization_increases=int((pd.DataFrame(trace).normalization_change>1e-10).sum()),
                   normalization_calls=len(trace),synthetic_before=before,synthetic_after=after)
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print(pd.DataFrame(rows).groupby(['iterations','forecast'])[['od_wape','daily_wape','objective']].mean())
    print(summary)


if __name__=='__main__':
    main()
