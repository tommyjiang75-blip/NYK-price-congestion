"""Tune a full-coefficient calendar control with the same feature design."""
import json
import time
import numpy as np
import pandas as pd
from run_tensor_revision import ROOT,OUT,CACHE
from structured_tensor import design
from rolling_tensor_backtest import make_backtest_window,dense_actual,forecast_metrics


def forecast(daily,month,ridge):
    w=make_backtest_window(month,365)
    y,dates=dense_actual(daily,w.training_start,w.cutoff,20)
    target=pd.date_range(w.target_start,periods=28)
    x=design(dates,dates.min());xt=design(target,dates.min())
    d=np.eye(x.shape[1])*ridge;d[0,0]=0
    c=np.linalg.solve(x.T@x+d,x.T@np.moveaxis(y,2,0).reshape(len(dates),-1))
    return np.moveaxis(np.maximum(xt@c,0).reshape(28,20,20),0,2)


def main():
    folder=OUT/'calendar_control';folder.mkdir(parents=True,exist_ok=True)
    daily=pd.read_parquet(CACHE)
    rows=[]
    for ridge in [.1,1,10,30,100]:
        for month in [f'2023-{m:02d}' for m in range(2,13)]:
            w=make_backtest_window(month,365)
            actual,_=dense_actual(daily,w.target_start,w.target_end_exclusive,20)
            rows.append(dict(ridge=ridge,month=month,**forecast_metrics(actual,forecast(daily,month,ridge))))
    frame=pd.DataFrame(rows);frame.to_csv(folder/'development.csv',index=False)
    ridge=float(frame.groupby('ridge').od_wape.mean().idxmin())
    (folder/'frozen.json').write_text(json.dumps(dict(ridge=ridge,selection='2023 mean OD WAPE')))
    rows=[]
    for month in [f'2024-{m:02d}' for m in range(1,13)]+['2025-02']:
        w=make_backtest_window(month,365)
        actual,_=dense_actual(daily,w.target_start,w.target_end_exclusive,20)
        start=time.perf_counter();pred=forecast(daily,month,ridge);elapsed=time.perf_counter()-start
        rows.append(dict(model='tuned_calendar_ridge',month=month,seed=0,ridge=ridge,
                         training_seconds=elapsed,**forecast_metrics(actual,pred)))
    pd.DataFrame(rows).to_csv(folder/'evaluation.csv',index=False)
    print('selected calendar ridge',ridge)


if __name__=='__main__':main()
