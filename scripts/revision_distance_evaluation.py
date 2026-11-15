"""Apply the frozen tensor specification separately to distance strata."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import numpy as np
import pandas as pd
from run_tensor_revision import ROOT,OUT
from structured_tensor import TensorConfig,prepare,fit,predict
from rolling_tensor_backtest import make_backtest_window,dense_actual,forecast_metrics


def run(job):
    month,group=job
    config=TensorConfig(**json.loads((OUT/'frozen_model.json').read_text())['configuration'])
    daily=pd.read_parquet(ROOT/'data/processed/daily_od_distance_20zone_2021_2025.parquet')
    daily=daily[daily.distance==group]
    w=make_backtest_window(month,365)
    y,dates,lag,target,prior=prepare(daily,w,20,config.seasonal,config.annual_prior>0)
    model=fit(y,dates,lag,config,target,prior)
    pred,_=predict(model,target,prior)
    actual,_=dense_actual(daily,w.target_start,w.target_end_exclusive,20)
    return dict(month=month,distance=group,**forecast_metrics(actual,pred))


def main():
    months=[f'2024-{m:02d}' for m in range(2,13)]+['2025-02']
    jobs=[(m,g) for m in months for g in ['short','long','invalid']]
    rows=[]
    folder=OUT/'distance';folder.mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for f in as_completed([pool.submit(run,j) for j in jobs]):
            rows.append(f.result());pd.DataFrame(rows).to_csv(folder/'folds.csv',index=False)
    result=pd.DataFrame(rows)
    ratios=[]
    for m,g in result.groupby('month'):
        g=g.set_index('distance')
        a=g.actual_total;p=g.predicted_total
        ratios.append(dict(month=m,relative_growth=(a['short']/p['short'])/(a['long']/p['long']),
                       actual_short_share=a['short']/(a['short']+a['long']),
                       predicted_short_share=p['short']/(p['short']+p['long'])))
    pd.DataFrame(ratios).to_csv(folder/'ratios.csv',index=False)
    print(result[result.month=='2025-02'].to_string(index=False))


if __name__=='__main__':
    main()
