"""Complete five-seed original CP comparisons without rerunning finished fits."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import time
import pandas as pd
from run_tensor_revision import ROOT,OUT,CACHE
import rolling_tensor_backtest as old


def run(job):
    month,name,s,t,seed=job
    daily=pd.read_parquet(CACHE);w=old.make_backtest_window(month,365)
    actual,target=old.dense_actual(daily,w.target_start,w.target_end_exclusive,20)
    start=time.perf_counter();tensor=old.sparse_training_tensor(daily,w,20)
    model=old.fit_graph_cp(tensor,old.ModelConfig(12,s,t,365,seed,100,0))
    train=time.perf_counter()-start;start=time.perf_counter()
    pred=old.predict_cp(model,tensor,target,0);inference=time.perf_counter()-start
    return dict(model=name,month=month,seed=seed,training_seconds=train,inference_seconds=inference,
                **old.forecast_metrics(actual,pred))


def main():
    path=OUT/'evaluation/cp_additional_seeds.csv'
    rows=pd.read_csv(path).to_dict('records') if path.exists() else []
    done={(r['month'],r['model'],r['seed']) for r in rows}
    jobs=[(f'2024-{m:02d}',name,s,t,seed) for m in range(2,13)
          for name,s,t in [('cp_vanilla',0,0),('cp_spatial',.1,0),('cp_temporal',0,1),('cp_both',.1,1)]
          for seed in [404,505] if (f'2024-{m:02d}',name,seed) not in done]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for f in as_completed([pool.submit(run,j) for j in jobs]):
            rows.append(f.result());pd.DataFrame(rows).to_csv(path,index=False)
    print('completed',len(rows),'additional CP fits')


if __name__=='__main__':main()
