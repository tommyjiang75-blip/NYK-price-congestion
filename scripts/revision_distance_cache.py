"""Aggregate distance-stratified OD counts without changing the main sample."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from rolling_tensor_backtest import DEFAULT_MAPPING

ROOT = Path(__file__).resolve().parents[1]


def aggregate(month):
    mapping = pd.read_csv(DEFAULT_MAPPING).sort_values('LocationID').aggregated_group_id.to_numpy()-1
    raw = pd.read_parquet(ROOT/f'data/raw/yellow_tripdata_{month}.parquet',
                         columns=['tpep_pickup_datetime','PULocationID','DOLocationID','trip_distance'])
    date = pd.to_datetime(raw.tpep_pickup_datetime,errors='coerce')
    start = pd.Period(month).start_time
    valid = (date.ge(start)&date.lt(start+pd.offsets.MonthBegin()) &
             raw.PULocationID.between(1,265)&raw.DOLocationID.between(1,265))
    raw = raw.loc[valid]
    distance = pd.to_numeric(raw.trip_distance,errors='coerce').to_numpy()
    group = np.select([np.isfinite(distance)&(distance>0)&(distance<=1),
                       np.isfinite(distance)&(distance>1)],['short','long'],default='invalid')
    frame = pd.DataFrame(dict(date=date.loc[valid].dt.floor('D').to_numpy(),
             pickup=mapping[raw.PULocationID.astype(int).to_numpy()-1],
             dropoff=mapping[raw.DOLocationID.astype(int).to_numpy()-1],distance=group))
    return frame.groupby(['date','pickup','dropoff','distance']).size().rename('trips').reset_index()


def main():
    path = ROOT/'data/processed/daily_od_distance_20zone_2021_2025.parquet'
    if path.exists():
        print('cache exists; retained',path)
        return
    months = [str(m) for m in pd.period_range('2021-01','2025-02',freq='M')]
    parts=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for month,frame in zip(months,pool.map(aggregate,months)):
            parts.append(frame)
            print(month,int(frame.trips.sum()),flush=True)
    result = pd.concat(parts,ignore_index=True)
    original = pd.read_parquet(ROOT/'data/processed/daily_od_20zone_2021_2025.parquet')
    keys = ['date','pickup','dropoff']
    collapsed = result.groupby(keys).trips.sum().sort_index()
    pd.testing.assert_series_equal(collapsed,original.set_index(keys).trips.sort_index(),
                                   check_dtype=False,check_index_type=False)
    result.to_parquet(path,index=False)
    print('count conservation passed',int(result.trips.sum()))


if __name__=='__main__':
    main()
