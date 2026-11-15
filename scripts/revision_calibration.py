"""Evaluate the existing rolling multiplicative calibration on new forecasts."""
import pandas as pd
from run_tensor_revision import OUT


def main():
    frame=pd.read_csv(OUT/'analysis/group_months.csv')
    frame=frame[frame.month!='2024-01']
    rows=[]
    for name,group in frame.groupby('group'):
        for row in group.sort_values('month').itertuples():
            cutoff=pd.Timestamp(row.month+'-01')-pd.Timedelta(days=27)
            prior=group[(pd.to_datetime(group.month+'-01')+pd.Timedelta(days=28)<=cutoff)&
                        (group.month<'2025-01')]
            if len(prior)<5:continue
            scale=prior.observed.sum()/prior.predicted.sum()
            rows.append(dict(group=name,month=row.month,training_targets=len(prior),scale=scale,
              actual=row.observed,raw=row.predicted,calibrated=row.predicted*scale))
    results=pd.DataFrame(rows);results.to_csv(OUT/'analysis/calibration_folds.csv',index=False)
    summaries=[]
    for name,group in results.groupby('group'):
        h=group[group.month<'2025'];p=group[group.month=='2025-02'].iloc[0]
        summaries.append(dict(group=name,n_months=len(h),raw_wape=abs(h.raw-h.actual).sum()/h.actual.sum(),
          calibrated_wape=abs(h.calibrated-h.actual).sum()/h.actual.sum(),
          raw_gap=p.actual-p.raw,calibrated_gap=p.actual-p.calibrated))
    pd.DataFrame(summaries).to_csv(OUT/'analysis/calibration_summary.csv',index=False)


if __name__=='__main__':main()
