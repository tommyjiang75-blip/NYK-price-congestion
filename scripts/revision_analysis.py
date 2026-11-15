"""Summarize frozen forecasts, paired errors, and spatial counterfactual gaps."""
from itertools import product
import json
from pathlib import Path
import numpy as np
import pandas as pd
from run_tensor_revision import OUT, ROOT


def paired_difference(d):
    d=np.asarray(d)
    rng=np.random.default_rng(20261114)
    samples=d[rng.integers(0,len(d),size=(10000,len(d)))].mean(axis=1)
    starts=rng.integers(0,len(d),size=(10000,int(np.ceil(len(d)/3))))
    indices=((starts[:,:,None]+np.arange(3))%len(d)).reshape(10000,-1)[:,:len(d)]
    block_samples=d[indices].mean(axis=1)
    signs=np.asarray(list(product([-1,1],repeat=len(d))))
    p=float(np.mean(np.abs((signs*d).mean(axis=1))>=abs(d.mean())-1e-12))
    return dict(mean_difference=float(d.mean()),ci_low=float(np.quantile(samples,.025)),
                ci_high=float(np.quantile(samples,.975)),sign_flip_p=p,n_months=len(d),
                block_ci_low=float(np.quantile(block_samples,.025)),
                block_ci_high=float(np.quantile(block_samples,.975)),block_length=3)


def main():
    folder=OUT/'analysis';folder.mkdir(parents=True,exist_ok=True)
    new=pd.read_csv(OUT/'evaluation/folds.csv')
    base=pd.read_csv(OUT/'evaluation/baselines.csv')
    base=pd.concat([base,pd.read_csv(OUT/'evaluation/cp_additional_seeds.csv')])
    control=pd.read_csv(OUT/'calendar_control/evaluation.csv')
    base=pd.concat([base,control[control.month.str.startswith('2024')]])
    new['model']='structured_tensor'
    metrics=['daily_wape','origin_wape','destination_wape','od_wape','poisson_deviance_per_trip',
             'training_seconds','inference_seconds']
    monthly=pd.concat([new,base]).groupby(['model','month'])[metrics].mean().reset_index()
    monthly.to_csv(folder/'monthly_metrics.csv',index=False)
    original=monthly[monthly.month!='2024-01']
    original.groupby('model')[metrics].mean().to_csv(folder/'comparison.csv')
    january=monthly[monthly.month=='2024-01'].copy()
    january['status']='exploratory only: full-2023 hyperparameter selection exceeds December 5 cutoff; use nested_january instead'
    january.to_csv(folder/'additional_january.csv',index=False)
    pivot=original.pivot(index='month',columns='model',values='od_wape')
    paired=[dict(baseline=m,**paired_difference(pivot.structured_tensor-pivot[m]))
            for m in pivot.columns if m!='structured_tensor']
    paired=pd.DataFrame(paired).sort_values('sign_flip_p')
    paired['holm_p']=np.minimum(1,np.maximum.accumulate(paired.sign_flip_p.to_numpy()*np.arange(len(paired),0,-1)))
    paired.to_csv(folder/'paired_comparisons.csv',index=False)
    coverage=pd.read_csv(ROOT/'outputs/audited_transit_coverage/group_coverage.csv')
    rows=[]
    for stage in ['evaluation','policy']:
        paths=list((OUT/stage/'forecasts').glob('*seed101*.npz'))
        for path in paths:
            z=np.load(path); actual=z['actual'];pred=z['prediction']
            month=path.stem[-7:]
            groups={'city':np.ones((20,20),bool), 'CRZ_endpoint':np.indices((20,20)).min(axis=0)<4,
                    'outside':np.indices((20,20)).min(axis=0)>=4}
            for radius in [400,800,1200]:
                c=coverage[coverage.radius_m==radius].sort_values('group_id').coverage_class.to_numpy()
                high=c=='higher'; low=c=='lower';air=~(high|low)
                for label,mask in [('HH',high[:,None]&high),('HL',high[:,None]&low),
                                   ('LH',low[:,None]&high),('LL',low[:,None]&low),
                                   ('airport',air[:,None]|air),
                                   ('lower_any',(low[:,None]|low)&~(air[:,None]|air)),
                                   ('nonairport',~(air[:,None]|air))]:
                    groups[f'{radius}_{label}']=mask
            for i in range(20):
                mask=np.zeros((20,20),bool);mask[i,:]=True;groups[f'origin_{i+1}']=mask
                mask=np.zeros((20,20),bool);mask[:,i]=True;groups[f'destination_{i+1}']=mask
            for name,mask in groups.items():
                a=actual[mask].sum(axis=0);p=pred[mask].sum(axis=0)
                rows.append(dict(month=month,group=name,observed=a.sum(),predicted=p.sum(),
                   gap=a.sum()-p.sum(),signed_error=(p.sum()-a.sum())/max(a.sum(),1),
                   daily_wape=np.abs(p-a).sum()/max(a.sum(),1),
                   od_wape=np.abs(pred[mask]-actual[mask]).sum()/max(a.sum(),1)))
            if stage=='policy':
                i,j=np.indices((20,20))
                pd.DataFrame(dict(origin=i.ravel()+1,destination=j.ravel()+1,
                  observed=actual.sum(axis=2).ravel(),predicted=pred.sum(axis=2).ravel(),
                  gap=(actual-pred).sum(axis=2).ravel())).to_csv(folder/'policy_od.csv',index=False)
    groups=pd.DataFrame(rows)
    groups.to_csv(folder/'group_months.csv',index=False)
    summary=[]
    for name,group in groups.groupby('group'):
        h=group[group.month.between('2024-02','2024-12')]
        policy=group[group.month=='2025-02'].iloc[0]
        # Invert historical relative forecast errors, without treating them as causal CIs.
        errors=h.signed_error.to_numpy()
        low,high=np.quantile(errors,[.025,.975])
        summary.append(dict(group=name,monthly_wape=np.abs(h.gap).sum()/h.observed.sum(),
          signed_bias=(h.predicted-h.observed).sum()/h.observed.sum(),
          mean_daily_wape=h.daily_wape.mean(),mean_od_wape=h.od_wape.mean(),
          observed=policy.observed,counterfactual=policy.predicted,gap=policy.gap,
          gap_percent_forecast=100*policy.gap/max(policy.predicted,1),
          empirical_low=policy.predicted/(1+high),empirical_high=policy.predicted/(1+low)))
    pd.DataFrame(summary).to_csv(folder/'group_summary.csv',index=False)
    # Ratios and shares use matching monthly predictions, with no post-policy calibration.
    pivot_a=groups.pivot(index='month',columns='group',values='observed')
    pivot_p=groups.pivot(index='month',columns='group',values='predicted')
    composition=[]
    for month in pivot_a.index:
        a,p=pivot_a.loc[month],pivot_p.loc[month]
        row=dict(month=month,crz_relative_growth=(a.CRZ_endpoint/p.CRZ_endpoint)/(a.outside/p.outside))
        for r in [400,800,1200]:
            row[f'coverage_{r}_share_gap_pp']=100*(a[f'{r}_lower_any']/a[f'{r}_nonairport']-
                                                  p[f'{r}_lower_any']/p[f'{r}_nonairport'])
        composition.append(row)
    pd.DataFrame(composition).to_csv(folder/'composition.csv',index=False)
    # Recompute the independent occupied-time diagnostic from its daily cache.
    from analyze_policy_mechanisms import speed_placebos
    speed_placebos(pd.read_csv(ROOT/'outputs/audited_policy_mechanisms/travel_time_daily_cache.csv')).to_csv(
        folder/'travel_time.csv',index=False)
    print(pd.read_csv(folder/'comparison.csv').to_string(index=False))
    print(pd.DataFrame(summary).query("group in ['city','800_lower_any','800_LH','800_airport']").to_string(index=False))


if __name__=='__main__':
    main()
