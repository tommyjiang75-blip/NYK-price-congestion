"""Generate manuscript tables from frozen experiment outputs."""
from pathlib import Path
import pandas as pd
from run_tensor_revision import OUT

TABLES=OUT.parents[2]/'paper/tables'


def write(name,header,rows,alignment):
    text='\\begin{tabularx}{\\textwidth}{@{}'+alignment+'@{}}\n\\toprule\n'
    text+=' & '.join(header)+'\\\\\n\\midrule\n'
    text+='\n'.join(' & '.join(row)+'\\\\' for row in rows)
    text+='\n\\bottomrule\n\\end{tabularx}\n'
    (TABLES/name).write_text(text)


def main():
    TABLES.mkdir(parents=True,exist_ok=True)
    f=pd.read_csv(OUT/'analysis/comparison.csv').set_index('model')
    names=[('annual_seasonal','Annual seasonal'),('weekday_mean','Weekday mean'),
           ('calendar_ridge','Calendar ridge, original'),('graph_calendar','Graph calendar'),
           ('balanced_ensemble','Calendar--seasonal ensemble'),('cp_both','Original regularized CP'),
           ('tuned_calendar_ridge','Calendar ridge, retuned'),('structured_tensor','Proposed calendar CP')]
    rows=[]
    for key,label in names:
        r=f.loc[key];rows.append([label]+[f'{100*r[m]:.2f}' for m in ['daily_wape','origin_wape','destination_wape','od_wape']]
                                  +[f'{r.poisson_deviance_per_trip:.3f}'])
    write('tensor_comparison.tex',['Model','Daily','Pickup','Drop-off','OD','Deviance'],rows,'Xrrrrr')
    rows=[]
    for key,label in [('cp_vanilla','Original CP: no penalties'),('cp_spatial','Original CP: spatial'),
                       ('cp_temporal','Original CP: weekly'),('cp_both','Original CP: both')]:
        r=f.loc[key];rows.append([label,f'{100*r.daily_wape:.2f}',f'{100*r.od_wape:.2f}'])
    write('original_ablation.tex',['Original model','Daily WAPE','OD WAPE'],rows,'Xrr')
    a=pd.read_csv(OUT/'ablation/folds.csv')
    rows=[]
    for label,condition in [('No spatial penalty',(a.spatial==0)&(a.temporal>0)),
             ('No weekly penalty',(a.spatial>0)&(a.temporal==0)),
             ('Neither spatial nor weekly',(a.spatial==0)&(a.temporal==0)),
             ('Unweighted loss',a.weight_power==0),('No calendar shrinkage',a.calendar_ridge==0),
             ('Nonnegative spatial factors',a.nonnegative_spatial)]:
        r=a[condition];rows.append([label,f'{100*r.daily_wape.mean():.2f}',f'{100*r.od_wape.mean():.2f}'])
    new=pd.read_csv(OUT/'evaluation/folds.csv')
    r=new[(new.seed==101)&(new.month!='2024-01')]
    rows.append(['Full calendar CP',f'{100*r.daily_wape.mean():.2f}',f'{100*r.od_wape.mean():.2f}'])
    write('tensor_ablation.tex',['Specification','Daily WAPE','OD WAPE'],rows,'Xrr')
    g=pd.read_csv(OUT/'analysis/group_summary.csv').set_index('group')
    rows=[]
    for key,label in [('800_HH','Higher to higher'),('800_HL','Higher to lower'),
                      ('800_LH','Lower to higher'),('800_LL','Lower to lower'),
                      ('800_airport','Airport/other'),('800_lower_any','Any lower, non-airport')]:
        r=g.loc[key];rows.append([label,f'{100*r.monthly_wape:.2f}',f'{100*r.signed_bias:+.2f}',
                                f'{r.observed:,.0f}',f'{r.counterfactual:,.0f}',f'{r.gap:+,.0f}'])
    write('tensor_groups.tex',['OD class','WAPE','Bias','Observed','Forecast','Gap'],rows,'Xrrrrr')
    e=pd.read_csv(OUT/'efficiency/measurements.csv').groupby(['zones','model']).mean(numeric_only=True)
    rows=[]
    efficiency_names = dict(names, original_cp='Original regularized CP')
    for (n,model),r in e.iterrows():
        rows.append([str(n),efficiency_names.get(model,model.replace('_',' ')),
                     f'{r.fit_or_baseline_end_to_end_seconds:.3f}',
                     '--' if pd.isna(r.inference_seconds) else f'{r.inference_seconds:.4f}',
                     f'{r.process_peak_rss_mib:.0f}',f'{r.parameters:,.0f}'])
    write('tensor_efficiency.tex',['Zones','Model','Fit/E2E (s)','Infer (s)','RSS (MiB)','Parameters'],rows,'rXrrrr')


if __name__=='__main__':main()
