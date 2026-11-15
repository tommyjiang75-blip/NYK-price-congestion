"""Verify the new experiment artifacts without relying on manuscript claims."""
import hashlib
import json
import numpy as np
import pandas as pd
from run_tensor_revision import ROOT,OUT


def main():
    checks=[]
    def verify(name,condition):
        if not bool(condition):raise AssertionError(name)
        checks.append(name)
    frozen=json.loads((OUT/'frozen_model.json').read_text())
    verify('model source unchanged since freeze',hashlib.sha256((ROOT/'scripts/structured_tensor.py').read_bytes()).hexdigest()==frozen['source_sha256'])
    for stage,hashvalue in frozen['development_sha256'].items():
        verify('development results unchanged '+stage,hashlib.sha256((OUT/f'{stage}/folds.csv').read_bytes()).hexdigest()==hashvalue)
    f=pd.read_csv(OUT/'evaluation/folds.csv')
    verify('12 targets and three seeds',len(f)==36 and f.groupby('month').size().eq(3).all())
    verify('all accepted objective steps descend',f.max_loss_increase.max()<1e-7)
    for stage in ['evaluation','policy']:
        for path in (OUT/stage/'forecasts').glob('*.npz'):
            z=np.load(path)
            verify('finite nonnegative '+path.name,np.isfinite(z['prediction']).all() and (z['prediction']>=0).all())
            if stage=='policy':verify('February sample '+path.name,z['actual'].sum()==3577512)
    g=pd.read_csv(OUT/'analysis/group_months.csv')
    for month,b in g.groupby('month'):
        b=b.set_index('group')
        for column in ['observed','predicted']:
            for radius in [400,800,1200]:
                total=sum(b.loc[f'{radius}_{c}',column] for c in ['HH','HL','LH','LL','airport'])
                verify(f'coverage conservation {month} {radius} {column}',np.isclose(total,b.loc['city',column]))
    comparison=pd.read_csv(OUT/'analysis/comparison.csv').set_index('model')
    verify('original CP reproduction',np.isclose(comparison.loc['cp_both','od_wape'],.184480128363))
    verify('ensemble reproduction',np.isclose(comparison.loc['balanced_ensemble','od_wape'],.137587915566))
    d=pd.read_csv(OUT/'distance/folds.csv')
    verify('distance categories conserve February sample',d[d.month=='2025-02'].actual_total.sum()==3577512)
    (OUT/'validation.json').write_text(json.dumps(dict(passed=len(checks),checks=checks),indent=2))
    print(len(checks),'artifact checks passed')


if __name__=='__main__':main()
