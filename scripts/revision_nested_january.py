"""January 2024 audit with hyperparameter selection available by December 5."""
from dataclasses import asdict
import json
import pandas as pd
from run_tensor_revision import OUT,balanced_grid,run_jobs


def main():
    f=pd.read_csv(OUT/'balanced/folds.csv')
    # December 2023 target outcomes were unavailable at January's Dec 5 cutoff.
    f=f[f.month<'2023-12']
    winner=f.groupby('model').od_wape.mean().idxmin()
    cfg=next(c for c in balanced_grid() if c.name==winner)
    folder=OUT/'nested_january';folder.mkdir(parents=True,exist_ok=True)
    (folder/'selection.json').write_text(json.dumps(dict(configuration=asdict(cfg),
          tuning_targets=sorted(f.month.unique()),latest_target_end_exclusive='2023-11-29',
          cutoff='2023-12-05',note='Additional nested audit, not a pristine holdout'),indent=2))
    run_jobs([(asdict(cfg),'2024-01','nested_january',True)],'nested_january',1)


if __name__=='__main__':main()
