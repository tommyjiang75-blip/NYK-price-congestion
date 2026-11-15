"""Matched ablations and solver-budget sensitivity after specification freeze."""
import json
from run_tensor_revision import OUT,run_jobs


def main():
    cfg=json.loads((OUT/'frozen_model.json').read_text())['configuration']
    variants=[dict(cfg,spatial=0),dict(cfg,temporal=0),dict(cfg,spatial=0,temporal=0),
              dict(cfg,weight_power=0),dict(cfg,calendar_ridge=0),dict(cfg,nonnegative_spatial=True)]
    months=[f'2024-{m:02d}' for m in range(2,13)]
    run_jobs([(c,m,'ablation',False) for c in variants for m in months],'ablation',4)
    sensitivity=[dict(cfg,iterations=i,seed=s) for i in [500,2000,10000] for s in [101,202,303]]
    run_jobs([(c,m,'optimizer',True) for c in sensitivity for m in ['2023-02','2023-06','2023-10']],
             'optimizer',4)


if __name__=='__main__':main()
