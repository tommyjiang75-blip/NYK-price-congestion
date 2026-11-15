# Academic Figure Skill Asset Confirmation (verified against assets/figures/)
# (a,b) LineTrend/plot_sweep.py -> param inherit
# The asset uses hard-coded molecular outcomes; data and panel meanings differ.
# Inherit solid lines, circle markers, alpha=0.8, and aligned sweep panels.
# Conference width is 160 mm; the journal-specific 183 mm default does not apply.
# Academic Figure Skill Typography Baseline — COPY VERBATIM, place at TOP of script
import matplotlib as mpl
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans"],
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 8,
    "figure.titlesize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
})
# Academic Figure Skill Nature/Cell/Science Color Palette -- COPY VERBATIM
CATEGORICAL = ["#2166AC", "#B2182B", "#1B7837", "#F1A340", "#762A83", "#666666"]
CATEGORICAL_EXTENDED = [
    "#2166AC", "#B2182B", "#1B7837", "#F1A340", "#762A83", "#666666",
    "#4393C3", "#D6604D", "#5AAE61", "#B35806", "#9970AB", "#999999",
]
DIVERGING   = ["#2166AC", "#F7F7F7", "#B2182B"]
SEQUENTIAL  = ["#F7FBFF", "#6BAED6", "#08306B"]
ACCENT_RED  = "#B2182B"
GREY        = "#999999"
BLACK       = "#222222"
# Academic Figure Skill Export Baseline — COPY VERBATIM
mpl.rcParams.update({
    "pdf.fonttype": 42,         # TrueType font embedding
    "svg.fonttype": "none",     # editable text in SVG
    "savefig.bbox": "tight",    # trim whitespace
    "savefig.dpi": 300,
})

def save_cns_figure(fig, filename):
    """Standard Academic Figure Skill export: vector PDF + 300dpi PNG preview."""
    fig.savefig(f"{filename}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(f"{filename}.png", bbox_inches="tight", dpi=300)


import json
from pathlib import Path

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd



import json
from pathlib import Path
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from run_tensor_revision import OUT

FIG=OUT/'figures'
PAPER=OUT.parents[2]/'paper/figures'

def export(fig,name):
    save_cns_figure(fig,FIG/name)
    save_cns_figure(fig,PAPER/name)
    plt.close(fig)

def main():
    FIG.mkdir(parents=True,exist_ok=True);PAPER.mkdir(parents=True,exist_ok=True)
    monthly=pd.read_csv(OUT/'analysis/monthly_metrics.csv')
    monthly=monthly[monthly.month!='2024-01']
    development=pd.read_csv(OUT/'balanced/folds.csv')
    rank=development[(development.calendar_ridge==10)&(development.spatial==.001)&
          (development.temporal==.001)&(development.weight_power==0)]
    rank=rank.groupby('rank')[['od_wape','daily_wape']].mean()
    fig,axes=plt.subplots(1,2,figsize=(160/25.4,61/25.4))
    fig.subplots_adjust(left=.08,right=.98,bottom=.22,top=.75,wspace=.35)
    for metric,label,color,marker in [('od_wape','OD',CATEGORICAL[0],'o'),
                                      ('daily_wape','Daily',CATEGORICAL[1],'s')]:
        axes[0].plot(rank.index,100*rank[metric],marker=marker,linewidth=1.2,ms=3,alpha=.8,color=color,label=label)
    axes[0].set(xlabel='CP rank (2023 development)',ylabel='Mean WAPE (%)')
    axes[0].set_xticks(rank.index)
    axes[0].legend(loc='lower left',bbox_to_anchor=(0,1.02),ncol=2)
    for name,label,color,marker in [('cp_both','Original CP',GREY,'^'),
             ('structured_tensor','Calendar CP',CATEGORICAL[0],'o'),
             ('balanced_ensemble','Ensemble',CATEGORICAL[1],'s')]:
        d=monthly[monthly.model==name].sort_values('month')
        assert len(d)==11 and np.isfinite(d.od_wape).all()
        axes[1].plot(range(2,13),100*d.od_wape,marker=marker,linewidth=1.1,ms=2.7,color=color,label=label)
    axes[1].set(xlabel='2024 target month',ylabel='OD WAPE (%)',xticks=[2,4,6,8,10,12])
    axes[1].legend(loc='lower left',bbox_to_anchor=(-.13,1.02),ncol=2,fontsize=7)
    for ax,label in zip(axes,['a','b']):
        ax.text(-.16,1.25,label,transform=ax.transAxes,fontweight='bold',fontsize=9)
    export(fig,'tensor_validation')

    frame=pd.read_csv(OUT/'analysis/group_months.csv')
    frame=frame[frame.month!='2024-01']
    observed=frame.pivot(index='month',columns='group',values='observed')
    pred=frame.pivot(index='month',columns='group',values='predicted')
    fig,ax=plt.subplots(figsize=(160/25.4,65/25.4))
    fig.subplots_adjust(left=.23,right=.96,bottom=.21,top=.79)
    ax.axvline(0,color=BLACK,linewidth=.6,linestyle='--')
    for index,(key,label) in enumerate([('HH','Higher to higher'),('HL','Higher to lower'),
                                       ('LH','Lower to higher'),('LL','Lower to lower')]):
        gap=100*(observed['800_'+key]/observed['800_nonairport']-pred['800_'+key]/pred['800_nonairport'])
        h=gap[gap.index!='2025-02'];p=gap.loc['2025-02']
        assert len(h)==11
        ax.hlines(index,h.min(),h.max(),color=GREY,linewidth=1)
        ax.scatter(h,index+np.linspace(-.1,.1,len(h)),s=11,color=GREY,
                   label='2024 monthly errors' if index==0 else None)
        ax.scatter([p],[index],s=28,color=CATEGORICAL[0],marker='D',
                   label='February 2025 gap' if index==0 else None)
        ax.annotate(f'{p:+.2f}',(p,index),xytext=(0,-13),textcoords='offset points',ha='center',fontsize=7)
    ax.set_yticks(range(4),['Higher to higher','Higher to lower','Lower to higher','Lower to lower'])
    ax.set_ylim(3.8,-.5);ax.set_xlabel('Observed minus forecast share (percentage points)')
    ax.legend(loc='lower left',bbox_to_anchor=(0,1.04),ncol=2)
    export(fig,'tensor_coverage')

    od=pd.read_csv(OUT/'analysis/policy_od.csv')
    fig,ax=plt.subplots(figsize=(160/25.4,112/25.4))
    gap=od.pivot(index='origin',columns='destination',values='gap')/1000
    bound=np.abs(gap.to_numpy()).max()
    im=ax.imshow(gap,cmap=LinearSegmentedColormap.from_list('signed',DIVERGING),vmin=-bound,vmax=bound)
    ax.set(xticks=range(20),yticks=range(20),xticklabels=range(1,21),yticklabels=range(1,21),
           xlabel='Destination group',ylabel='Origin group')
    fig.colorbar(im,ax=ax,label='Observed minus forecast (thousand trips)',fraction=.05,pad=.04)
    fig.tight_layout();export(fig,'tensor_spatial_od')

    efficiency=pd.read_csv(OUT/'efficiency/measurements.csv')
    fig,axes=plt.subplots(1,2,figsize=(160/25.4,65/25.4))
    for name,label,color,marker in [('structured_tensor','Calendar CP',CATEGORICAL[0],'o'),
           ('original_cp','Original CP',GREY,'^'),('balanced_ensemble','Ensemble',CATEGORICAL[1],'s')]:
        d=efficiency[efficiency.model==name].groupby('zones').mean(numeric_only=True)
        axes[0].plot(d.index,d.fit_or_baseline_end_to_end_seconds,label=label,color=color,marker=marker,ms=3)
        axes[1].plot(d.index,d.parameters,label=label,color=color,marker=marker,ms=3)
    axes[0].set(xlabel='Zones',ylabel='Fit / baseline end-to-end time (s, log)',yscale='log')
    axes[1].set(xlabel='Zones',ylabel='Stored model parameters (log)',yscale='log')
    axes[0].legend(loc='lower left',bbox_to_anchor=(0,1.02),ncol=3,fontsize=7)
    fig.tight_layout();export(fig,'tensor_efficiency')
    fig,axes=plt.subplots(1,2,figsize=(160/25.4,65/25.4))
    d=development[(development['rank']==32)&(development.spatial==.001)&
                  (development.temporal==.001)&(development.weight_power==0)]
    d=d.groupby('calendar_ridge').od_wape.mean()
    axes[0].plot(d.index,100*d,marker='o',ms=3,color=CATEGORICAL[0])
    axes[0].set(xlabel='Calendar penalty',ylabel='2023 OD WAPE (%)',xscale='log')
    for column,other,label,color,marker in [('spatial','temporal','Spatial',CATEGORICAL[0],'o'),
                           ('temporal','spatial','Weekly',CATEGORICAL[1],'s')]:
        d=development[(development['rank']==32)&(development.calendar_ridge==10)&
                       (development[other]==.001)&(development.weight_power==0)]
        d=d.groupby(column).od_wape.mean()
        axes[1].plot(d.index,100*d,marker=marker,ms=3,color=color,label=label)
    axes[1].set_xscale('symlog',linthresh=.001)
    axes[1].set(xlabel='Regularization weight',ylabel='2023 OD WAPE (%)')
    for ax in axes:
        ax.set_ylim(13.9, 15.5)
    axes[1].legend(loc='lower left',bbox_to_anchor=(0,1.02),ncol=2)
    fig.tight_layout();export(fig,'tensor_regularization')
    fig,ax=plt.subplots(figsize=(160/25.4,65/25.4))
    for key,label,color,marker in [('HH','Higher to higher',CATEGORICAL[0],'o'),
        ('HL','Higher to lower',CATEGORICAL[1],'s'),('LH','Lower to higher',CATEGORICAL[4],'^'),
        ('LL','Lower to lower',CATEGORICAL[3],'D'),('airport','Airport/other',GREY,'x')]:
        d=frame[(frame.group=='800_'+key)&(frame.month!='2025-02')].sort_values('month')
        assert len(d)==11
        ax.plot(range(2,13),100*d.signed_error,color=color,marker=marker,ms=3,label=label)
    ax.axhline(0,color=BLACK,linewidth=.5,linestyle='--')
    ax.set(xlabel='2024 target month',ylabel='(Forecast - observed) / observed (%)')
    ax.legend(loc='lower left',bbox_to_anchor=(0,1.02),ncol=3,fontsize=7)
    fig.tight_layout();export(fig,'tensor_subgroup_errors')
    report=dict(target='CASPT & TransitData 2027, 160 mm text width',
      source_data='outputs/tensor_revision/{balanced,analysis,efficiency}',
      n='11 monthly targets; new-model monthly metrics average three seed-specific errors, not forecasts',
      rank_curve='All five ranks at fixed ridge 10, spatial/weekly .001, unweighted loss; selected weighted model is reported separately',
      intervals='Coverage lines span the eleven historical errors; not confidence intervals',
      significance='No significance markers; paired month comparisons are in analysis/paired_comparisons.csv',
      filtering='January additional target reported separately; no original monthly target or OD pair omitted',
      baseline='Existing balanced ensemble and five-seed original CP',
      design='Semantic colors plus marker shapes; vector PDF and 300 dpi PNG',
      visual_review='Reviewed at submission width: labels, legends, clipping, signed scales, and all six figures; main PDF reviewed page by page',
      data_integrity='All 400 OD pairs shown; low-variance sensitivity results retained without artificial amplification')
    (FIG/'figure_statistics.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':main()
