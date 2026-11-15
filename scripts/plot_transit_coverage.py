# Academic Figure Skill Asset Confirmation (verified against assets/figures/)
# (a) Forest/dot plot -> cross-type inherit from BarComparison/plot_comparison_Trajectory.py -> param inherit
# Source asset contains model-comparison bars, not monthly share gaps; native run is not semantically compatible.
# RULE: "native run" = load pre-rendered PNG via Image.open().ax.imshow().
# No native-run panel is used. Typography/export follow the skill baseline;
# width is 160 mm to match the conference text area instead of a journal column.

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

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/audited_transit_coverage"
LABELS = {
    "higher_to_higher": "Higher to higher",
    "higher_to_lower": "Higher to lower",
    "lower_to_higher": "Lower to higher",
    "lower_to_lower": "Lower to lower",
}


def main():
    all_data = pd.read_csv(OUTPUT / "fold_share_gaps.csv")
    data = all_data[(all_data.model == "balanced_ensemble") &
                    (all_data.radius_m == 800) & (all_data.universe == "non_airport_other")]
    assert len(data) == 48
    assert np.isfinite(data.share_gap_pp).all()
    assert data.groupby("target_month").size().eq(4).all()
    assert data.groupby("target_month").share_gap_pp.sum().abs().max() < 1e-9
    fig, ax = plt.subplots(figsize=(160 / 25.4, 72 / 25.4))
    # Reserve room for complete endpoint labels and an external legend.
    fig.subplots_adjust(left=0.25, right=0.97, bottom=0.20, top=0.78)
    ax.axvline(0, color=BLACK, linewidth=0.6, linestyle="--", alpha=0.6)
    for y, name in enumerate(LABELS):
        block = data[data.flow_class == name]
        history = block[block.target_month != "2025-02"].sort_values("target_month")
        policy = block[block.target_month == "2025-02"].share_gap_pp.item()
        assert len(history) == 11
        ax.hlines(y, history.share_gap_pp.min(), history.share_gap_pp.max(),
                  color=GREY, linewidth=1.0, zorder=1)
        ax.scatter(history.share_gap_pp, y + np.linspace(-0.11, 0.11, 11),
                   s=12, color=GREY, edgecolors="none", zorder=2,
                   label="2024 targets (11 months)" if y == 0 else None)
        ax.scatter(policy, y, s=32, color=CATEGORICAL[0], marker="D", zorder=3,
                   label="February 2025" if y == 0 else None)
        ax.annotate(f"{policy:+.2f}", (policy, y), xytext=(0, -13),
                    textcoords="offset points", ha="center", color=CATEGORICAL[0], fontsize=7)
    ax.set_yticks(range(4), LABELS.values())
    ax.set_ylim(3.5, -0.5)
    ax.set_xlim(-1.02, 0.48)
    ax.set_xlabel("Observed minus predicted share (percentage points)")
    ax.set_title("Subway coverage at origin and destination", loc="left", pad=31)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.03), ncol=2,
              borderaxespad=0, handletextpad=0.4, columnspacing=1.2)
    save_cns_figure(fig, OUTPUT / "subway_coverage_share_gaps")
    plt.close(fig)
    (OUTPUT / "figure_statistics.json").write_text(json.dumps({
        "data_source": "fold_share_gaps.csv",
        "filter": {"model": "balanced_ensemble", "radius_m": 800,
                   "universe": "non_airport_other"},
        "all_four_endpoint_combinations_shown": True,
        "all_11_historical_months_shown": True,
        "n_definition": "one dot per 28-day target, not one dot per trip",
        "historical_line": "full observed minimum to maximum; not a confidence interval",
        "vertical_offsets": "deterministic visual separation in calendar order",
        "center_statistic": "no historical average plotted",
        "test": None, "multiple_comparison_adjustment": "not applicable; descriptive plot",
        "policy_sample_non_airport_other_trips": int(data[
            data.target_month == "2025-02"].actual.sum()),
        "trips_excluded_from_conditional_universe": int(all_data[
            (all_data.model == "balanced_ensemble") & (all_data.radius_m == 800)
            & (all_data.universe == "all_trips") & (all_data.target_month == "2025-02")
            & (all_data.flow_class == "airport_or_other_endpoint")].actual.item()),
        "all_trip_analysis_available": "policy_summary.csv, universe=all_trips",
        "models_tuned_on": "eleven 2023 origins",
        "historical_evaluation": "eleven 2024 origins",
        "forecast_gap_days": 27, "target_days": 28, "retuned_for_coverage": False,
        "master_format": "vector PDF", "preview_dpi": 300,
        "figure_width_mm_before_tight_export": 160,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
