"""F04_probability_distance: Figure 4 - predicted probability vs distance band,
4 road-type panels, on the population-scale probability axis.

Companion to FS5_odds_ratio_distance.py (Figure S5, odds ratios): same layout
and grouping, but plots population-calibrated predicted probabilities of a post-road RADD
alert instead of odds ratios. Because the model is fitted on a 2:1
case-control subsample, its raw intercept is biased upward relative to the
true population prevalence; probabilities here use a King & Zeng (2001)
prior/intercept correction (computed in scripts/05_pixel_model.py) so the
reported values reflect real-world alert risk. Odds ratios (and their
unbiasedness) are unaffected by this correction — this figure is purely an
interpretive aid.

Curves are average adjusted predictions (predictive margins) for each
road_category x ring_label x land_status cell: forest condition, slope and
distance to settlement are left at each pixel's own *observed* value and
marginalised over, while road age is drawn from the population-weighted
observed age distribution of the cell's own road category (pre-2019 roads all
share the fixed 1 Jan 2019 reference). The target population is therefore a
standardised one: the common distribution of the other covariates combined
with each category's own follow-up time (see `compute_cell_margins` in
scripts/utils.py). These values are reported in Table S5 and Results 3.2.
Odds ratios (FS5_odds_ratio_distance.py) are unaffected by the choice of scale.

Inputs
------
  data/processed/pixel_model_probabilities_margins.csv
"""

import logging

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import pandas as pd
from utils import (
    CAT_ORDER,
    FIG_DIR,
    FIG_DPI,
    FIG_W,
    LABELS,
    LS_LABELS,
    LS_ORDER,
    LS_PALETTE,
    PROBS_MARGINS_CSV,
    RCPARAMS,
    RING_LABELS,
    RING_ORDER,
    despine,
    panel_label,
)

plt.rcParams.update(RCPARAMS)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

import numpy as np


def _draw_faceted_line_plot(axes: list, probs: pd.DataFrame) -> None:
    """Faceted line: predicted probability (%) vs distance, 3 governance lines
    per road-type facet."""
    x = np.arange(len(RING_ORDER))

    for ax, cat in zip(axes, CAT_ORDER):
        for ls in LS_ORDER:
            sub = (probs[(probs.road_category == cat) & (probs.land_status == ls)]
                   .set_index("ring_label")
                   .loc[RING_ORDER])
            ax.plot(x, sub.prob.values * 100, color=LS_PALETTE[ls], marker="o",
                     markersize=4, linewidth=1.5, label=LS_LABELS[ls], zorder=3)
            ax.fill_between(x, sub.prob_lo.values * 100, sub.prob_hi.values * 100,
                             color=LS_PALETTE[ls], alpha=0.12, zorder=2)

        ax.set_xticks(x)
        ax.set_xticklabels(RING_LABELS, rotation=40, ha="right", fontsize=6.5)
        ax.set_title(LABELS[cat], fontsize=8)
        despine(ax)

    all_ylims = [ax.get_ylim() for ax in axes]
    ymin = min(0.0, min(yl[0] for yl in all_ylims))
    ymax = max(yl[1] for yl in all_ylims)
    for ax in axes:
        ax.set_ylim(ymin, ymax)

    axes[0].set_ylabel("Predicted probability of\npost-road RADD alert (%)")
    axes[2].set_ylabel("Predicted probability of\npost-road RADD alert (%)")

    handles = [mpatches.Patch(color=LS_PALETTE[ls], label=LS_LABELS[ls]) for ls in LS_ORDER]
    axes[2].legend(handles=handles, fontsize=6.5,
                   loc="upper center", bbox_to_anchor=(1.0, -0.30),
                   ncol=3, frameon=True, framealpha=0.9, edgecolor="#cccccc")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    probs = pd.read_csv(PROBS_MARGINS_CSV)

    tau = probs["tau"].iloc[0]
    ybar = probs["ybar"].iloc[0]
    logger.info("Loaded cell-margin probabilities: tau=%.5f, ybar=%.5f", tau, ybar)

    fig, axes = plt.subplots(
        2, 2, figsize=(FIG_W, FIG_W * 0.90),
        gridspec_kw={"wspace": 0.38, "hspace": 0.55},
    )
    axes_flat = list(axes.ravel())

    _draw_faceted_line_plot(axes_flat, probs)
    for i, ax in enumerate(axes_flat):
        panel_label(ax, chr(ord("a") + i))

    fig.subplots_adjust(bottom=0.18)
    for ext in ("png", "pdf"):
        out = FIG_DIR / f"F04_probability_distance.{ext}"
        fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight", facecolor="white")
        logger.info("Saved %s", out)
    plt.close(fig)


if __name__ == "__main__":
    main()
