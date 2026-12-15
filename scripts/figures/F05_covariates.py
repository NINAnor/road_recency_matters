"""F05_covariates: Figure 5 - average adjusted predictions (predictive margins)
of post-road RADD alert probability for individual covariates, on the
population-scale probability axis. Predictions marginalise over the observed
distribution of every other covariate and over the two-way interactions of
road category, distance band and land designation (see
`compute_marginal_effects` in scripts/utils.py).

Land designation is not shown as a standalone panel because its effect
depends on road type and distance; it is shown in Figure 4
(F04_probability_distance.py) and Figure S5 (FS5_odds_ratio_distance.py).
This figure covers the four covariates whose
effects are adequately summarised by their marginal (population-averaged)
shape: road age, slope, distance to settlement, and forest condition.

Layout: 2x2 grid — (a) road age, (b) slope, (c) distance to settlement,
(d) forest condition.

Inputs
------
  data/processed/pixel_model_marginal_effects.csv
"""

import logging

import matplotlib.pyplot as plt
import pandas as pd
from utils import (
    FIG_DIR,
    FIG_DPI,
    FIG_W,
    MARGINS_CSV,
    RCPARAMS,
    TMF_COLORS,
    TMF_LABELS,
    TMF_ORDER,
    despine,
    panel_label,
)

plt.rcParams.update(RCPARAMS)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

LINE_COLOR = "#2A4D69"


def _draw_continuous(ax: plt.Axes, margins: pd.DataFrame, predictor: str,
                      xlabel: str, x_scale: float = 1.0) -> None:
    """Line + 95% CI band for a continuous predictor's marginal effect."""
    sub = margins[margins.predictor == predictor].sort_values("x_value")
    x = sub["x_value"].values * x_scale
    y = sub["prob"].values * 100
    lo = sub["prob_lo"].values * 100
    hi = sub["prob_hi"].values * 100

    ax.plot(x, y, color=LINE_COLOR, linewidth=1.6, zorder=3)
    ax.fill_between(x, lo, hi, color=LINE_COLOR, alpha=0.18, zorder=2)
    ax.set_xlabel(xlabel)
    despine(ax)


def _draw_categorical(ax: plt.Axes, margins: pd.DataFrame, predictor: str,
                       order: list, palette: dict, labels: dict) -> None:
    """Points + whiskers for a categorical predictor's marginal effect."""
    sub = margins[margins.predictor == predictor].set_index("level").loc[order]
    x = range(len(order))
    y = sub["prob"].values * 100
    lo = y - sub["prob_lo"].values * 100
    hi = sub["prob_hi"].values * 100 - y

    colors = [palette[lvl] for lvl in order]
    for xi, yi, l, h, c in zip(x, y, lo, hi, colors):
        ax.errorbar(xi, yi, yerr=[[l], [h]], fmt="o", color=c,
                    markersize=5, capsize=3, linewidth=1.4, zorder=3)

    ax.set_xticks(list(x))
    ax.set_xticklabels([labels[lvl] for lvl in order], fontsize=7.5)
    ax.set_xlim(-0.5, len(order) - 0.5)
    despine(ax)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    margins = pd.read_csv(MARGINS_CSV)

    tau = margins["tau"].iloc[0]
    ybar = margins["ybar"].iloc[0]
    logger.info("Loaded marginal effects: tau=%.5f, ybar=%.5f", tau, ybar)

    fig, axes = plt.subplots(2, 2, figsize=(FIG_W, FIG_W * 0.82))
    ax_age, ax_slope = axes[0, 0], axes[0, 1]
    ax_dist, ax_tmf = axes[1, 0], axes[1, 1]
    fig.subplots_adjust(hspace=0.4, wspace=0.32)

    _draw_continuous(ax_age, margins, "road_age", "Road age (years)")
    ax_age.set_xlim(left=margins.loc[margins.predictor == "road_age", "x_value"].min())
    _draw_continuous(ax_slope, margins, "slope", "Slope (degrees)")
    _draw_continuous(ax_dist, margins, "dist_to_settlement_net",
                      "Distance to settlement (km, network median)", x_scale=1 / 1000)

    _draw_categorical(ax_tmf, margins, "tmf_class_3", TMF_ORDER, TMF_COLORS, TMF_LABELS)
    ax_tmf.set_xlabel("Forest condition (TMF)")

    ax_age.set_ylabel("Predicted probability of\npost-road RADD alert (%)")
    ax_dist.set_ylabel("Predicted probability of\npost-road RADD alert (%)")

    for ax, letter in zip([ax_age, ax_slope, ax_dist, ax_tmf], "abcd"):
        panel_label(ax, letter)

    for ext in ("png", "pdf"):
        out = FIG_DIR / f"F05_covariates.{ext}"
        fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight", facecolor="white")
        logger.info("Saved %s", out)
    plt.close(fig)


if __name__ == "__main__":
    main()
