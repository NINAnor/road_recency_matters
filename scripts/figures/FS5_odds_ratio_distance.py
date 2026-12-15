"""FS5_odds_ratio_distance: Supplementary Figure S5 - combined OR vs distance, 4 road-type
panels. Relegated to supplementary; the main-text companion figure is
F04_probability_distance.py (predicted probabilities).

Inputs
------
  data/processed/pixel_model_coefs.csv
"""

import logging

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd
from utils import (
    CAT_ORDER,
    COEFS_CSV,
    FIG_DIR,
    FIG_DPI,
    FIG_W,
    LABELS,
    LS_LABELS,
    LS_ORDER,
    LS_PALETTE,
    RCPARAMS,
    RING_LABELS,
    RING_ORDER,
    compute_combined_ors,
    despine,
    panel_label,
)

plt.rcParams.update(RCPARAMS)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

import numpy as np


def _draw_faceted_line_plot(axes: list, coefs: pd.DataFrame) -> None:
    """Faceted line: combined OR vs distance, 3 governance lines per road-type facet."""
    combined = compute_combined_ors(coefs)
    x = np.arange(len(RING_ORDER))

    for ax, cat in zip(axes, CAT_ORDER):
        for ls in LS_ORDER:
            sub = (combined[(combined.road_category == cat) & (combined.land_status == ls)]
                   .set_index("ring_label")
                   .loc[RING_ORDER])
            ax.plot(x, sub.OR.values, color=LS_PALETTE[ls], marker="o",
                    markersize=4, linewidth=1.5, label=LS_LABELS[ls], zorder=3)
            ax.fill_between(x, sub.CI_lo.values, sub.CI_hi.values,
                            color=LS_PALETTE[ls], alpha=0.12, zorder=2)

        ax.axhline(1, color="#252525", linewidth=0.7, linestyle="--", zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels(RING_LABELS, rotation=40, ha="right", fontsize=6.5)
        ax.set_title(LABELS[cat], fontsize=8)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.1f}"))
        despine(ax)

    all_ylims = [ax.get_ylim() for ax in axes]
    ymin = min(yl[0] for yl in all_ylims)
    ymax = max(yl[1] for yl in all_ylims)
    for ax in axes:
        ax.set_ylim(ymin, ymax)

    axes[0].set_ylabel("Odds ratio vs pre-2019,\n30-100 m, undesignated")
    axes[2].set_ylabel("Odds ratio vs pre-2019,\n30-100 m, undesignated")

    handles = [mpatches.Patch(color=LS_PALETTE[ls], label=LS_LABELS[ls]) for ls in LS_ORDER]
    axes[2].legend(handles=handles, fontsize=6.5,
                   loc="upper center", bbox_to_anchor=(1.0, -0.30),
                   ncol=3, frameon=True, framealpha=0.9, edgecolor="#cccccc")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    coefs = pd.read_csv(COEFS_CSV)

    fig, axes = plt.subplots(
        2, 2, figsize=(FIG_W, FIG_W * 0.90),
        gridspec_kw={"wspace": 0.38, "hspace": 0.55},
    )
    axes_flat = list(axes.ravel())

    _draw_faceted_line_plot(axes_flat, coefs)
    for i, ax in enumerate(axes_flat):
        panel_label(ax, chr(ord("a") + i))

    fig.subplots_adjust(bottom=0.18)
    for ext in ("png", "pdf"):
        out = FIG_DIR / f"FS5_odds_ratio_distance.{ext}"
        fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight", facecolor="white")
        logger.info("Saved %s", out)
    plt.close(fig)


if __name__ == "__main__":
    main()
