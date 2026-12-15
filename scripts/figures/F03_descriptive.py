"""F03_descriptive: Figure 3 - 6-panel descriptive figure (uniform pre-sample).

Panels:
  (a) Alert-rate heatmap (road type x distance band)
  (b) TMF forest condition at the end of 2018
  (c) Alert rate by road type and land designation
  (d-f) Annual alert rate by distance band and year since detection, for
        pioneer, proximate and reopening roads (see time_since_detection.py)

The road-length panel moved to Supplementary Figure S2 (FS2_road_datasets.py).

Inputs
------
  data/processed/pixel_presample.parquet
"""

import logging
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from utils import (
    CAT_ORDER,
    FIG_DIR,
    FIG_DPI,
    FIG_W,
    LABELS,
    LS_ORDER,
    LS_PALETTE,
    PIXEL_PRESAMPLE,
    RCPARAMS,
    RING_LABELS,
    RING_ORDER,
    TMF_COLORS,
    TMF_ORDER,
    derive_features,
    despine,
)

warnings.filterwarnings("ignore")
plt.rcParams.update(RCPARAMS)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)


def _draw_heatmap(ax: plt.Axes, df: pd.DataFrame) -> None:
    """Empirical alert rate (%) by road_category x ring."""
    hm = (df.groupby(["road_category", "ring_label"])["alert_post"]
          .mean()
          .unstack()[RING_ORDER]
          .reindex(CAT_ORDER) * 100)
    counts = (df.groupby(["road_category", "ring_label"])
              .size().unstack()[RING_ORDER].reindex(CAT_ORDER))

    vmax = np.nanmax(hm.values)
    im = ax.imshow(hm.values, aspect="auto", cmap="OrRd", vmin=0, vmax=vmax)

    for i in range(len(CAT_ORDER)):
        for j in range(len(RING_ORDER)):
            val = hm.values[i, j]
            n   = counts.values[i, j] if not np.isnan(counts.values[i, j]) else 0
            if np.isnan(val) or n < 20:
                ax.text(j, i, "-", ha="center", va="center", fontsize=7, color="#aaaaaa")
                continue
            txt_col = "white" if val > vmax * 0.65 else "#252525"
            ax.text(j, i, f"{val:.1f}",
                    ha="center", va="center", fontsize=5,
                    color=txt_col, fontweight="bold")

    ax.set_xticks(range(len(RING_ORDER)))
    ax.set_xticklabels(RING_LABELS, rotation=40, ha="right")
    ax.set_yticks(range(len(CAT_ORDER)))
    ax.set_yticklabels([LABELS[c] for c in CAT_ORDER])
    ax.set_xlabel("Distance band from road (m)")
    ax.set_title("Alert rate (%) by road\ntype and distance")

    cb = plt.colorbar(im, ax=ax, shrink=0.75, pad=0.03, aspect=15)
    cb.ax.tick_params(labelsize=6)


def _draw_tmf_composition(ax: plt.Axes, df: pd.DataFrame) -> None:
    """100% stacked bars - TMF class by road_category."""
    comp = (df.groupby(["road_category", "tmf_class_3"])
            .size().reset_index(name="n"))
    comp["frac"] = comp.n / comp.groupby("road_category").n.transform("sum")

    cats_rev = CAT_ORDER[::-1]
    y    = np.arange(len(cats_rev))
    left = np.zeros(len(cats_rev))

    for cls in TMF_ORDER:
        vals = np.array([
            float(comp[(comp.road_category == c) & (comp.tmf_class_3 == cls)].frac.values[0])
            if len(comp[(comp.road_category == c) & (comp.tmf_class_3 == cls)]) else 0.0
            for c in cats_rev
        ])
        ax.barh(y, vals * 100, left=left * 100,
                color=TMF_COLORS[cls], label=cls.capitalize(),
                linewidth=0, height=0.65)
        for xi, (v, l) in enumerate(zip(vals * 100, left * 100)):
            if v > 8:
                ax.text(l + v / 2, xi, f"{v:.0f}%",
                        ha="center", va="center", fontsize=6,
                        color="white", fontweight="bold")
        left += vals

    ax.set_yticks(y)
    ax.set_yticklabels([])  # same row order as panel (a)
    ax.tick_params(axis="y", left=False)
    ax.set_xlabel("% of sampled pixels")
    ax.set_title("Forest condition,\nend of 2018 (TMF)")
    ax.set_xlim(0, 100)
    ax.legend(fontsize=6, loc="upper center",
              bbox_to_anchor=(0.5, -0.28), ncol=2, frameon=False)
    despine(ax)


def _draw_time_since_detection(axes, df: pd.DataFrame) -> None:
    """Annual alert rate by distance band, one line per year since detection."""
    from time_since_detection import (  # noqa: PLC0415
        N_YEARS,
        NEW_CATS,
        YEAR_COLORS,
        annual_hazard,
    )
    hz = annual_hazard(df[df.road_category.isin(NEW_CATS)].reset_index(drop=True))
    hz = hz[hz.road_category.isin(NEW_CATS)]
    x = np.arange(len(RING_ORDER))
    ymax = hz.rate_pct.max() * 1.08
    for ax, cat in zip(axes, NEW_CATS):
        sub = hz[hz.road_category == cat]
        for k in range(1, N_YEARS + 1):
            s = sub[sub.year == k].set_index("ring_label").reindex(RING_ORDER)
            ax.plot(x, s.rate_pct.values, marker="o", markersize=2.5, linewidth=1.3,
                    color=YEAR_COLORS[k - 1], label=f"Year {k}")
        ax.set_title(f"{LABELS[cat].replace('New: ', '').capitalize()} roads")
        ax.set_ylim(0, ymax)
        ax.set_xticks(x)
        ax.set_xticklabels(RING_LABELS, rotation=40, ha="right")
        despine(ax)
    axes[0].set_ylabel("Annual alert rate (%)")
    axes[1].set_xlabel("Distance band from road (m)")
    axes[0].legend(title="Year since\ndetection", fontsize=6, title_fontsize=6,
                   frameon=False, loc="upper right")


LS_SHORT = {"protected": "Protected", "concession": "Concession",
            "undesignated": "Undesignated"}


def _draw_alert_by_land(ax: plt.Axes, df: pd.DataFrame) -> None:
    """Grouped bar - alert rate by road_category x land_status."""
    if "land_status" not in df.columns:
        ax.text(0.5, 0.5, "land_status not available",
                ha="center", va="center", transform=ax.transAxes, fontsize=8)
        return

    cats_plot = ["static", "new_pioneer", "new_proximate", "new_reopening"]
    x         = np.arange(len(cats_plot))
    width     = 0.18
    offsets   = {"protected": -width, "concession": 0.0, "undesignated": width}

    for ls in LS_ORDER:
        sub   = df[df["land_status"] == ls]
        rates = [sub[sub.road_category == c]["alert_post"].mean() * 100 for c in cats_plot]
        ns    = [len(sub[sub.road_category == c]) for c in cats_plot]
        cis   = [1.96 * np.sqrt(r / 100 * (1 - r / 100) / max(n, 1)) * 100
                 for r, n in zip(rates, ns)]
        ax.bar(x + offsets[ls], rates, width=width * 0.9,
               color=LS_PALETTE[ls], label=LS_SHORT[ls], linewidth=0, alpha=0.88)
        ax.errorbar(x + offsets[ls], rates, yerr=cis,
                    fmt="none", ecolor="#252525", elinewidth=0.7, capsize=2)

    ax.set_xticks(x)
    ax.set_xticklabels([LABELS.get(c, c).replace("New: ", "").capitalize()
                        for c in cats_plot], rotation=35, ha="right")
    ax.set_ylabel("Alert rate (%)")
    ax.set_title("Alert rate (%) by\nland designation")
    ax.set_ylim(0, 4.6)
    ax.legend(fontsize=6, loc="upper right", ncol=1, frameon=False,
              handlelength=1.2, borderaxespad=0.1)
    despine(ax)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Descriptive rates must come from the uniform pre-sample: the case-control
    # sample's alert fraction is fixed by design.
    df_pre = derive_features(pd.read_parquet(PIXEL_PRESAMPLE))
    logger.info("Loaded presample: %d rows | alert rate: %.3f%%",
                len(df_pre), df_pre.alert_post.mean() * 100)

    fig = plt.figure(figsize=(FIG_W, FIG_W * 0.82))
    gs = fig.add_gridspec(2, 1, hspace=0.55)
    top = gs[0].subgridspec(1, 3, wspace=0.35, width_ratios=[1.35, 1, 1])
    bottom = gs[1].subgridspec(1, 3, wspace=0.3)
    ax_a = fig.add_subplot(top[0])
    ax_b = fig.add_subplot(top[1])
    ax_c = fig.add_subplot(top[2])
    ax_d = fig.add_subplot(bottom[0])
    ax_e = fig.add_subplot(bottom[1], sharey=ax_d)
    ax_f = fig.add_subplot(bottom[2], sharey=ax_d)

    _draw_heatmap(ax_a, df_pre)
    _draw_tmf_composition(ax_b, df_pre)
    _draw_alert_by_land(ax_c, df_pre)
    _draw_time_since_detection([ax_d, ax_e, ax_f], df_pre)
    for ax, letter in zip([ax_a, ax_b, ax_c, ax_d, ax_e, ax_f], "abcdef"):
        title = ax.get_title()
        ax.set_title("")
        ax.set_title(f"({letter}) {title}", loc="left", fontsize=7.5)

    for ext in ("png", "pdf"):
        out = FIG_DIR / f"F03_descriptive.{ext}"
        fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight", facecolor="white")
        logger.info("Saved %s", out)
    plt.close(fig)


if __name__ == "__main__":
    main()
