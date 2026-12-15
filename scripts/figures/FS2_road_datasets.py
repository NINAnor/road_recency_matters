"""FS2_road_datasets: Supplementary Figure S2 - characteristics of the road datasets.

Panels:
  (a) Length of newly detected roads per year and road category (study area)
  (b) Road length by category: new roads per network (majority category),
      pre-2019 roads per segment; roads nearest to sampled pixels only
  (c) Segment-centroid distance to the nearest active pre-2019 road
  (d) Fraction of segment length within 100 m of an abandoned pre-2019 road
      (random sample of segments per category)

Inputs
------
  data/processed/roads_new.parquet
  data/processed/roads_static.parquet
  data/processed/pixel_presample.parquet
  data/raw/roads_pre_2019/Kleinschroth_etal_2019_NatSust_data.shp
"""

import logging
import warnings

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from shapely import STRtree
from shapely.ops import unary_union
from utils import (
    FIG_DIR,
    FIG_DPI,
    FIG_W,
    LABELS,
    PALETTE,
    PIXEL_PRESAMPLE,
    RCPARAMS,
    ROADS_NEW,
    ROADS_STATIC,
    ROOT,
    derive_features,
    despine,
)

warnings.filterwarnings("ignore")
plt.rcParams.update(RCPARAMS)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

ROADS_RAW = ROOT / "data/raw/roads_pre_2019/Kleinschroth_etal_2019_NatSust_data.shp"
STUDY = (10.0, -10.0, 30.0, 10.0)
NEW_TYPES = ["pioneer", "proximate", "reopening"]
PIONEER_M = 2000.0      # mirrors scripts/01_prepare_roads.py
REOPEN_BUF_M = 100.0
REOPEN_OVERLAP_FRAC = 0.50
N_OVERLAP_SAMPLE = 5000
SEED = 42


def _study_new_roads() -> gpd.GeoDataFrame:
    r = gpd.read_parquet(ROADS_NEW)
    w, s, e, n = STUDY
    return r[r.lon.between(w, e) & r.lat.between(s, n)].copy()


def _draw_km_per_year(ax, roads: gpd.GeoDataFrame) -> None:
    roads = roads.copy()
    roads["km"] = roads.to_crs("ESRI:54009").length / 1000
    roads["year"] = pd.to_datetime(roads.first_detection_date).dt.year
    tab = roads[roads.road_type.isin(NEW_TYPES)].pivot_table(
        index="year", columns="road_type", values="km", aggfunc="sum"
    )[NEW_TYPES]
    bottom = np.zeros(len(tab))
    for t in NEW_TYPES:
        ax.bar(tab.index, tab[t].values, bottom=bottom, width=0.7,
               color=PALETTE[f"new_{t}"], label=LABELS[f"new_{t}"])
        bottom += tab[t].values
    for x, tot in zip(tab.index, bottom):
        ax.text(x, tot + 150, f"{tot:,.0f}", ha="center", va="bottom", fontsize=6)
    ax.set_ylabel("New road length (km)")
    ax.set_xlabel("Year of detection")
    ax.set_ylim(0, bottom.max() * 1.12)
    ax.legend(fontsize=6.5, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.25), ncol=3, handlelength=1.2, columnspacing=0.8)
    despine(ax)


def _draw_network_length(ax: plt.Axes, df_pre: pd.DataFrame) -> None:
    """Horizontal violin plot of road length (km) by road category.

    KDE is computed on log10(length) so violin shapes are not distorted by the
    heavy right-skew of the raw data; the x-axis is then relabelled with the
    corresponding km values to display as a log scale.

    New roads (pioneer/proximate/reopening) are aggregated to whole-network
    length (NetLenM, connected segments per road-opening event). Networks can
    mix segment categories, so each network is labelled with the category
    covering the largest share of its length. Static
    (pre-2019) roads have no such network clustering available, so the
    static distribution instead reflects individual digitised segment
    lengths - a coarser, not directly equivalent, unit; this is noted in the
    axis label.
    """
    cats_new = ["new_pioneer", "new_proximate", "new_reopening"]
    type_map = {"pioneer": "new_pioneer", "proximate": "new_proximate", "reopening": "new_reopening"}

    roads = pd.read_parquet(ROADS_NEW, columns=["NetworkID", "NetLenM", "SegLenM", "road_type"])
    by_type = roads.groupby(["NetworkID", "road_type"]).SegLenM.sum().reset_index()
    major = by_type.sort_values("SegLenM", ascending=False).drop_duplicates("NetworkID")
    nets = major[["NetworkID", "road_type"]].merge(
        roads.drop_duplicates("NetworkID")[["NetworkID", "NetLenM"]], on="NetworkID"
    )
    nets["road_category"] = nets.road_type.map(type_map)
    nets = nets[nets.road_category.isin(cats_new)]
    # Only networks / segments that are the nearest road of analysed pixels
    analysed = set(df_pre.network_id.unique())
    nets = nets[nets.NetworkID.astype(int).astype(str).isin(analysed)].copy()
    nets["log_length_km"] = np.log10(nets.NetLenM / 1000.0)

    # Pre-2019 segment IDs are "static_<i>", i being the row index after the
    # same study-area selection as in scripts/03_pixel_sample.py
    w, s_, e, n, buf = 10.0, -10.0, 30.0, 10.0, 0.05
    static = gpd.read_parquet(ROADS_STATIC)
    static = static.cx[w - buf:e + buf, s_ - buf:n + buf].reset_index(drop=True)
    static = static[("static_" + static.index.astype(str)).isin(analysed)]
    static = static[static.length > 0].copy()
    static["log_length_km"] = np.log10(static["length"] / 1000.0)

    cats_all = ["static", *cats_new]
    data = [static["log_length_km"].values] + [
        nets.loc[nets.road_category == c, "log_length_km"].values for c in cats_new
    ]
    ns = [len(d) for d in data]

    vp = ax.violinplot(
        data, positions=range(len(cats_all)), vert=False,
        showmedians=True, showextrema=False, widths=0.7,
    )
    for body, cat in zip(vp["bodies"], cats_all):
        body.set_facecolor(PALETTE[cat])
        body.set_edgecolor(PALETTE[cat])
        body.set_alpha(0.75)
        body.set_linewidth(0.6)
    vp["cmedians"].set_color("#252525")
    vp["cmedians"].set_linewidth(1.2)

    xticks = [0.1, 1, 10, 100]
    ax.set_xticks(np.log10(xticks))
    ax.set_xticklabels(["0.1", "1", "10", "100"])
    ax.set_xlim(np.log10(0.03), np.log10(400))
    ax.set_yticks(range(len(cats_all)))
    names = {"static": "Pre-2019 segments", "new_pioneer": "Pioneer networks",
             "new_proximate": "Proximate networks", "new_reopening": "Reopening networks"}
    ax.set_yticklabels([f"{names[c]}\n(n={n:,})" for c, n in zip(cats_all, ns)], fontsize=6.5)
    ax.set_xlabel("Length (km, log scale)")
    ax.set_title("Road length by road type")
    despine(ax)




def _draw_centroid_distance(ax, roads: gpd.GeoDataFrame) -> None:
    data = [np.log10(roads.loc[roads.road_type == t, "dist_to_static_m"].clip(lower=1).values)
            for t in NEW_TYPES]
    vp = ax.violinplot(data, positions=range(len(NEW_TYPES)), showmedians=True,
                       showextrema=False, widths=0.75)
    for body, t in zip(vp["bodies"], NEW_TYPES):
        body.set_facecolor(PALETTE[f"new_{t}"])
        body.set_edgecolor(PALETTE[f"new_{t}"])
        body.set_alpha(0.75)
    vp["cmedians"].set_color("#111111")
    ax.axhline(np.log10(PIONEER_M), color="#444444", linestyle="--", linewidth=0.8)
    ax.text(-0.45, np.log10(PIONEER_M), "2 km", fontsize=6,
            va="bottom", ha="left", color="#444444")
    ticks = [0, 1, 2, 3, 4, 5]
    ax.set_yticks(ticks)
    ax.set_yticklabels(["1 m", "10 m", "100 m", "1 km", "10 km", "100 km"])
    ax.set_xticks(range(len(NEW_TYPES)))
    ax.set_xticklabels([t.capitalize() for t in NEW_TYPES], fontsize=7)
    ax.set_ylabel("Centroid distance to nearest\nactive pre-2019 road")
    despine(ax)


def _overlap_fraction(roads: gpd.GeoDataFrame) -> pd.DataFrame:
    """Fraction of segment length within REOPEN_BUF_M of an abandoned road
    (EPSG:3857, as in 01_prepare_roads.py), for a random sample per category."""
    aband = gpd.read_file(ROADS_RAW)
    aband = aband[aband["class"].isin({"old_abando", "new_abando"})].to_crs("EPSG:3857")
    buf = aband.geometry.buffer(REOPEN_BUF_M).values
    tree = STRtree(buf)
    rows = []
    for t in NEW_TYPES:
        sub = roads[roads.road_type == t]
        sub = sub.sample(min(N_OVERLAP_SAMPLE, len(sub)), random_state=SEED).to_crs("EPSG:3857")
        for geom in sub.geometry.values:
            L = geom.length
            cand = tree.query(geom)
            frac = 0.0
            if L > 0 and len(cand):
                frac = geom.intersection(unary_union(buf[cand])).length / L
            rows.append({"road_type": t, "overlap": frac})
    return pd.DataFrame(rows)


def _draw_overlap(ax, ov: pd.DataFrame) -> None:
    bins = np.linspace(0, 1, 21)
    for t in NEW_TYPES:
        v = ov.loc[ov.road_type == t, "overlap"].values
        h, _ = np.histogram(v, bins=bins)
        ax.stairs(np.maximum(100 * h / len(v), 1e-2), bins, color=PALETTE[f"new_{t}"],
                  linewidth=1.4, label=t.capitalize(), baseline=None)
    ax.axvline(REOPEN_OVERLAP_FRAC, color="#444444", linestyle="--", linewidth=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("Fraction of segment length within\n100 m of an abandoned pre-2019 road")
    ax.set_ylabel("% of segments")
    ax.set_ylim(1e-2, 200)
    ax.legend(fontsize=6.5, frameon=False, loc="upper center")
    despine(ax)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    roads = _study_new_roads()
    df_pre = derive_features(pd.read_parquet(
        PIXEL_PRESAMPLE,
        columns=["network_id", "road_source", "road_type", "tmf_2018", "pre_road_alert"],
    ))
    logger.info("Computing overlap with abandoned roads (sample of %d per category) …",
                N_OVERLAP_SAMPLE)
    ov = _overlap_fraction(roads)
    for t, g in ov.groupby("road_type"):
        logger.info("  %s: %.1f%% of sampled segments >= 50%% overlap",
                    t, 100 * (g.overlap >= REOPEN_OVERLAP_FRAC).mean())

    fig, axes = plt.subplots(2, 2, figsize=(FIG_W, FIG_W * 0.85))
    fig.subplots_adjust(wspace=0.55, hspace=0.55)
    _draw_km_per_year(axes[0, 0], roads)
    _draw_network_length(axes[0, 1], df_pre)
    _draw_centroid_distance(axes[1, 0], roads)
    _draw_overlap(axes[1, 1], ov)
    for ax, letter in zip(axes.flat, "abcd"):
        ax.text(-0.12, 1.06, f"({letter})", transform=ax.transAxes,
                fontsize=10, fontweight="bold", va="bottom", ha="right")
        ax.set_title("")
    for ext in ("png", "pdf"):
        out = FIG_DIR / f"FS2_road_datasets.{ext}"
        fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight", facecolor="white")
        logger.info("Saved %s", out)
    plt.close(fig)


if __name__ == "__main__":
    main()
