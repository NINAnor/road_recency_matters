"""F02_road_examples: satellite examples of each road category.

2x2 panels on Esri World Imagery (brightness/contrast enhanced):
  (a) pre-2019 roads (static), (b) new pioneer, (c) new proximate,
  (d) new reopening. Panel locations are marked on Figure 1.

Inputs
------
  data/processed/roads_new.parquet
  data/processed/roads_static.parquet
  data/raw/roads_pre_2019/Kleinschroth_etal_2019_NatSust_data.shp
"""

import logging
import warnings

import contextily as ctx
import geopandas as gpd
import matplotlib.patches as mpatches
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np
import pyproj
from matplotlib.lines import Line2D
from matplotlib_scalebar.scalebar import ScaleBar
from PIL import Image, ImageEnhance
from utils import FIG_DIR, FIG_W, LABELS, PALETTE, RCPARAMS, ROADS_NEW, ROADS_STATIC, ROOT

warnings.filterwarnings("ignore")
plt.rcParams.update(RCPARAMS)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

ROADS_RAW = ROOT / "data/raw/roads_pre_2019/Kleinschroth_etal_2019_NatSust_data.shp"

# Panel centre and half-width (degrees, ~3 km at the equator)
EXAMPLES = {
    "static":    {"lon": 18.500, "lat": 2.520, "view_deg": 0.028},
    "pioneer":   {"NetworkID": 6015, "lon": 20.872, "lat": 2.269, "view_deg": 0.030},
    "proximate": {"NetworkID": 1954, "lon": 15.918, "lat": 3.853, "view_deg": 0.022},
    "reopening": {"NetworkID": 6903, "lon": 16.200, "lat": 1.744, "view_deg": 0.042},
}
PANEL_ORDER = ["static", "pioneer", "proximate", "reopening"]

BRIGHTNESS = 1.30
CONTRAST   = 1.45
SATURATION = 1.10
TILE_ZOOM  = 14

STATIC_LINE    = "white"
ABANDONED_LINE = "#E6E6E6"

TRANSFORMER = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)


def _bbox_wm(lon_c, lat_c, deg):
    x0, y0 = TRANSFORMER.transform(lon_c - deg, lat_c - deg)
    x1, y1 = TRANSFORMER.transform(lon_c + deg, lat_c + deg)
    return x0, y0, x1, y1


def _enhanced_basemap(ax, x0, y0, x1, y1) -> None:
    """Draw Esri World Imagery with boosted brightness, contrast and colour."""
    try:
        img, ext = ctx.bounds2img(x0, y0, x1, y1, zoom=TILE_ZOOM,
                                  source=ctx.providers.Esri.WorldImagery)
    except Exception:
        ax.set_facecolor("#2c3e50")
        return
    pil = Image.fromarray(img[..., :3].astype(np.uint8))
    pil = ImageEnhance.Brightness(pil).enhance(BRIGHTNESS)
    pil = ImageEnhance.Contrast(pil).enhance(CONTRAST)
    pil = ImageEnhance.Color(pil).enhance(SATURATION)
    ax.imshow(np.asarray(pil), extent=ext, interpolation="bilinear", zorder=1)


def _draw_example_panel(ax, road_type, roads_new, roads_static, roads_abandoned):
    ex = EXAMPLES[road_type]
    x0, y0, x1, y1 = _bbox_wm(ex["lon"], ex["lat"], ex["view_deg"])
    _enhanced_basemap(ax, x0, y0, x1, y1)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)

    # Halos are drawn as separate layers so segment joins stay seamless
    stat_clip = roads_static.cx[x0:x1, y0:y1]
    if len(stat_clip):
        stat_clip.plot(ax=ax, color="#222222", linewidth=2.4, zorder=3,
                       capstyle="round", joinstyle="round")
        stat_clip.plot(ax=ax, color=STATIC_LINE, linewidth=1.2, zorder=4,
                       capstyle="round", joinstyle="round")

    aband_clip = roads_abandoned.cx[x0:x1, y0:y1]
    if len(aband_clip):
        aband_clip.plot(ax=ax, color=ABANDONED_LINE, linewidth=1.0,
                        linestyle=(0, (4, 2)), zorder=4)

    if road_type != "static":
        new_clip = roads_new.cx[x0:x1, y0:y1]
        target = new_clip[new_clip.road_type == road_type]
        if len(target):
            target.plot(ax=ax, color="white", linewidth=3.8, zorder=6,
                        capstyle="round", joinstyle="round")
            target.plot(ax=ax, color=PALETTE[f"new_{road_type}"], linewidth=2.6,
                        zorder=7, capstyle="round", joinstyle="round")

    ax.add_artist(ScaleBar(1, "m", fixed_value=1, fixed_units="km",
                           location="lower right", color="#111111",
                           box_color="white", box_alpha=0.85,
                           font_properties={"size": 7}))

    key = "static" if road_type == "static" else f"new_{road_type}"
    ax.set_title(LABELS[key], fontsize=8.5, fontweight="bold",
                 color=PALETTE[key], pad=3, loc="left")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#444444")
        spine.set_linewidth(0.6)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Loading roads ...")
    roads_new    = gpd.read_parquet(ROADS_NEW).to_crs("EPSG:3857")
    roads_static = gpd.read_parquet(ROADS_STATIC).to_crs("EPSG:3857")
    roads_aband  = gpd.read_file(ROADS_RAW)
    roads_aband  = roads_aband[
        roads_aband["class"].isin({"old_abando", "new_abando"})
    ].to_crs("EPSG:3857")

    fig, axes = plt.subplots(2, 2, figsize=(FIG_W * 0.78, FIG_W * 0.86))
    fig.subplots_adjust(wspace=0.05, hspace=0.12)

    for ax, rt, letter in zip(axes.flat, PANEL_ORDER, "abcd"):
        logger.info("Panel (%s): %s", letter, rt)
        _draw_example_panel(ax, rt, roads_new, roads_static, roads_aband)
        ax.text(0.025, 0.975, f"({letter})", transform=ax.transAxes,
                fontsize=9, fontweight="bold", va="top", ha="left",
                color="#111111", zorder=20,
                bbox=dict(boxstyle="square,pad=0.2", facecolor="white",
                          edgecolor="none", alpha=0.85))

    handles = [
        mpatches.Patch(color=PALETTE["new_pioneer"],   label=LABELS["new_pioneer"]),
        mpatches.Patch(color=PALETTE["new_proximate"], label=LABELS["new_proximate"]),
        mpatches.Patch(color=PALETTE["new_reopening"], label=LABELS["new_reopening"]),
        Line2D([0], [0], color=STATIC_LINE, linewidth=1.4,
               path_effects=[patheffects.withStroke(linewidth=2.8, foreground="#222222")],
               label="Pre-2019 road (active)"),
        Line2D([0], [0], color="#9A9A9A", linewidth=1.2,
               linestyle=(0, (4, 2)), label="Pre-2019 road (abandoned)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.105),
               ncol=3, fontsize=7, frameon=False, handlelength=1.6,
               columnspacing=1.2)

    for ext in ("png", "pdf"):
        out = FIG_DIR / f"F02_road_examples.{ext}"
        fig.savefig(out, dpi=600, bbox_inches="tight", facecolor="white")
        logger.info("Saved %s", out)
    plt.close(fig)


if __name__ == "__main__":
    main()
