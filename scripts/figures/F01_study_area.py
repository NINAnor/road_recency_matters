"""F01_study_area: regional study-area map.

Light vector map (no satellite basemap) of the Congo Basin study area with:
  - RADD high-confidence alert density 2019-2024, aggregated from the raw
    10 m RADD tiles to a 0.05° grid (share of cell area with an alert)
  - pre-2019 roads (grey) and newly detected 2019-2023 roads (blue)
  - country borders and names (Natural Earth admin-0, 1:50m)
  - locations of the road-type examples shown in Figure 2
  - Africa locator inset

Inputs
------
  data/raw/radd/radd_*.tif
  data/raw/boundaries/ne_50m_admin_0_countries.zip
  data/raw/boundaries/ne_50m_lakes.zip
  data/processed/roads_new.parquet
  data/processed/roads_static.parquet

The aggregated RADD grid is cached in
data/processed/radd_density_0p05deg.npz (delete it to recompute).
"""

import logging
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import geopandas as gpd
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from F02_road_examples import EXAMPLES
from matplotlib.lines import Line2D
from matplotlib_scalebar.scalebar import ScaleBar
from rasterio.windows import Window
from shapely.geometry import box
from utils import FIG_DIR, RCPARAMS, ROADS_NEW, ROADS_STATIC, ROOT

warnings.filterwarnings("ignore")
plt.rcParams.update(RCPARAMS)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

STUDY_XMIN, STUDY_YMIN, STUDY_XMAX, STUDY_YMAX = 10, -10, 30, 10
PAD = 0.3

BOUNDARIES = ROOT / "data/raw/boundaries/ne_50m_admin_0_countries.zip"
LAKES      = ROOT / "data/raw/boundaries/ne_50m_lakes.zip"

RADD_TILES = {
    (10, 0):   ROOT / "data/raw/radd/radd_10N_010E.tif",
    (20, 0):   ROOT / "data/raw/radd/radd_10N_020E.tif",
    (10, -10): ROOT / "data/raw/radd/radd_00N_010E.tif",
    (20, -10): ROOT / "data/raw/radd/radd_00N_020E.tif",
}
RADD_CACHE = ROOT / "data/processed/radd_density_0p05deg.npz"
RADD_EPOCH = datetime(2014, 12, 31)
ALERT_DAY_MIN = (datetime(2019, 1, 1) - RADD_EPOCH).days
ALERT_DAY_MAX = (datetime(2024, 12, 31) - RADD_EPOCH).days
RADD_HIGH_CONF = 3
CELL_PX = 500                     # 500 x 0.0001° = 0.05° (~5.5 km)
CELL_DEG = CELL_PX * 0.0001
TILE_PX = 100_000
CELLS_PER_TILE = TILE_PX // CELL_PX

LAND_COLOR    = "#F2F1EE"
SEA_COLOR     = "#DCE6EE"
BORDER_COLOR  = "#8C8C8C"
TEXT_COLOR    = "#333333"
STATIC_COLOR  = "#1A1A1A"
NEW_COLOR     = "#0057B8"
EXAMPLE_COLOR = "#111111"

STUDY_COUNTRIES = {
    # name: (lon, lat, ha)
    "Cameroon":                            (12.6,  5.4, "center"),
    "Central African\nRepublic":           (20.5,  6.6, "center"),
    "Republic\nof the Congo":              (15.3, -1.6, "center"),
    "Gabon":                               (11.3, -1.2, "center"),
    "Democratic Republic\nof the Congo":   (23.5, -5.0, "center"),
}
NEIGHBOURS = {
    "Angola":    (16.5, -9.3),
    "Zambia":    (27.5, -9.6),
    "Chad":      (17.5,  9.5),
    "South Sudan": (27.5, 7.8),
    "Nigeria":   (10.6,  8.7),
}


# ═════════════════════════════════════════════════════════════════════════════
# RADD aggregation
# ═════════════════════════════════════════════════════════════════════════════

def _aggregate_tile(path) -> np.ndarray:
    """Count high-confidence 2019-2024 alert pixels per 0.05° cell."""
    counts = np.zeros((CELLS_PER_TILE, CELLS_PER_TILE), dtype=np.int64)
    with rasterio.open(path) as src:
        assert src.width == TILE_PX and src.height == TILE_PX
        for r in range(CELLS_PER_TILE):
            a = src.read(1, window=Window(0, r * CELL_PX, TILE_PX, CELL_PX))
            day = a % 10_000
            hit = ((a // 10_000) == RADD_HIGH_CONF) \
                & (day >= ALERT_DAY_MIN) & (day <= ALERT_DAY_MAX)
            counts[r] = hit.reshape(CELL_PX, CELLS_PER_TILE, CELL_PX).sum(axis=(0, 2))
    return counts


def load_radd_density() -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Share of each 0.05° cell (%) with a high-confidence RADD alert (2019-2024).

    Returns the grid (north-up) and its extent (xmin, xmax, ymin, ymax).
    """
    extent = (STUDY_XMIN, STUDY_XMAX, STUDY_YMIN, STUDY_YMAX)
    if RADD_CACHE.exists():
        return np.load(RADD_CACHE)["pct"], extent

    logger.info("Aggregating RADD tiles to %.2f° grid (one-off) ...", CELL_DEG)
    n = CELLS_PER_TILE
    grid = np.zeros((2 * n, 2 * n), dtype=np.int64)
    keys = list(RADD_TILES)
    with ProcessPoolExecutor(max_workers=len(keys)) as pool:
        results = pool.map(_aggregate_tile, [RADD_TILES[k] for k in keys])
        for (west, south), counts in zip(keys, results):
            r0 = 0 if south == 0 else n
            c0 = 0 if west == 10 else n
            grid[r0:r0 + n, c0:c0 + n] = counts
    pct = (100.0 * grid / CELL_PX**2).astype(np.float32)
    RADD_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RADD_CACHE, pct=pct)
    logger.info("Cached %s", RADD_CACHE)
    return pct, extent


# ═════════════════════════════════════════════════════════════════════════════
# Drawing helpers
# ═════════════════════════════════════════════════════════════════════════════

def _density_cmap() -> mcolors.Colormap:
    """Light sequential yellow-orange-brown; monotone in lightness (CVD-safe).

    Truncated before the darkest browns so roads drawn on top stay legible.
    """
    base = plt.get_cmap("YlOrBr")
    colors = base(np.linspace(0.08, 0.78, 256))
    return mcolors.ListedColormap(colors, name="radd_density")


def _set_map_ticks(ax, step=5):
    lon_ticks = list(range(STUDY_XMIN, STUDY_XMAX + 1, step))
    lat_ticks = list(range(STUDY_YMIN, STUDY_YMAX + 1, step))
    ax.set_xticks(lon_ticks)
    ax.set_xticklabels([f"{lon}°E" for lon in lon_ticks])
    ax.set_yticks(lat_ticks)
    ax.set_yticklabels([
        "0°" if lat == 0 else f"{abs(lat)}°{'N' if lat > 0 else 'S'}"
        for lat in lat_ticks
    ])
    ax.tick_params(axis="both", direction="out", length=2.5, pad=2,
                   labelsize=6.5, colors=TEXT_COLOR,
                   top=False, right=False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#555555")
        spine.set_linewidth(0.6)


def _draw_africa_inset(ax: plt.Axes, countries: gpd.GeoDataFrame) -> None:
    africa_box = box(-20, -38, 55, 40)
    africa = countries[countries.CONTINENT == "Africa"].clip(africa_box)
    ax.set_facecolor("white")
    africa.plot(ax=ax, color="#D9D9D9", edgecolor="white", linewidth=0.15, zorder=1)
    ax.add_patch(mpatches.Rectangle(
        (STUDY_XMIN, STUDY_YMIN), STUDY_XMAX - STUDY_XMIN, STUDY_YMAX - STUDY_YMIN,
        facecolor="none", edgecolor="#C0392B", linewidth=1.0, zorder=3,
    ))
    ax.set_xlim(-20, 55)
    ax.set_ylim(-38, 40)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.5)
        spine.set_color("#888888")


def _label(ax, x, y, text, size=6.5, color=TEXT_COLOR, **kw):
    ax.text(x, y, text, fontsize=size, color=color, style="italic",
            ha=kw.pop("ha", "center"), va=kw.pop("va", "center"),
            linespacing=1.0, zorder=9,
            path_effects=[patheffects.withStroke(linewidth=1.6,
                                                 foreground="white")], **kw)


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Loading data ...")
    pct, extent = load_radd_density()
    roads_new    = gpd.read_parquet(ROADS_NEW).to_crs("EPSG:4326")
    roads_static = gpd.read_parquet(ROADS_STATIC).to_crs("EPSG:4326")
    countries    = gpd.read_file(BOUNDARIES).to_crs("EPSG:4326")
    lakes        = gpd.read_file(LAKES).to_crs("EPSG:4326")

    view = box(STUDY_XMIN - PAD - 1, STUDY_YMIN - PAD - 1,
               STUDY_XMAX + PAD + 1, STUDY_YMAX + PAD + 1)
    countries_v = countries[countries.intersects(view)].clip(view)
    lakes_v     = lakes[lakes.intersects(view)].clip(view)

    fig, ax = plt.subplots(figsize=(7.09, 7.09 * 0.98))
    ax.set_facecolor(SEA_COLOR)

    countries_v.plot(ax=ax, color=LAND_COLOR, edgecolor="none", zorder=1)
    lakes_v.plot(ax=ax, color=SEA_COLOR, edgecolor="none", zorder=2)

    # RADD density
    data = np.ma.masked_less_equal(pct, 0)
    norm = mcolors.LogNorm(vmin=0.05, vmax=20, clip=True)
    im = ax.imshow(data, extent=extent, origin="upper", cmap=_density_cmap(),
                   norm=norm, interpolation="nearest", zorder=3,
                   alpha=0.85, rasterized=True)

    # Roads, clipped to the study area (RADD tiles start at 10°E)
    study = box(STUDY_XMIN, STUDY_YMIN, STUDY_XMAX, STUDY_YMAX)
    roads_static = roads_static.clip(study)
    roads_new    = roads_new.clip(study)
    # White casing under pre-2019 roads to separate them from the RADD layer
    roads_static.plot(ax=ax, color="white", linewidth=0.7, alpha=0.5,
                      zorder=4, rasterized=True)
    roads_static.plot(ax=ax, color=STATIC_COLOR, linewidth=0.35, alpha=1.0,
                      zorder=4.5, rasterized=True)
    roads_new.plot(ax=ax, color=NEW_COLOR, linewidth=0.5, alpha=0.95,
                   zorder=5, rasterized=True)
    ax.add_patch(mpatches.Rectangle(
        (STUDY_XMIN, STUDY_YMIN), STUDY_XMAX - STUDY_XMIN, STUDY_YMAX - STUDY_YMIN,
        facecolor="none", edgecolor="#555555", linewidth=0.6,
        linestyle=(0, (1, 1.5)), zorder=7,
    ))

    # Borders on top of data, very light
    countries_v.boundary.plot(ax=ax, color=BORDER_COLOR, linewidth=0.5,
                              linestyle=(0, (4, 1.5)), zorder=6)
    lakes_v.boundary.plot(ax=ax, color="#9DB3C4", linewidth=0.3, zorder=6)

    # Country names
    for name, (lon, lat, ha) in STUDY_COUNTRIES.items():
        _label(ax, lon, lat, name, size=7, ha=ha, fontweight="medium")
    for name, (lon, lat) in NEIGHBOURS.items():
        _label(ax, lon, lat, name, size=5.5, color="#8A8A8A")
    _label(ax, 10.15, 1.75, "Equatorial\nGuinea", size=6, ha="left", va="center")

    # Example locations (Figure 2)
    for letter, key in zip("abcd", ["static", "pioneer", "proximate", "reopening"]):
        ex = EXAMPLES[key]
        lon, lat, half = ex["lon"], ex["lat"], 0.18
        ax.add_patch(mpatches.Rectangle(
            (lon - half, lat - half), 2 * half, 2 * half,
            facecolor="none", edgecolor="white", linewidth=1.8, zorder=10,
        ))
        ax.add_patch(mpatches.Rectangle(
            (lon - half, lat - half), 2 * half, 2 * half,
            facecolor="none", edgecolor=EXAMPLE_COLOR, linewidth=0.9, zorder=11,
        ))
        ax.text(lon + half + 0.08, lat + half, f"2{letter}", fontsize=6.5,
                fontweight="bold", color=EXAMPLE_COLOR, ha="left", va="center",
                zorder=12,
                bbox=dict(boxstyle="square,pad=0.12", facecolor="white",
                          edgecolor="none", alpha=0.85))

    ax.set_xlim(STUDY_XMIN - PAD, STUDY_XMAX + PAD)
    ax.set_ylim(STUDY_YMIN - PAD, STUDY_YMAX + PAD)
    ax.set_aspect("equal")
    _set_map_ticks(ax)

    # Scale bar: 1° ≈ 111.32 km at the equator (study area spans ±10°)
    ax.add_artist(ScaleBar(111_320, "m", length_fraction=0.18,
                           location="lower right", color=TEXT_COLOR,
                           box_color="white", box_alpha=0.85,
                           font_properties={"size": 6.5}))

    inset = ax.inset_axes([0.012, 0.012, 0.2, 0.24], zorder=20)
    _draw_africa_inset(inset, countries)

    # Legend + colourbar below the map
    handles = [
        Line2D([0], [0], color=NEW_COLOR, linewidth=1.4,
               label="New roads (2019–2023)"),
        Line2D([0], [0], color=STATIC_COLOR, linewidth=1.0,
               path_effects=[patheffects.withStroke(linewidth=2.0,
                                                    foreground="white",
                                                    alpha=0.5)],
               label="Pre-2019 roads"),
        Line2D([0], [0], color=BORDER_COLOR, linewidth=0.8,
               linestyle=(0, (4, 1.5)), label="Country border"),
        Line2D([0], [0], color="#555555", linewidth=0.8,
               linestyle=(0, (1, 1.5)), label="Study area"),
        mpatches.Patch(facecolor="none", edgecolor=EXAMPLE_COLOR, linewidth=0.9,
                       label="Location of Fig. 2 examples"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, -0.045),
              ncol=2, fontsize=6.5, frameon=False, handlelength=1.8,
              columnspacing=1.2, borderaxespad=0)

    cax = ax.inset_axes([0.60, -0.085, 0.38, 0.022])
    cbar = fig.colorbar(im, cax=cax, orientation="horizontal", extend="both")
    cbar.ax.xaxis.set_label_position("top")
    cbar.set_label("RADD alerts 2019–2024 (% of 0.05° cell area)",
                   fontsize=6.5, labelpad=2, color=TEXT_COLOR)
    ticks = [0.1, 1, 10]
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([f"{t:g}" for t in ticks])
    cbar.ax.tick_params(labelsize=6, length=2, pad=1)
    cbar.outline.set_linewidth(0.4)

    for ext in ("png", "pdf"):
        out = FIG_DIR / f"F01_study_area.{ext}"
        fig.savefig(out, dpi=600, bbox_inches="tight", facecolor="white")
        logger.info("Saved %s", out)
    plt.close(fig)


if __name__ == "__main__":
    main()
