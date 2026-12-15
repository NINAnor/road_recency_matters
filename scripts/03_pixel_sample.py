"""Script 03: Sample pixels with TMF + Hansen covariates, then attach terrain slope.

Works chunk by chunk on the 10 m RADD grid: roads are rasterised, a Euclidean
distance transform assigns every pixel to its nearest road segment, and TMF +
Hansen covariates are read at each sampled pixel.

Sampling strategy
-----------------
1. Per-chunk: each forest pixel 30 m-5 km from a road is attributed to its
   nearest road *segment* (EDT on a segment-labelled raster); road_type and
   opening date come from that segment, network_id is kept for clustering.
   Each valid pixel is kept with probability PRESAMPLE_FRAC (0.6%).
2. Save full pre-sample as pixel_presample.parquet (used for descriptive figures).
3. Post-loop: keep all post-road high-confidence alert pixels (cap at
   TARGET_CASES) + 2:1 controls.

Outputs
-------
  data/processed/pixel_presample.parquet  — full pre-sample for descriptive stats
  data/processed/pixel_sample.parquet     — case-control subsample for modelling
"""

import logging
import os
import warnings
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

warnings.filterwarnings("ignore", category=DeprecationWarning)

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import rasterio.features
from rasterio.transform import from_bounds as tf_from_bounds
from rasterio.windows import Window
from rasterio.windows import from_bounds as win_from_bounds
from scipy.ndimage import distance_transform_edt, uniform_filter
from shapely.geometry import mapping
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
ROADS_NEW = Path("data/processed/roads_new.parquet")
ROADS_STATIC = Path("data/processed/roads_static.parquet")
OUT_PATH = Path("data/processed/pixel_sample.parquet")
PRESAMPLE_PATH = Path("data/processed/pixel_presample.parquet")

# If True and pixel_sample.parquet exists, the case-control draw is kept as is
# (reproduces the published sample). Set to False to re-draw and overwrite it.
FREEZE_PIXEL_SAMPLE = True

RADD_TILES = {
    "10N_010E": Path("data/raw/radd/radd_10N_010E.tif"),
    "10N_020E": Path("data/raw/radd/radd_10N_020E.tif"),
    "00N_020E": Path("data/raw/radd/radd_00N_020E.tif"),
    "00N_010E": Path("data/raw/radd/radd_00N_010E.tif"),
}
TILE_BOUNDS: dict[str, tuple[float, float, float, float]] = {
    "10N_010E": (10.0,  0.0,  20.0, 10.0),
    "10N_020E": (20.0,  0.0,  30.0, 10.0),
    "00N_020E": (20.0, -10.0, 30.0,  0.0),
    "00N_010E": (10.0, -10.0, 20.0,  0.0),
}
RADD_BBOX = (10.0, -10.0, 30.0, 10.0)

_TMF_IDS = {"10N_010E": "N10_E10", "10N_020E": "N10_E20", "00N_020E": "N0_E20", "00N_010E": "N0_E10"}
TMF_FILES = {
    t: Path(f"data/raw/tmf/JRC_TMF_TransitionMap_MainClasses_{i}.tif") for t, i in _TMF_IDS.items()
}
TMF_DEFOR_FILES = {
    t: Path(f"data/raw/tmf/JRC_TMF_DeforestationYear_{i}.tif") for t, i in _TMF_IDS.items()
}
TMF_DEGRA_FILES = {
    t: Path(f"data/raw/tmf/JRC_TMF_DegradationYear_{i}.tif") for t, i in _TMF_IDS.items()
}
# Forest condition is reconstructed for the end of 2018 (before any road in the
# 2019-2023 inventory opened). The TMF transition map summarises 1982-2025, so it
# is only used to identify tropical moist forest classes; disturbance timing comes
# from the annual DeforestationYear / DegradationYear layers. Regrowth (30) is
# included because it also contains forest that was intact in 2018 and cleared
# afterwards; pixels deforested before 2019 are removed by the year rule.
TMF_MOIST_CLASSES = (10, 20, 30, 41, 42, 43, 50)
TMF_BASELINE_YEAR = 2018
TMF_INTACT, TMF_DEGRADED = 1, 2
HANSEN_FILES = {
    "10N_010E": Path("data/raw/hansen/Hansen_GFC-2023-v1.11_lossyear_10N_010E.tif"),
    "10N_020E": Path("data/raw/hansen/Hansen_GFC-2023-v1.11_lossyear_10N_020E.tif"),
    "00N_020E": Path("data/raw/hansen/Hansen_GFC-2023-v1.11_lossyear_00N_020E.tif"),
    "00N_010E": Path("data/raw/hansen/Hansen_GFC-2023-v1.11_lossyear_00N_010E.tif"),
}
TREECOVER_FILES = {
    "10N_010E": Path("data/raw/hansen/Hansen_GFC-2023-v1.11_treecover2000_10N_010E.tif"),
    "10N_020E": Path("data/raw/hansen/Hansen_GFC-2023-v1.11_treecover2000_10N_020E.tif"),
    "00N_020E": Path("data/raw/hansen/Hansen_GFC-2023-v1.11_treecover2000_00N_020E.tif"),
    "00N_010E": Path("data/raw/hansen/Hansen_GFC-2023-v1.11_treecover2000_00N_010E.tif"),
}
# Forest mask threshold: pixels with >= this % canopy cover in 2000 are considered forest
TREECOVER_THRESHOLD = 25
# Focal radius (m) for hansen_landscape: fraction of prior-loss pixels within this radius
FOCAL_RADIUS_M = 1000

# ── Constants ─────────────────────────────────────────────────────────────────
RADD_EPOCH = datetime(2014, 12, 31)
OBS_END = datetime(2025, 1, 1)
OBS_DAYS = (OBS_END - RADD_EPOCH).days
RADD_HIGH_CONF = 3

PIXEL_DEG = 0.0001
MAX_DIST_M = 5000.0
MIN_DIST_M = 30.0
CHUNK_DEG = 0.25
BUFFER_DEG = 0.05

RINGS: list[tuple[int, int, str]] = [
    (30, 100, "30-100m"),
    (100, 250, "100-250m"),
    (250, 500, "250-500m"),
    (500, 1000, "500-1km"),
    (1000, 2000, "1-2km"),
    (2000, 5000, "2-5km"),
]

PRESAMPLE_FRAC = 0.006  # 0.6 % uniform sample → ~38.8 M pixels
TARGET_CASES = 1_000_000
CASE_CONTROL_RATIO = 2
RNG_SEED = 42

# ── GLO-30 slope constants ────────────────────────────────────────────────────

os.environ.setdefault("GDAL_HTTP_MAX_RETRY", "3")
os.environ.setdefault("GDAL_HTTP_RETRY_DELAY", "2")
os.environ.setdefault("GDAL_HTTP_MERGE_CONSECUTIVE_RANGES", "YES")

_GLO30_URL = (
    "/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com"
    "/Copernicus_DSM_COG_10_{lat_code}_00_{lon_code}_00_DEM"
    "/Copernicus_DSM_COG_10_{lat_code}_00_{lon_code}_00_DEM.tif"
)
_LAT_M_PER_DEG = 111_320.0
_ARCSEC = 3600.0


# ── Slope helpers ─────────────────────────────────────────────────────────────

def _slope_tile_url(lat0: int, lon0: int) -> str:
    lat_code = f"{'N' if lat0 >= 0 else 'S'}{abs(lat0):02d}"
    lon_code = f"{'E' if lon0 >= 0 else 'W'}{abs(lon0):03d}"
    return _GLO30_URL.format(lat_code=lat_code, lon_code=lon_code)


def _compute_slope(dem: np.ndarray, lat_center: float) -> np.ndarray:
    """Slope in degrees from a 2-D float32 DEM (1 arc-second pixels)."""
    res_y = _LAT_M_PER_DEG / _ARCSEC
    res_x = _LAT_M_PER_DEG * np.cos(np.radians(lat_center)) / _ARCSEC
    gr, gc = np.gradient(dem, res_y, res_x)
    return np.degrees(np.arctan(np.sqrt(gr**2 + gc**2))).astype(np.float32)


def _sample_slope_tile(df_tile: pd.DataFrame, lat0: int, lon0: int) -> pd.Series:
    url = _slope_tile_url(lat0, lon0)
    try:
        with rasterio.open(url) as src:
            dem = src.read(1).astype(np.float32)
            if src.nodata is not None:
                dem[dem == src.nodata] = np.nan
            slope_arr = _compute_slope(dem, lat0 + 0.5)
            rows, cols = rasterio.transform.rowcol(
                src.transform, df_tile["lon"].values, df_tile["lat"].values
            )
            rows = np.clip(np.asarray(rows), 0, src.height - 1)
            cols = np.clip(np.asarray(cols), 0, src.width - 1)
            return pd.Series(slope_arr[rows, cols].astype(np.float32), index=df_tile.index)
    except Exception as exc:
        logger.warning("GLO-30 tile lat0=%d lon0=%d failed: %s", lat0, lon0, exc)
        return pd.Series(np.nan, index=df_tile.index, dtype=np.float32)


def add_slope(df: pd.DataFrame) -> pd.DataFrame:
    """Attach terrain slope (degrees) from Copernicus GLO-30 COG tiles."""
    logger.info("Attaching slope covariate from Copernicus GLO-30 …")
    lat0_arr = np.floor(df["lat"].values).astype(int)
    lon0_arr = np.floor(df["lon"].values).astype(int)
    tiles = sorted(set(zip(lat0_arr.tolist(), lon0_arr.tolist())))
    logger.info("  %d GLO-30 tiles needed", len(tiles))
    slope_out = np.full(len(df), np.nan, dtype=np.float32)
    for lat0, lon0 in tqdm(tiles, desc="slope tiles"):
        mask = (lat0_arr == lat0) & (lon0_arr == lon0)
        vals = _sample_slope_tile(df[mask], lat0, lon0)
        slope_out[mask] = vals.values
    df = df.copy()
    df["slope"] = slope_out
    logger.info(
        "  slope: mean=%.2f  std=%.2f  NaN=%d",
        float(np.nanmean(slope_out)), float(np.nanstd(slope_out)),
        int(np.isnan(slope_out).sum()),
    )
    return df


# ── Road loading ──────────────────────────────────────────────────────────────

def load_roads() -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """Load new + static roads; assign one integer raster label per segment.

    Pixels are attributed to their nearest *segment*: road_type and opening
    date (fdd) are taken from that segment, because a Slagter network can
    grow over months to years and mix road categories. network_id is carried
    along only as the clustering unit for standard errors.

    Returns
    -------
    all_segs : GeoDataFrame  [geometry, label_id]
    seg_attrs: DataFrame     per-segment metadata keyed on label_id
    """
    logger.info("Loading road data …")
    new = gpd.read_parquet(ROADS_NEW)
    static = gpd.read_parquet(ROADS_STATIC)

    # Keep every road that can be the nearest road of a pixel inside the study
    # area: roads intersecting the study box expanded by the chunk buffer
    # (> MAX_DIST_M). Pixels themselves are only sampled inside the RADD tiles.
    w, s_, e, n = RADD_BBOX
    new = new.cx[w - BUFFER_DEG:e + BUFFER_DEG, s_ - BUFFER_DEG:n + BUFFER_DEG].copy()
    static = static.cx[w - BUFFER_DEG:e + BUFFER_DEG, s_ - BUFFER_DEG:n + BUFFER_DEG].copy()
    static = static.reset_index(drop=True)

    new = new.reset_index(drop=True)
    n_new = len(new)

    # Label 0 is the rasterize background, so labels start at 1.
    seg_new = pd.DataFrame({
        "label_id":             np.arange(1, n_new + 1, dtype=np.int32),
        "network_id":           new["NetworkID"].astype(int).astype(str).values,
        "road_source":          "new",
        "road_type":            new["road_type"].values,
        "first_detection_date": pd.to_datetime(new["first_detection_date"]).values,
    })
    new_segs = gpd.GeoDataFrame(
        {"geometry": new.geometry.values, "label_id": seg_new["label_id"].values},
        crs=new.crs,
    )

    # Pre-2019 roads have no network ID: each segment is its own cluster.
    static_ids = np.arange(n_new + 1, n_new + 1 + len(static), dtype=np.int32)
    seg_static = pd.DataFrame({
        "label_id":             static_ids,
        "network_id":           "static_" + pd.Series(np.arange(len(static))).astype(str).values,
        "road_source":          "static",
        "road_type":            "static",
        "first_detection_date": pd.Timestamp("2019-01-01"),
    })
    static_segs = gpd.GeoDataFrame(
        {"geometry": static.geometry.values, "label_id": static_ids},
        crs=static.crs,
    )

    seg_attrs = pd.concat([seg_new, seg_static], ignore_index=True)
    seg_attrs["fdd_days"] = (
        pd.to_datetime(seg_attrs["first_detection_date"]) - pd.Timestamp(RADD_EPOCH)
    ).dt.days.astype(np.int32)

    all_segs = pd.concat([new_segs, static_segs], ignore_index=True)
    all_segs = gpd.GeoDataFrame(all_segs, geometry="geometry", crs=new.crs)

    # Deterministic paint order for the label raster (later shapes overwrite
    # earlier ones in shared cells): new segments from latest to earliest
    # opening date, then pre-2019 roads. Where roads share a cell, the road
    # that existed first therefore wins, and EDT propagates that label.
    order = seg_attrs.assign(
        is_static=(seg_attrs.road_source == "static").astype(int),
        neg_fdd=-seg_attrs.fdd_days,
    ).sort_values(["is_static", "neg_fdd", "label_id"]).label_id.values
    rank = np.empty(int(seg_attrs.label_id.max()) + 1, dtype=np.int64)
    rank[order] = np.arange(len(order))
    all_segs["paint_rank"] = rank[all_segs.label_id.values]

    logger.info(
        f"  {n_new:,} new segs / {new.NetworkID.nunique():,} networks"
        f"  |  {len(static_segs):,} static segs"
    )
    return all_segs, seg_attrs


# ── Covariate reading ─────────────────────────────────────────────────────────

def read_raster_chunk(
    src: rasterio.DatasetReader,
    chunk_w: float, chunk_s: float,
    chunk_e: float, chunk_n: float,
    inner_rows: int, inner_cols: int,
    dtype=np.uint8,
    fill: int = 0,
) -> np.ndarray:
    """Nearest-neighbour sample of `src` at the centres of the 10 m RADD grid cells.

    Source row/col indices are computed from the dataset's own transform, so
    no fractional-window offsets are introduced. Target cells outside the
    source raster get `fill` (they are not clamped to edge values).
    """
    if src is None:
        raise RuntimeError("Required covariate raster is missing")
    t = src.transform
    lons = chunk_w + (np.arange(inner_cols) + 0.5) * PIXEL_DEG
    lats = chunk_n - (np.arange(inner_rows) + 0.5) * PIXEL_DEG
    cols = np.floor((lons - t.c) / t.a).astype(np.int64)
    rows = np.floor((lats - t.f) / t.e).astype(np.int64)
    ok_c = (cols >= 0) & (cols < src.width)
    ok_r = (rows >= 0) & (rows < src.height)
    result = np.full((inner_rows, inner_cols), fill, dtype=dtype)
    if not ok_c.any() or not ok_r.any():
        return result
    c0, c1 = int(cols[ok_c].min()), int(cols[ok_c].max())
    r0, r1 = int(rows[ok_r].min()), int(rows[ok_r].max())
    native = src.read(1, window=Window(c0, r0, c1 - c0 + 1, r1 - r0 + 1))
    sub = native[np.ix_(rows[ok_r] - r0, cols[ok_c] - c0)]
    result[np.ix_(np.where(ok_r)[0], np.where(ok_c)[0])] = sub.astype(dtype)
    return result


def tmf_condition_2018(
    transition: np.ndarray, defor_year: np.ndarray, degra_year: np.ndarray
) -> np.ndarray:
    """Forest condition at the end of 2018: 0 = not moist forest, 1 = intact, 2 = degraded."""
    not_deforested = (defor_year == 0) | (defor_year > TMF_BASELINE_YEAR)
    moist = np.isin(transition, TMF_MOIST_CLASSES) & not_deforested
    degraded = moist & (degra_year > 0) & (degra_year <= TMF_BASELINE_YEAR)
    out = np.zeros(transition.shape, dtype=np.uint8)
    out[moist] = TMF_INTACT
    out[degraded] = TMF_DEGRADED
    return out


# ── Chunk sampling data structures ───────────────────────────────────────────

class ChunkGrids(NamedTuple):
    """Raw 2D grids for one chunk, sliced to the inner (non-buffered) area."""
    nearest: np.ndarray    # int32, label_id of nearest road segment per pixel
    dist_arr: np.ndarray   # float64, distance in metres to nearest road
    radd: np.ndarray       # uint16, raw RADD values
    inner_rows: int
    inner_cols: int
    buf_rows: int          # buffered grid dimensions (for hansen_landscape)
    buf_cols: int
    bw: float              # buffered chunk bounds (west, south, east, north)
    bs: float
    be: float
    bn: float


class FilteredPixels(NamedTuple):
    """Per-pixel arrays after distance + ring + forest filtering."""
    net: np.ndarray     # int32, label_id of nearest segment
    dist: np.ndarray    # float64
    radd: np.ndarray    # uint16
    band: np.ndarray    # int8, index into RINGS
    row_ic: np.ndarray  # int, row within inner chunk
    col_ic: np.ndarray  # int, col within inner chunk
    tmf: np.ndarray     # uint8, TMF condition end-2018 (1 intact, 2 degraded)


# ── Chunk sampling helpers ────────────────────────────────────────────────────

def _voronoi_assign_chunk(
    chunk_w: float, chunk_s: float, chunk_e: float, chunk_n: float,
    all_segs: gpd.GeoDataFrame,
    sindex,
    tile_src: rasterio.DatasetReader,
) -> ChunkGrids | None:
    """Rasterize roads, run EDT, read RADD and slice to inner chunk.

    Returns a ChunkGrids NamedTuple, or None if the chunk has no road coverage
    or no RADD data.
    """
    bw = chunk_w - BUFFER_DEG
    bs = chunk_s - BUFFER_DEG
    be = chunk_e + BUFFER_DEG
    bn = chunk_n + BUFFER_DEG

    hits = list(sindex.intersection((bw, bs, be, bn)))
    if not hits:
        return None

    segs = all_segs.iloc[hits].sort_values("paint_rank")
    buf_cols = max(1, round((be - bw) / PIXEL_DEG))
    buf_rows = max(1, round((bn - bs) / PIXEL_DEG))
    buf_transform = tf_from_bounds(bw, bs, be, bn, buf_cols, buf_rows)

    shapes = [
        (mapping(geom), int(nid))
        for geom, nid in zip(segs.geometry, segs.label_id)
        if geom is not None and not geom.is_empty
    ]
    if not shapes:
        return None

    label_grid = rasterio.features.rasterize(
        shapes,
        out_shape=(buf_rows, buf_cols),
        transform=buf_transform,
        fill=0,
        dtype=np.int32,
    )

    has_road = label_grid != 0
    if not has_road.any():
        return None

    lat_mid = (chunk_s + chunk_n) / 2.0
    dy_m = PIXEL_DEG * 111_320.0
    dx_m = PIXEL_DEG * 111_320.0 * np.cos(np.radians(lat_mid))

    dist_buf, idx = distance_transform_edt(
        ~has_road, sampling=(dy_m, dx_m), return_indices=True
    )
    nearest_buf = label_grid[idx[0], idx[1]]
    del idx

    # Slice to inner chunk
    c0 = round((chunk_w - bw) / PIXEL_DEG)
    r0 = round((bn - chunk_n) / PIXEL_DEG)

    try:
        win = win_from_bounds(chunk_w, chunk_s, chunk_e, chunk_n, tile_src.transform)
        radd = tile_src.read(1, window=win)
    except Exception:
        return None

    if radd.size == 0:
        return None

    actual_rows, actual_cols = radd.shape
    inner_rows = min(round((chunk_n - chunk_s) / PIXEL_DEG), actual_rows)
    inner_cols = min(round((chunk_e - chunk_w) / PIXEL_DEG), actual_cols)

    return ChunkGrids(
        nearest=nearest_buf[r0: r0 + inner_rows, c0: c0 + inner_cols].copy(),
        dist_arr=dist_buf[r0: r0 + inner_rows, c0: c0 + inner_cols].copy(),
        radd=radd[:inner_rows, :inner_cols],
        inner_rows=inner_rows,
        inner_cols=inner_cols,
        buf_rows=buf_rows,
        buf_cols=buf_cols,
        bw=bw, bs=bs, be=be, bn=bn,
    )


def _filter_pixels(
    grids: ChunkGrids,
    chunk_w: float, chunk_s: float, chunk_e: float, chunk_n: float,
    hansen_src: rasterio.DatasetReader | None,
    treecover_src: rasterio.DatasetReader | None,
    tmf_srcs: tuple,
) -> FilteredPixels | None:
    """Flatten chunk grids and return only pixels that pass all filters.

    Filters applied (in order):
      1. Distance range: MIN_DIST_M <= dist <= MAX_DIST_M and nearest > 0
      2. Ring assignment: pixel falls within one of the RINGS bands
      3. Forest mask: >= TREECOVER_THRESHOLD canopy cover in 2000
                      AND no loss before 2019 (lossyear == 0 OR lossyear >= 19)
      4. Tropical moist forest (intact or degraded) at the end of 2018 according
         to TMF, approximating the forest domain monitored by RADD.
    """
    f_net = grids.nearest.ravel()
    f_dist = grids.dist_arr.ravel()
    f_radd = grids.radd.ravel()

    # Filter 1: distance range
    in_range = (f_dist >= MIN_DIST_M) & (f_dist <= MAX_DIST_M) & (f_net > 0)
    valid_idx = np.where(in_range)[0]
    if len(valid_idx) == 0:
        return None

    row_ic = valid_idx // grids.inner_cols
    col_ic = valid_idx % grids.inner_cols
    f_net = f_net[valid_idx]
    f_dist = f_dist[valid_idx]
    f_radd = f_radd[valid_idx]

    # Filter 2: ring assignment
    f_band = np.full(len(f_net), -1, dtype=np.int8)
    for i, (inner_m, outer_m, _) in enumerate(RINGS):
        f_band[(f_dist >= inner_m) & (f_dist < outer_m)] = i
    ring_mask = f_band >= 0
    if not ring_mask.any():
        return None

    f_net, f_dist, f_radd, f_band = (
        f_net[ring_mask], f_dist[ring_mask], f_radd[ring_mask], f_band[ring_mask]
    )
    row_ic, col_ic = row_ic[ring_mask], col_ic[ring_mask]

    # Filter 3: forest mask — pixels must be standing forest as of 1 Jan 2019
    hansen_grid = read_raster_chunk(
        hansen_src, chunk_w, chunk_s, chunk_e, chunk_n,
        grids.inner_rows, grids.inner_cols,
    )
    treecover_grid = read_raster_chunk(
        treecover_src, chunk_w, chunk_s, chunk_e, chunk_n,
        grids.inner_rows, grids.inner_cols,
    )
    f_lossyear = hansen_grid[row_ic, col_ic]
    f_treecover = treecover_grid[row_ic, col_ic]
    tmf_trans_src, tmf_defor_src, tmf_degra_src = tmf_srcs
    args = (chunk_w, chunk_s, chunk_e, chunk_n, grids.inner_rows, grids.inner_cols)
    tmf_2018 = tmf_condition_2018(
        read_raster_chunk(tmf_trans_src, *args)[row_ic, col_ic],
        read_raster_chunk(tmf_defor_src, *args, dtype=np.uint16)[row_ic, col_ic],
        read_raster_chunk(tmf_degra_src, *args, dtype=np.uint16)[row_ic, col_ic],
    )
    forest_mask = (
        (f_treecover >= TREECOVER_THRESHOLD)
        & ((f_lossyear == 0) | (f_lossyear >= 19))
        & (tmf_2018 > 0)
    )
    if not forest_mask.any():
        return None

    return FilteredPixels(
        tmf=tmf_2018[forest_mask],
        net=f_net[forest_mask],
        dist=f_dist[forest_mask],
        radd=f_radd[forest_mask],
        band=f_band[forest_mask],
        row_ic=row_ic[forest_mask],
        col_ic=col_ic[forest_mask],
    )


def _compute_hansen_landscape(
    grids: ChunkGrids,
    hansen_src: rasterio.DatasetReader | None,
    treecover_src: rasterio.DatasetReader | None,
    row_ic: np.ndarray,
    col_ic: np.ndarray,
) -> np.ndarray:
    """Focal fraction of prior-loss (2001-2018) forest pixels within FOCAL_RADIUS_M.

    Computed on the buffered chunk to avoid edge artifacts, then sliced back to
    the inner chunk positions given by (row_ic, col_ic).
    """
    focal_half_px = round(FOCAL_RADIUS_M / (PIXEL_DEG * 111_320))
    focal_size = 2 * focal_half_px + 1
    buf_pad = round(BUFFER_DEG / PIXEL_DEG)

    hansen_buf = read_raster_chunk(
        hansen_src, grids.bw, grids.bs, grids.be, grids.bn,
        grids.buf_rows, grids.buf_cols,
    )
    treecover_buf = read_raster_chunk(
        treecover_src, grids.bw, grids.bs, grids.be, grids.bn,
        grids.buf_rows, grids.buf_cols,
    )
    prior_loss = (
        (hansen_buf > 0) & (hansen_buf < 19) & (treecover_buf >= TREECOVER_THRESHOLD)
    ).astype(np.float32)
    focal_buf = uniform_filter(prior_loss, size=focal_size, mode="nearest")
    focal_inner = focal_buf[
        buf_pad: buf_pad + grids.inner_rows,
        buf_pad: buf_pad + grids.inner_cols,
    ]
    return focal_inner[row_ic, col_ic].astype(np.float32)


# ── Chunk sampling orchestrator ───────────────────────────────────────────────

def process_chunk_sample(
    chunk_w: float, chunk_s: float,
    chunk_e: float, chunk_n: float,
    all_segs: gpd.GeoDataFrame,
    sindex,
    arr_fdd: np.ndarray,
    arr_network_id: np.ndarray,
    arr_road_source: np.ndarray,
    arr_road_type: np.ndarray,
    tile_src: rasterio.DatasetReader,
    tmf_srcs: tuple,
    hansen_src: rasterio.DatasetReader,
    treecover_src: rasterio.DatasetReader,
    rng: np.random.Generator,
) -> pd.DataFrame | None:
    """Sample pixels in one chunk; return a DataFrame or None.

    Orchestrates: Voronoi assignment → pixel filtering → pre-sampling →
    covariate attachment → DataFrame construction.
    """
    grids = _voronoi_assign_chunk(chunk_w, chunk_s, chunk_e, chunk_n, all_segs, sindex, tile_src)
    if grids is None:
        return None

    pix = _filter_pixels(
        grids, chunk_w, chunk_s, chunk_e, chunk_n, hansen_src, treecover_src, tmf_srcs
    )
    if pix is None:
        return None

    hansen_landscape = _compute_hansen_landscape(
        grids, hansen_src, treecover_src, pix.row_ic, pix.col_ic
    )

    # Pre-sample
    ps = rng.random(len(pix.net)) < PRESAMPLE_FRAC
    if not ps.any():
        return None
    net = pix.net[ps]
    radd = pix.radd[ps]
    band = pix.band[ps]
    row_ic = pix.row_ic[ps]
    col_ic = pix.col_ic[ps]
    hansen_landscape = hansen_landscape[ps]
    tmf_2018 = pix.tmf[ps]

    # Derived columns
    safe_net = net.astype(np.int64)
    if safe_net.min() < 1 or safe_net.max() >= len(arr_fdd):
        raise RuntimeError("Nearest-segment label out of range")
    fdd_arr = arr_fdd[safe_net]
    # RADD encoding: confidence * 10_000 + days since RADD_EPOCH (2 = low, 3 = high)
    has_alert = (radd // 10_000) == RADD_HIGH_CONF
    alert_days = np.where(has_alert, radd % 10_000, 0).astype(np.int32)
    # OBS_DAYS is the day index of 1 Jan 2025 (exclusive end of observation)
    is_post = has_alert & (alert_days > fdd_arr) & (alert_days < OBS_DAYS)
    # Pixel already disturbed on/before its road opened: not at risk, excluded
    # from the modelling sample (kept in the pre-sample for script 08).
    pre_road_alert = has_alert & (alert_days <= fdd_arr)
    road_age = ((OBS_DAYS - fdd_arr) / 365.25).astype(np.float32)

    return pd.DataFrame({
        "network_id":       arr_network_id[safe_net],
        "road_source":      arr_road_source[safe_net],
        "road_type":        arr_road_type[safe_net],
        "ring_label":       np.array([RINGS[int(b)][2] for b in band]),
        "dist_m":           pix.dist[ps].astype(np.float32),
        "alert_post":       is_post.astype(np.int8),
        "alert_days":       alert_days,
        "fdd_days":         fdd_arr.astype(np.int32),
        "tmf_2018":         tmf_2018,
        "pre_road_alert":   pre_road_alert,
        "road_age":         road_age,
        "hansen_landscape": hansen_landscape,
        "lon":              (chunk_w + (col_ic + 0.5) * PIXEL_DEG).astype(np.float32),
        "lat":              (chunk_n - (row_ic + 0.5) * PIXEL_DEG).astype(np.float32),
    })


# ── Tile processing ───────────────────────────────────────────────────────────

def process_tile_sample(
    tile_name: str,
    tile_src: rasterio.DatasetReader,
    tmf_srcs: tuple,
    hansen_src: rasterio.DatasetReader,
    treecover_src: rasterio.DatasetReader,
    all_segs: gpd.GeoDataFrame,
    sindex,
    arr_fdd: np.ndarray,
    arr_network_id: np.ndarray,
    arr_road_source: np.ndarray,
    arr_road_type: np.ndarray,
    rng: np.random.Generator,
) -> list[pd.DataFrame]:
    tw, ts, te, tn = TILE_BOUNDS[tile_name]
    x_steps = np.arange(tw, te, CHUNK_DEG)
    y_steps = np.arange(ts, tn, CHUNK_DEG)
    total = len(x_steps) * len(y_steps)

    frames: list[pd.DataFrame] = []
    with tqdm(total=total, desc=f"  {tile_name}", unit="chunk") as pbar:
        for x0 in x_steps:
            for y0 in y_steps:
                x1 = min(float(x0 + CHUNK_DEG), te)
                y1 = min(float(y0 + CHUNK_DEG), tn)
                df = process_chunk_sample(
                    float(x0), float(y0), x1, y1,
                    all_segs, sindex,
                    arr_fdd, arr_network_id, arr_road_source, arr_road_type,
                    tile_src, tmf_srcs, hansen_src, treecover_src, rng,
                )
                if df is not None and len(df) > 0:
                    frames.append(df)
                pbar.update(1)

    return frames


# ── Final subsampling ─────────────────────────────────────────────────────────

def final_subsample(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Keep all cases (capped at TARGET_CASES) + CASE_CONTROL_RATIO:1 controls.

    Pixels with a high-confidence alert on/before their road's opening date
    are not at risk of a post-road alert and are removed first.
    """
    n0 = len(df)
    df = df[~df.pre_road_alert]
    logger.info(f"  Removed {n0 - len(df):,} pixels with a pre-road alert")
    cases = df[df.alert_post == 1]
    controls = df[df.alert_post == 0]

    n_cases = min(len(cases), TARGET_CASES)
    if len(cases) > n_cases:
        cases = cases.sample(n=n_cases, random_state=int(rng.integers(1 << 31)))

    n_ctrl = min(len(controls), CASE_CONTROL_RATIO * n_cases)
    controls = controls.sample(n=n_ctrl, random_state=int(rng.integers(1 << 31)))

    out = pd.concat([cases, controls], ignore_index=True)
    logger.info(
        f"  Final sample: {n_cases:,} cases + {n_ctrl:,} controls = {len(out):,} rows"
    )
    return out


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)

    all_segs, seg_attrs = load_roads()

    # Pre-build vectorised lookup arrays indexed by segment label_id
    max_nid = int(seg_attrs.label_id.max())
    arr_fdd = np.zeros(max_nid + 2, dtype=np.int32)
    arr_network_id = np.empty(max_nid + 2, dtype=object)
    arr_road_source = np.empty(max_nid + 2, dtype=object)
    arr_road_type = np.empty(max_nid + 2, dtype=object)
    arr_network_id[:] = ""
    arr_road_source[:] = ""
    arr_road_type[:] = ""

    for row in seg_attrs.itertuples(index=False):
        nid = int(row.label_id)
        arr_fdd[nid] = int(row.fdd_days)
        arr_network_id[nid] = str(row.network_id)
        arr_road_source[nid] = str(row.road_source)
        arr_road_type[nid] = str(row.road_type)

    logger.info("Building spatial index …")
    sindex = all_segs.sindex

    all_frames: list[pd.DataFrame] = []
    for tile_name, tile_path in RADD_TILES.items():
        if not tile_path.exists():
            raise FileNotFoundError(tile_path)

        logger.info(f"Processing tile {tile_name} …")
        with (
            rasterio.open(tile_path) as tile_src,
            rasterio.open(TMF_FILES[tile_name]) as tmf_trans_src,
            rasterio.open(TMF_DEFOR_FILES[tile_name]) as tmf_defor_src,
            rasterio.open(TMF_DEGRA_FILES[tile_name]) as tmf_degra_src,
            rasterio.open(HANSEN_FILES[tile_name]) as hansen_src,
            rasterio.open(TREECOVER_FILES[tile_name]) as treecover_src,
        ):
            tmf_srcs = (tmf_trans_src, tmf_defor_src, tmf_degra_src)
            frames = process_tile_sample(
                tile_name, tile_src, tmf_srcs, hansen_src, treecover_src,
                all_segs, sindex,
                arr_fdd, arr_network_id, arr_road_source, arr_road_type,
                rng,
            )
        all_frames.extend(frames)

    if not all_frames:
        logger.error("No pixel records produced.")
        return

    logger.info("Concatenating pre-sampled pixels …")
    pre = pd.concat(all_frames, ignore_index=True)
    logger.info(
        f"  Pre-sample: {len(pre):,} pixels, "
        f"{pre.alert_post.sum():,} alerts ({100*pre.alert_post.mean():.2f}%)"
    )
    logger.info("  road_source counts:\n" + str(pre.road_source.value_counts()))

    # Save full pre-sample for population-level descriptive figures (no land_status yet;
    # 04_enrich_covariates.py will add it to this file as well as pixel_sample.parquet)
    presample_cols = ["network_id", "road_source", "road_type", "ring_label",
                      "alert_post", "alert_days", "fdd_days", "pre_road_alert",
                      "tmf_2018", "road_age", "hansen_landscape", "lon", "lat"]
    pre[presample_cols].to_parquet(PRESAMPLE_PATH, index=False)
    logger.info(f"  Saved pre-sample ({len(pre):,} rows) → {PRESAMPLE_PATH}")

    if FREEZE_PIXEL_SAMPLE and OUT_PATH.exists():
        logger.info(
            "FREEZE_PIXEL_SAMPLE=True — skipping case-control subsample + slope "
            "attachment; %s left untouched. (Set FREEZE_PIXEL_SAMPLE=False to "
            "re-draw and overwrite it.)", OUT_PATH,
        )
        return

    logger.info(f"Subsampling to cases + {CASE_CONTROL_RATIO}:1 controls …")
    final = final_subsample(pre, rng)

    final = add_slope(final)

    final.to_parquet(OUT_PATH, index=False)
    logger.info(f"\nSaved {len(final):,} rows → {OUT_PATH}")
    logger.info("  road_source:\n" + str(final.road_source.value_counts()))
    logger.info("  ring_label:\n" + str(final.ring_label.value_counts()))
    logger.info("  tmf_2018:\n" + str(final.tmf_2018.value_counts()))

if __name__ == "__main__":
    main()
