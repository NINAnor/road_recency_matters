"""Script 01: Prepare and classify Congo Basin road segments.

Loads the 2019-2023 road events (Mollweide CRS), reprojects to WGS84,
clips to the Congo Basin, and classifies each segment relative to the
Kleinschroth pre-2019 road network.

Per-segment classification (priority order):
  connector  : both endpoints within CONNECT_M of active static roads
  junction   : one endpoint within CONNECT_M of active road body (T-intersection)
  extension  : one endpoint within CONNECT_M of active road endpoint
  reopening  : >= REOPEN_OVERLAP_FRAC of segment length within REOPEN_BUF_M
               of any abandoned road (old_abando / new_abando)
  proximate  : centroid within PIONEER_M of an active static road, no endpoint
               connection, and not classified as reopening
  pioneer    : centroid > PIONEER_M from any active road and not reopening

Post-processing (applied after per-segment classification):

  Step A — Network-level reopening (Fix 1, threshold REOPEN_NET_FRAC):
    If >= REOPEN_NET_FRAC of a network's segments are labelled "reopening",
    all "pioneer" and "proximate" segments in that network are also reclassified
    as "reopening". This captures the full branching tree of a reopened corridor.
    connector/junction/extension segments keep their label (they connect to
    active roads, not abandoned ones).

  Step B — Merge junction + extension into proximate:
    junction and extension segments share the same ecological role as proximate
    (densification/extension of the active network) and are reclassified as
    "proximate" for analysis. Only "connector" remains as a distinct category
    that is excluded from modelling.

Final road_type values written to parquet:
  pioneer, proximate, reopening, connector

Outputs:
  data/processed/roads_new.parquet     enriched 2019+ segments (WGS84)
  data/processed/roads_static.parquet  Kleinschroth open in-forest roads (WGS84)

Usage:
    uv run python scripts/01_prepare_roads.py
"""

import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import STRtree
from shapely import distance as shapely_distance
from shapely.geometry import Point
from shapely.ops import unary_union
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

# ── paths ──────────────────────────────────────────────────────────────────
ROAD_NEW_SHP = Path("data/raw/roads/forestroads_afr_2019-01_2023-12.shp")
ROAD_STATIC_SHP = Path(
    "data/raw/roads_pre_2019/Kleinschroth_etal_2019_NatSust_data.shp"
)
OUT_DIR = Path("data/processed")

# ── spatial parameters ─────────────────────────────────────────────────────
# Bounding box covering Congo Basin countries (WGS84: west, south, east, north)
CONGO_BBOX = (8.0, -14.0, 32.0, 14.0)

# Classification thresholds (metres, in EPSG:3857)
CONNECT_M = 50.0    # max distance for an endpoint to "connect" to a static road
ENDPOINT_M = 100.0  # max distance from road's own endpoint to call it an endpoint-connection
PIONEER_M = 2000.0  # min centroid distance from active roads to call a segment "pioneer"

# Reopening detection: buffer around abandoned roads + minimum overlap fraction
REOPEN_BUF_M = 100.0        # buffer around abandoned road geometries (m)
REOPEN_OVERLAP_FRAC = 0.50  # min fraction of new road length within buffer

# Network-level reopening: min fraction of a network's segments already
# labelled "reopening" to trigger reclassification of the whole network
REOPEN_NET_FRAC = 0.10

# Kleinschroth classes treated as active vs abandoned road infrastructure
ACTIVE_CLASSES = {"old_open", "new_open"}
ABANDONED_CLASSES = {"old_abando", "new_abando"}


# ── helpers ────────────────────────────────────────────────────────────────

def _endpoint_connection_type(pt: Point, road_geom, endpoint_m: float) -> str:
    """Return 'road_endpoint' if pt connects near a road endpoint, else 'road_body'."""
    proj_dist = road_geom.project(pt)
    if proj_dist < endpoint_m or (road_geom.length - proj_dist) < endpoint_m:
        return "road_endpoint"
    return "road_body"


def compute_reopening_flags(
    new_proj: gpd.GeoDataFrame,
    abandoned_proj: gpd.GeoDataFrame,
) -> np.ndarray:
    """Return boolean array: True where >= REOPEN_OVERLAP_FRAC of the new
    road's length falls within REOPEN_BUF_M of any abandoned road."""
    n = len(new_proj)
    flags = np.zeros(n, dtype=bool)

    if len(abandoned_proj) == 0:
        return flags

    logger.info(
        f"Buffering {len(abandoned_proj):,} abandoned roads by {REOPEN_BUF_M:.0f} m …"
    )
    abandoned_buf = abandoned_proj.geometry.buffer(REOPEN_BUF_M).values
    tree = STRtree(abandoned_buf)

    logger.info("Computing overlap fractions for reopening classification …")
    geoms = new_proj.geometry.values
    for i, geom in enumerate(tqdm(geoms, desc="Reopening")):
        road_len = geom.length
        if road_len == 0:
            continue
        candidates = tree.query(geom)
        if len(candidates) == 0:
            continue
        combined = unary_union(abandoned_buf[candidates])
        overlap_len = geom.intersection(combined).length
        if overlap_len / road_len >= REOPEN_OVERLAP_FRAC:
            flags[i] = True

    logger.info(f"  {flags.sum():,} segments flagged as potential reopening")
    return flags


def classify_road_types(
    new_proj: gpd.GeoDataFrame,
    static_proj: gpd.GeoDataFrame,
    abandoned_proj: gpd.GeoDataFrame,
) -> tuple[list[str], list[float]]:
    """Classify road type and compute distance to nearest active static road.

    Priority: connector/junction/extension > reopening > proximate > pioneer

    Both GeoDataFrames must be in the same projected CRS (metres).

    Returns (road_types, dist_to_static_m) lists aligned with new_proj index.
    """
    static_geoms = static_proj.geometry.values

    if len(static_geoms) == 0:
        logger.warning("No active static roads found — all segments will be 'pioneer'")
        return ["pioneer"] * len(new_proj), [float("inf")] * len(new_proj)

    # ── Step 1: endpoint connection check against active roads ───────────────
    tree = STRtree(static_geoms)

    geoms = new_proj.geometry.values
    n = len(geoms)

    logger.info(f"Building endpoint arrays for {n:,} segments …")
    p1_arr = np.empty(n, dtype=object)
    p2_arr = np.empty(n, dtype=object)
    cent_arr = np.empty(n, dtype=object)
    for i, g in enumerate(geoms):
        coords = list(g.coords)
        p1_arr[i] = Point(coords[0])
        p2_arr[i] = Point(coords[-1])
        cent_arr[i] = g.centroid

    logger.info("Running STRtree nearest queries (vectorised) …")
    p1_idx = tree.nearest(p1_arr)
    p2_idx = tree.nearest(p2_arr)
    cent_idx = tree.nearest(cent_arr)

    p1_dists = shapely_distance(p1_arr, static_geoms[p1_idx])
    p2_dists = shapely_distance(p2_arr, static_geoms[p2_idx])
    cent_dists = shapely_distance(cent_arr, static_geoms[cent_idx])

    # ── Step 2: reopening flags ──────────────────────────────────────────────
    reopening_flags = compute_reopening_flags(new_proj, abandoned_proj)

    # ── Step 3: assign final road type ───────────────────────────────────────
    logger.info("Classifying road types …")
    road_types: list[str] = []

    for i in tqdm(range(n), desc="Classify"):
        c1 = bool(p1_dists[i] < CONNECT_M)
        c2 = bool(p2_dists[i] < CONNECT_M)

        if c1 and c2:
            road_type = "connector"
        elif c1 or c2:
            if c1:
                ct = _endpoint_connection_type(p1_arr[i], static_geoms[p1_idx[i]], ENDPOINT_M)
            else:
                ct = _endpoint_connection_type(p2_arr[i], static_geoms[p2_idx[i]], ENDPOINT_M)
            road_type = "extension" if ct == "road_endpoint" else "junction"
        elif reopening_flags[i]:
            # Overlaps substantially with an abandoned road - reopening regardless
            # of whether it is also near an active road
            road_type = "reopening"
        elif cent_dists[i] <= PIONEER_M:
            road_type = "proximate"
        else:
            road_type = "pioneer"

        road_types.append(road_type)

    return road_types, list(cent_dists)


# ── main ───────────────────────────────────────────────────────────────────

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    Path("figures/analysis").mkdir(parents=True, exist_ok=True)

    # ── Load and prepare new roads ─────────────────────────────────────────
    logger.info("Loading 2019+ road shapefile …")
    new_raw = gpd.read_file(ROAD_NEW_SHP)
    logger.info(f"  raw: {len(new_raw):,} segments, CRS={new_raw.crs.to_epsg()}")

    new_wgs = new_raw.to_crs("EPSG:4326")
    west, south, east, north = CONGO_BBOX
    new_clipped = new_wgs.cx[west:east, south:north].copy()
    logger.info(f"  after Congo Basin clip: {len(new_clipped):,} segments")

    new_clipped = new_clipped.reset_index(drop=True)
    new_clipped["seg_id"] = new_clipped.index

    # Detection date (first day of detection month)
    new_clipped["first_detection_date"] = pd.to_datetime(
        new_clipped["Year"].astype(int).astype(str)
        + "-"
        + new_clipped["Month"].astype(int).astype(str).str.zfill(2)
        + "-01"
    )

    # WGS84 centroid lon/lat for later use
    centroids_wgs = new_clipped.geometry.centroid
    new_clipped["lon"] = centroids_wgs.x
    new_clipped["lat"] = centroids_wgs.y

    # ── Load and prepare static roads ──────────────────────────────────────
    logger.info("Loading Kleinschroth pre-2019 roads …")
    static_raw = gpd.read_file(ROAD_STATIC_SHP)
    logger.info(f"  raw: {len(static_raw):,} segments")

    static_open = static_raw[static_raw["class"].isin(ACTIVE_CLASSES)].copy()
    static_clipped = static_open.cx[west:east, south:north].copy().reset_index(drop=True)
    logger.info(
        f"  after filtering to {ACTIVE_CLASSES} and Congo clip: {len(static_clipped):,} segments"
    )

    static_abandoned = static_raw[static_raw["class"].isin(ABANDONED_CLASSES)].copy()
    static_abandoned_clipped = static_abandoned.cx[west:east, south:north].copy().reset_index(drop=True)
    logger.info(
        f"  abandoned roads ({ABANDONED_CLASSES}) after Congo clip: {len(static_abandoned_clipped):,} segments"
    )

    # ── Project to EPSG:3857 for distance calculations ─────────────────────
    new_proj = new_clipped.to_crs("EPSG:3857")
    static_proj = static_clipped.to_crs("EPSG:3857")
    abandoned_proj = static_abandoned_clipped.to_crs("EPSG:3857")

    # ── Classify road types ─────────────────────────────────────────────────
    road_types, dist_to_static = classify_road_types(new_proj, static_proj, abandoned_proj)

    new_clipped["road_type"] = road_types
    new_clipped["dist_to_static_m"] = dist_to_static

    # ── Post-processing Step A: network-level reopening ─────────────────────
    # For each network where >= REOPEN_NET_FRAC of segments are individually
    # labelled "reopening", reclassify all "pioneer" and "proximate" segments
    # in that network to "reopening" as well.
    # connector/junction/extension keep their label (they attach to active roads).
    logger.info("Applying network-level reopening reclassification …")
    net_reopen_frac = (
        new_clipped.groupby("NetworkID")["road_type"]
        .apply(lambda s: (s == "reopening").mean())
    )
    reopen_networks = net_reopen_frac[net_reopen_frac >= REOPEN_NET_FRAC].index
    logger.info(f"  {len(reopen_networks):,} networks meet the >= {REOPEN_NET_FRAC:.0%} threshold")

    reclassify_mask = (
        new_clipped["NetworkID"].isin(reopen_networks)
        & new_clipped["road_type"].isin(["pioneer", "proximate"])
    )
    new_clipped.loc[reclassify_mask, "road_type"] = "reopening"
    logger.info(f"  {reclassify_mask.sum():,} additional segments reclassified to reopening")

    # ── Post-processing Step B: junction + extension → proximate ─────────────
    # junction and extension serve the same ecological role as proximate
    # (densifying / extending the active network) and are merged for analysis.
    # Only "connector" remains as a separate excluded category.
    junc_ext_mask = new_clipped["road_type"].isin(["junction", "extension"])
    new_clipped.loc[junc_ext_mask, "road_type"] = "proximate"
    logger.info(f"  {junc_ext_mask.sum():,} junction/extension segments merged into proximate")

    # ── Log final type distribution ─────────────────────────────────────────
    counts = new_clipped["road_type"].value_counts()
    logger.info("\nFinal road type distribution:\n" + counts.to_string())
    pct = counts / counts.sum() * 100
    logger.info("\nFinal road type percentages:\n" + pct.round(1).to_string())

    # ── Save outputs ────────────────────────────────────────────────────────
    new_out = OUT_DIR / "roads_new.parquet"
    static_out = OUT_DIR / "roads_static.parquet"

    new_clipped.to_parquet(new_out, index=False)
    static_clipped.to_parquet(static_out, index=False)

    logger.info(f"\nSaved {new_out}  ({len(new_clipped):,} rows)")
    logger.info(f"Saved {static_out}  ({len(static_clipped):,} rows)")


if __name__ == "__main__":
    main()
