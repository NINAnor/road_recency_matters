"""Script 04: Enrich pixel sample with land governance and settlement distance.

Two tasks run in sequence, both updating pixel_sample.parquet in place.

Task 1 — Land governance status
  Load WDPA Jul 2026 protected areas and GFW v2020 logging concessions.
  Assign land_status to every pixel: protected > concession > undesignated.
  Also updates pixel_presample.parquet if present.

Task 2 — Distance to nearest settlement
  Mosaic GHSL-BUILT-S R2023 (100 m, Mollweide) tiles covering the Congo Basin.
  Compute Euclidean Distance Transform (EDT) to nearest built-up pixel.
  Sample EDT at each pixel (lon, lat) and write dist_to_settlement column.

Inputs
------
  data/raw/wdpa/WDPA_Jul2026_Public_shp_{0,1,2}/WDPA_Jul2026_Public_shp-polygons.shp
  data/raw/concessions/gfw_logging_download_v2020.shp/gfw_logging_download_v2020.shp
  data/raw/ghsl/GHS_BUILT_S*.tif
  data/processed/pixel_sample.parquet
  data/processed/pixel_presample.parquet  (optional)

Outputs
-------
  data/processed/boundaries_protected.parquet
  data/processed/boundaries_concessions.parquet
  data/raw/ghsl/dist_to_settlement_100m.tif
  data/processed/pixel_sample.parquet   — updated with land_status + dist_to_settlement
  data/processed/pixel_presample.parquet — updated with land_status (if present)
"""

import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import rasterio.merge
import rasterio.transform
from pyproj import Transformer
from scipy.ndimage import distance_transform_edt

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parents[1]
PROCESSED   = ROOT / "data/processed"
PIXEL_SAMPLE    = PROCESSED / "pixel_sample.parquet"
PIXEL_PRESAMPLE = PROCESSED / "pixel_presample.parquet"

WDPA_DIR = ROOT / "data/raw/wdpa"
CONC_SHP = ROOT / "data/raw/concessions/gfw_logging_download_v2020.shp/gfw_logging_download_v2020.shp"

GHSL_DIR    = ROOT / "data/raw/ghsl"
EDT_OUT     = GHSL_DIR / "dist_to_settlement_100m.tif"
NODATA_GHSL = 65535

# ── Land governance constants ─────────────────────────────────────────────────
BBOX       = (7.5, -12.5, 32.5, 12.5)   # (minx, miny, maxx, maxy) EPSG:4326
CONGO_ISO3 = {"COD", "COG", "CMR", "CAF", "GAB", "GNQ"}


# ═════════════════════════════════════════════════════════════════════════════
# Task 1: Land governance
# ═════════════════════════════════════════════════════════════════════════════

STRICT_IUCN = {"Ia", "Ib", "II", "III", "IV"}


def is_strict_protected(wdpa: pd.DataFrame) -> pd.Series:
    """National protected areas with strict protection: IUCN Ia-IV or a national
    park designation. International designations (Ramsar sites, World Heritage
    Sites, UNESCO-MAB biosphere reserves) and multiple-use categories (V, VI,
    hunting areas, unreported categories other than national parks) are not
    counted as protected; they often overlap production forest."""
    national = wdpa["DESIG_TYPE"] == "National"
    strict_iucn = wdpa["IUCN_CAT"].isin(STRICT_IUCN)
    desig = wdpa["DESIG_ENG"].fillna("").str.lower() + " " + wdpa["DESIG"].fillna("").str.lower()
    national_park = desig.str.contains("national park|parc national", regex=True)
    return national & (strict_iucn | national_park)


def load_wdpa() -> gpd.GeoDataFrame:
    """Load all 3 WDPA polygon shards, filter to study area, status and
    strict national protected areas (see is_strict_protected)."""
    shards = []
    for i in range(3):
        path = WDPA_DIR / f"WDPA_Jul2026_Public_shp_{i}" / "WDPA_Jul2026_Public_shp-polygons.shp"
        logger.info("  Shard %d: reading …", i)
        gdf = gpd.read_file(path, bbox=BBOX)
        logger.info("  Shard %d: %d polygons within bbox", i, len(gdf))
        shards.append(gdf)

    wdpa = gpd.GeoDataFrame(pd.concat(shards, ignore_index=True), crs="EPSG:4326")
    # "Inscribed" is the status of World Heritage Sites; these are dropped by
    # is_strict_protected() below, which keeps national designations only.
    wdpa = wdpa[wdpa["STATUS"].isin(["Designated", "Inscribed"])].copy()
    wdpa["geometry"] = wdpa.geometry.buffer(0)
    wdpa = wdpa[wdpa.geometry.is_valid & ~wdpa.geometry.is_empty].reset_index(drop=True)
    logger.info("WDPA: %d designated/inscribed polygons", len(wdpa))

    wdpa["strict"] = is_strict_protected(wdpa)
    summary = (
        wdpa.groupby(["DESIG_TYPE", "DESIG_ENG", "IUCN_CAT", "strict"]).size()
        .rename("n_polygons").reset_index().sort_values("n_polygons", ascending=False)
    )
    summary.to_csv(PROCESSED / "wdpa_designation_summary.csv", index=False)
    logger.info("Kept %d strict national protected areas (of %d); summary → %s",
                int(wdpa.strict.sum()), len(wdpa), PROCESSED / "wdpa_designation_summary.csv")
    wdpa = wdpa[wdpa["strict"]].reset_index(drop=True)
    return wdpa[["SITE_ID", "NAME", "DESIG_ENG", "DESIG_TYPE", "IUCN_CAT", "STATUS",
                 "STATUS_YR", "ISO3", "geometry"]]


def load_concessions() -> gpd.GeoDataFrame:
    """Load GFW 2020 logging concessions for Congo Basin countries."""
    logger.info("  Reading GFW logging concessions …")
    gdf = gpd.read_file(CONC_SHP, bbox=BBOX)
    gdf = gdf[gdf["country"].isin(CONGO_ISO3)].copy()
    gdf["geometry"] = gdf.geometry.buffer(0)
    gdf = gdf[gdf.geometry.is_valid & ~gdf.geometry.is_empty].reset_index(drop=True)
    logger.info("Concessions: %d polygons | %s", len(gdf), gdf["country"].value_counts().to_dict())
    return gdf[["gfw_fid", "country", "name", "company", "area_ha", "geometry"]]


def assign_land_status(
    df: pd.DataFrame,
    prot: gpd.GeoDataFrame,
    conc: gpd.GeoDataFrame,
) -> pd.DataFrame:
    """Return df with a new land_status column (protected > concession > undesignated)."""
    pts = gpd.GeoDataFrame(
        index=df.index,
        geometry=gpd.points_from_xy(df["lon"].astype(float), df["lat"].astype(float)),
        crs="EPSG:4326",
    )

    logger.info("Spatial join — concessions …")
    conc_idx = gpd.sjoin(pts, conc[["geometry"]], how="inner", predicate="within").index.unique()
    logger.info("  %d pixels inside concessions", len(conc_idx))

    logger.info("Spatial join — protected areas …")
    prot_idx = gpd.sjoin(pts, prot[["geometry"]], how="inner", predicate="within").index.unique()
    logger.info("  %d pixels inside protected areas", len(prot_idx))

    status = pd.Series("undesignated", index=df.index, dtype="object")
    status.loc[conc_idx] = "concession"
    status.loc[prot_idx] = "protected"   # applied last → wins over concession

    df = df.copy()
    df["land_status"] = status

    vc = df["land_status"].value_counts()
    for s, n in vc.items():
        logger.info("  %-15s: %7d  (%.1f%%)", s, n, n / len(df) * 100)
    return df


def add_land_status() -> None:
    """Task 1: load boundaries, save parquets, update pixel sample."""
    PROCESSED.mkdir(parents=True, exist_ok=True)

    logger.info("Loading WDPA …")
    prot = load_wdpa()
    prot.to_parquet(PROCESSED / "boundaries_protected.parquet", index=False)
    logger.info("Saved boundaries_protected.parquet (%d polygons)", len(prot))

    logger.info("Loading concessions …")
    conc = load_concessions()
    conc.to_parquet(PROCESSED / "boundaries_concessions.parquet", index=False)
    logger.info("Saved boundaries_concessions.parquet (%d polygons)", len(conc))

    logger.info("Loading pixel sample …")
    df = pd.read_parquet(PIXEL_SAMPLE)
    logger.info("  %d rows", len(df))
    df = assign_land_status(df, prot, conc)
    df.to_parquet(PIXEL_SAMPLE, index=False)
    logger.info("Saved updated pixel_sample → %s", PIXEL_SAMPLE)

    if PIXEL_PRESAMPLE.exists():
        logger.info("Loading pixel pre-sample …")
        pre = pd.read_parquet(PIXEL_PRESAMPLE)
        logger.info("  %d rows", len(pre))
        pre = assign_land_status(pre, prot, conc)
        pre.to_parquet(PIXEL_PRESAMPLE, index=False)
        logger.info("Saved updated pixel_presample → %s", PIXEL_PRESAMPLE)
    else:
        logger.warning("pixel_presample.parquet not found — skipping (re-run 03_pixel_sample.py first)")


# ═════════════════════════════════════════════════════════════════════════════
# Task 2: Distance to nearest settlement
# ═════════════════════════════════════════════════════════════════════════════

def mosaic_tiles() -> tuple[np.ndarray, rasterio.Affine, rasterio.CRS]:
    # Multiple GeoTIFF are merged into one large numpy array covering the study area
    tifs = sorted(GHSL_DIR.glob("GHS_BUILT_S*.tif"))
    logger.info("Mosaicing %d GHSL tiles …", len(tifs))
    datasets = [rasterio.open(t) for t in tifs]
    mosaic, transform = rasterio.merge.merge(datasets, nodata=NODATA_GHSL)
    crs = datasets[0].crs
    for ds in datasets:
        ds.close()
    return mosaic[0], transform, crs  # shape: (H, W)


def compute_edt(
    # Mosaic turned into a binary mask (built = pixel > 0), then compute edt on the entire raster
    # For every single pixel, we get the distance to nearest settlement
    mosaic: np.ndarray, transform: rasterio.Affine, crs: rasterio.CRS
) -> tuple[np.ndarray, rasterio.Affine, rasterio.CRS]:
    """Return EDT raster in metres (float32). sampling=100 converts pixel distances to metres."""
    logger.info("Computing binary built-up mask …")
    built = (mosaic > 0) & (mosaic != NODATA_GHSL)
    logger.info("  Built-up pixels: %d / %d (%.2f%%)", built.sum(), built.size, 100 * built.mean())
    logger.info("Running EDT (this may take ~1-2 min) …")
    edt_m = distance_transform_edt(~built, sampling=100.0).astype(np.float32)
    return edt_m, transform, crs


def save_edt(edt_m: np.ndarray, transform: rasterio.Affine, crs: rasterio.CRS) -> None:
    profile = {
        "driver": "GTiff",
        "dtype": "float32",
        "width": edt_m.shape[1],
        "height": edt_m.shape[0],
        "count": 1,
        "crs": crs,
        "transform": transform,
        "compress": "lzw",
        "nodata": -1.0,
    }
    with rasterio.open(EDT_OUT, "w", **profile) as dst:
        dst.write(edt_m[np.newaxis, :, :])
    logger.info("EDT raster saved → %s", EDT_OUT)


def sample_edt(
    edt_m: np.ndarray,
    transform: rasterio.Affine,
    crs: rasterio.CRS,
    lons: np.ndarray,
    lats: np.ndarray,
) -> np.ndarray:
    """Reproject lon/lat (WGS84) → Mollweide, then sample EDT by row/col."""
    logger.info("Reprojecting coordinates to Mollweide …")
    t = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    xs, ys = t.transform(lons, lats)
    rows, cols = rasterio.transform.rowcol(transform, xs, ys)
    rows = np.clip(np.array(rows), 0, edt_m.shape[0] - 1)
    cols = np.clip(np.array(cols), 0, edt_m.shape[1] - 1)
    return edt_m[rows, cols]


def add_dist_settlement() -> None:
    """Task 2: mosaic GHSL tiles, compute EDT, sample at pixel locations."""
    mosaic, transform, crs = mosaic_tiles()
    logger.info("Mosaic shape: %s, CRS: %s", mosaic.shape, crs)

    edt_m, transform, crs = compute_edt(mosaic, transform, crs)
    del mosaic
    logger.info("EDT stats: min=%.0f m, mean=%.0f m, max=%.0f m",
                edt_m.min(), edt_m.mean(), edt_m.max())

    save_edt(edt_m, transform, crs)

    logger.info("Sampling EDT at pixel locations …")
    df = pd.read_parquet(PIXEL_SAMPLE)
    logger.info("  Pixel sample: %d rows", len(df))
    pre = pd.read_parquet(PIXEL_PRESAMPLE)
    logger.info("  Pixel pre-sample: %d rows", len(pre))

    dist = sample_edt(edt_m, transform, crs, df["lon"].values, df["lat"].values)
    pre_dist = sample_edt(edt_m, transform, crs, pre["lon"].values, pre["lat"].values)
    del edt_m

    df["dist_to_settlement"] = dist
    pre["dist_to_settlement"] = pre_dist
    logger.info("  dist_to_settlement: min=%.0f m, mean=%.0f m, max=%.0f m",
                dist.min(), dist.mean(), dist.max())
    logger.info("  Zero-distance pixels (inside settlements): %d", (dist == 0).sum())

    # Network-level settlement distance: median over the outcome-unconditioned
    # pre-sample (uniform random pixels), so the case-control selection cannot
    # change a network's covariate value.
    net_median = pre.groupby("network_id")["dist_to_settlement"].median()
    pre["dist_to_settlement_net"] = pre["network_id"].map(net_median).astype(np.float32)
    df["dist_to_settlement_net"] = df["network_id"].map(net_median).astype(np.float32)
    n_missing = int(df["dist_to_settlement_net"].isna().sum())
    if n_missing:
        raise RuntimeError(f"{n_missing} sample pixels have no pre-sample network median")

    df.to_parquet(PIXEL_SAMPLE, index=False)
    logger.info("Updated pixel_sample saved → %s", PIXEL_SAMPLE)
    pre.to_parquet(PIXEL_PRESAMPLE, index=False)
    logger.info("Updated pixel_presample saved → %s", PIXEL_PRESAMPLE)


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def main() -> None:
    logger.info("=== Task 1: Land governance status ===")
    add_land_status()

    logger.info("=== Task 2: Distance to nearest settlement ===")
    add_dist_settlement()


if __name__ == "__main__":
    main()
