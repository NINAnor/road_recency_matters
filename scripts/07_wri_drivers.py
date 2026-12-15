"""
07_wri_drivers.py
=================
Descriptive analysis of WRI Global Drivers Model (GDM) v1.3 (Sims et al. 2025)
by road category, restricted to alert pixels (alert_post == 1).

Data source (Cloud Optimized GeoTIFF, CC-BY):
  https://lcl.wridata.org/drivers_of_loss/1_km/raw/drivers_forest_loss_1km_2001_2025_v1_3.tif

Band 1 - dominant driver classification:
  1 = Permanent agriculture
  2 = Hard commodities
  3 = Shifting cultivation
  4 = Logging
  5 = Wildfire
  6 = Settlements and infrastructure
  7 = Other natural disturbances
  255 = NoData

Robustness notes:
  - Extraction uses rasterio.DatasetReader.sample() to avoid fractional-window
    offset bug that occurred with from_bounds() + manual rowcol conversion.
  - NoData is spatially biased (rates: reopening ~28%, pioneer/proximate ~17%,
    static ~2%). Reported and acknowledged as a limitation.
  - Many 10 m alert pixels share the same 1 km GDM cell (~3.2 pixels/cell on
    average). A deduplicated sensitivity check (one random pixel per GDM cell)
    is run alongside the full-sample analysis.

Outputs:
  data/processed/wri_driver_contingency.csv      — raw counts (road_type x driver)
  data/processed/wri_driver_contingency_dedup.csv — deduplicated counts
  data/processed/wri_driver_nodata_rates.csv      — NoData rates by road_type
  data/processed/wri_driver_stats.csv             — chi2, Cramer's V (full + dedup)
  data/processed/wri_driver_residuals.csv         — adjusted residuals (full sample)
  figures/analysis/FS8_drivers.{png,pdf}  (a: one alert pixel per GDM cell; b: all alert pixels)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from scipy.stats import chi2_contingency

# ── paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data/processed/pixel_sample.parquet"
COG_URL = (
    "https://lcl.wridata.org/drivers_of_loss/1_km/raw/"
    "drivers_forest_loss_1km_2001_2025_v1_3.tif"
)
OUT_DIR = ROOT / "data/processed"
FIG_DIR = ROOT / "figures/analysis"
FIG_DIR.mkdir(parents=True, exist_ok=True)

DRIVER_LABELS = {
    1: "Permanent agri.",
    2: "Hard commodities",
    3: "Shifting cultiv.",
    4: "Logging",
    5: "Wildfire",
    6: "Settlements",
    7: "Other disturbance",
}

ROAD_ORDER = ["pioneer", "proximate", "reopening", "static"]
RING_ORDER = ["30-100m", "100-250m", "250-500m", "500-1km", "1-2km", "2-5km"]


# ── extraction ─────────────────────────────────────────────────────────────────
def extract_drivers(lons: np.ndarray, lats: np.ndarray) -> np.ndarray:
    """
    Extract GDM dominant driver (band 1) at each (lon, lat) using
    rasterio.sample() — avoids fractional window offset issues.
    Returns uint8 array; 255 = NoData.
    """
    coords = list(zip(lons.tolist(), lats.tolist()))
    with rasterio.open(COG_URL) as src:
        vals = [v[0] for v in src.sample(coords, indexes=1)]
    return np.array(vals, dtype=np.uint8)


def assign_gdm_cell(lons: np.ndarray, lats: np.ndarray) -> np.ndarray:
    """
    Return a unique integer cell ID for each point based on the GDM raster
    grid (read from the raster itself), used to deduplicate within-cell
    pseudoreplication. cell_id = row * ncols + col.
    """
    with rasterio.open(COG_URL) as src:
        rows, cols = rasterio.transform.rowcol(src.transform, lons, lats, op=np.floor)
        ncols = src.width
    return np.asarray(rows, dtype=np.int64) * ncols + np.asarray(cols, dtype=np.int64)


# ── statistical helpers ────────────────────────────────────────────────────────
def cramers_v(chi2: float, n: int, k: int, r: int) -> float:
    """Cramér's V with bias correction."""
    phi2 = chi2 / n
    phi2c = max(0, phi2 - (k - 1) * (r - 1) / (n - 1))
    kc = k - (k - 1) ** 2 / (n - 1)
    rc = r - (r - 1) ** 2 / (n - 1)
    return np.sqrt(phi2c / min(kc - 1, rc - 1))


def adjusted_residuals(ct: np.ndarray) -> np.ndarray:
    """Adjusted (standardised) residuals for a contingency table."""
    _, _, _, expected = chi2_contingency(ct)
    n = ct.sum()
    row_sums = ct.sum(axis=1, keepdims=True)
    col_sums = ct.sum(axis=0, keepdims=True)
    return (ct - expected) / np.sqrt(
        expected * (1 - row_sums / n) * (1 - col_sums / n)
    )


def run_chi2(ct_df: pd.DataFrame) -> dict:
    ct = ct_df.values
    chi2, p, dof, _ = chi2_contingency(ct)
    n = ct.sum()
    k, r = ct.shape
    v = cramers_v(chi2, n, k, r)
    return {"chi2": chi2, "p": p, "dof": dof, "n": n, "cramers_v": v}


def build_contingency(df: pd.DataFrame) -> pd.DataFrame:
    ct = df.groupby(["road_type", "driver_label"]).size().unstack(fill_value=0)
    ct = ct.reindex([r for r in ROAD_ORDER if r in ct.index])
    driver_cols = [
        DRIVER_LABELS[k]
        for k in sorted(DRIVER_LABELS)
        if DRIVER_LABELS[k] in ct.columns
    ]
    return ct.reindex(columns=driver_cols, fill_value=0)


# ── figure ─────────────────────────────────────────────────────────────────────
def draw_proportion_matrix(ax, ct_df: pd.DataFrame, title: str):
    """Heatmap on `ax`: rows = road type, columns = driver, cells = % of row."""
    proportions = ct_df.div(ct_df.sum(axis=1), axis=0) * 100
    row_palette = {
        "pioneer":   "#C45B28",
        "proximate": "#2A7F7F",
        "reopening": "#7A5195",
        "static":    "#5B7C99",
    }
    row_labels = {
        "pioneer":   "Pioneer",
        "proximate": "Proximate",
        "reopening": "Reopening",
        "static":    "Pre-2019",
    }
    im = ax.imshow(proportions.values, aspect="auto", cmap="OrRd", vmin=0, vmax=100)
    ax.set_xticks(range(len(proportions.columns)))
    ax.set_xticklabels(proportions.columns, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(proportions.index)))
    ax.set_yticklabels(
        [f"{row_labels.get(r, r)}\n(n={int(ct_df.loc[r].sum()):,})" for r in proportions.index],
        fontsize=8,
    )
    for ytick, row_name in zip(ax.get_yticklabels(), proportions.index):
        ytick.set_color(row_palette.get(row_name, "#333333"))
        ytick.set_fontweight("bold")
    ax.set_title(title, fontsize=9, loc="left")
    for i in range(proportions.shape[0]):
        for j in range(proportions.shape[1]):
            val = proportions.values[i, j]
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=7.5,
                    color="white" if val > 58 else "#252525",
                    fontweight="bold" if val > 30 else "normal")
    for spine in ax.spines.values():
        spine.set_visible(False)
    return im


def fig_drivers(ct_dedup: pd.DataFrame, ct_full: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(2, 1, figsize=(7.09, 6.4), sharex=True)
    im = draw_proportion_matrix(axes[0], ct_dedup, "(a) One alert pixel per 1 km driver cell")
    draw_proportion_matrix(axes[1], ct_full, "(b) All alert pixels")
    axes[1].set_xlabel("Dominant driver of forest loss (WRI GDM v1.3; Sims et al. 2025)",
                       fontsize=8.5)
    cb = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.02)
    cb.set_label("% of alert pixels per road type", fontsize=8)
    cb.ax.tick_params(labelsize=7.5)
    return fig


# ── main ───────────────────────────────────────────────────────────────────────
def main() -> None:
    print("Loading pixel sample …")
    df = pd.read_parquet(
        SAMPLE,
        columns=["road_type", "ring_label", "alert_post", "lon", "lat"],
    )
    alerts = df[(df.alert_post == 1) & df.road_type.isin(ROAD_ORDER)].copy()
    alerts = alerts.reset_index(drop=True)
    print(f"  Alert pixels: {len(alerts):,}")

    # ── extraction ──────────────────────────────────────────────────────────
    print("Extracting WRI GDM driver values via src.sample() …")
    alerts["driver"] = extract_drivers(alerts["lon"].values, alerts["lat"].values)

    # ── NoData bias report ──────────────────────────────────────────────────
    alerts["nodata"] = alerts["driver"] == 255
    nodata_rates = (
        alerts.groupby("road_type")["nodata"]
        .agg(nodata_n="sum", total="count")
        .assign(nodata_rate=lambda x: x.nodata_n / x.total)
    )
    nodata_rates.to_csv(OUT_DIR / "wri_driver_nodata_rates.csv")
    print("\nNoData rates by road_type:")
    print(nodata_rates.to_string())

    # drop NoData for analysis
    n_before = len(alerts)
    alerts = alerts[~alerts["nodata"]].copy()
    print(f"\n  Dropped {n_before - len(alerts):,} NoData pixels "
          f"({100*(n_before-len(alerts))/n_before:.1f}%)")
    alerts["driver_label"] = alerts["driver"].map(DRIVER_LABELS)

    # ── GDM cell IDs for deduplication ──────────────────────────────────────
    alerts["gdm_cell"] = assign_gdm_cell(alerts["lon"].values, alerts["lat"].values)
    n_unique_cells = alerts["gdm_cell"].nunique()
    print(f"\n  Unique GDM 1 km cells: {n_unique_cells:,} "
          f"(mean {len(alerts)/n_unique_cells:.1f} pixels/cell)")

    # deduplicated sample: one random pixel per GDM cell
    rng = np.random.default_rng(42)
    dedup = (
        alerts.groupby("gdm_cell", group_keys=False)
        .apply(lambda g: g.sample(1, random_state=int(rng.integers(1e9))),
               include_groups=False)
        .reset_index(drop=True)
    )
    print(f"  Deduplicated sample: {len(dedup):,} pixels")

    # ── full-sample contingency table ────────────────────────────────────────
    ct_full = build_contingency(alerts)
    ct_full.to_csv(OUT_DIR / "wri_driver_contingency.csv")
    print("\nContingency table — full sample (counts):")
    print(ct_full.to_string())

    stats_full = run_chi2(ct_full)
    print(
        f"\nFull sample:  chi2={stats_full['chi2']:.1f}, "
        f"df={stats_full['dof']}, p={stats_full['p']:.2e}, "
        f"Cramer's V={stats_full['cramers_v']:.4f}, n={stats_full['n']:,}"
    )

    resid_full = adjusted_residuals(ct_full.values)
    resid_df = pd.DataFrame(
        resid_full, index=ct_full.index, columns=ct_full.columns
    )
    resid_df.to_csv(OUT_DIR / "wri_driver_residuals.csv")
    print("\nAdjusted residuals (full sample):")
    print(resid_df.round(2).to_string())

    # ── deduplicated sensitivity check ───────────────────────────────────────
    ct_dedup = build_contingency(dedup)
    ct_dedup.to_csv(OUT_DIR / "wri_driver_contingency_dedup.csv")
    print("\nContingency table — deduplicated (counts):")
    print(ct_dedup.to_string())

    stats_dedup = run_chi2(ct_dedup)
    print(
        f"\nDeduplicated: chi2={stats_dedup['chi2']:.1f}, "
        f"df={stats_dedup['dof']}, p={stats_dedup['p']:.2e}, "
        f"Cramer's V={stats_dedup['cramers_v']:.4f}, n={stats_dedup['n']:,}"
    )

    prop_dedup = ct_dedup.div(ct_dedup.sum(axis=1), axis=0).round(4)
    print("\nProportions (deduplicated):")
    print(prop_dedup.to_string())

    # ── proportions comparison ───────────────────────────────────────────────
    prop_full = ct_full.div(ct_full.sum(axis=1), axis=0).round(4)
    print("\nProportions (full sample):")
    print(prop_full.to_string())

    # ── ring-stratified stats (full sample) ─────────────────────────────────
    ring_stats = []
    for ring in RING_ORDER:
        sub = alerts[alerts.ring_label == ring]
        if len(sub) < 100:
            continue
        ct = build_contingency(sub)
        if ct.shape[0] < 2 or ct.shape[1] < 2:
            continue
        s = run_chi2(ct)
        s["ring_label"] = ring
        s["sample"] = "full"
        ring_stats.append(s)

    # ring-stratified stats (deduplicated)
    for ring in RING_ORDER:
        sub = dedup[dedup.ring_label == ring]
        if len(sub) < 100:
            continue
        ct = build_contingency(sub)
        if ct.shape[0] < 2 or ct.shape[1] < 2:
            continue
        s = run_chi2(ct)
        s["ring_label"] = ring
        s["sample"] = "dedup"
        ring_stats.append(s)

    stats_rows = [
        {"ring_label": "overall", "sample": "full", **stats_full},
        {"ring_label": "overall", "sample": "dedup", **stats_dedup},
    ] + ring_stats
    stats_df = pd.DataFrame(stats_rows)
    stats_df.to_csv(OUT_DIR / "wri_driver_stats.csv", index=False)
    print(f"\nStats saved → {OUT_DIR / 'wri_driver_stats.csv'}")

    # ── figure (Supplementary Figure S8) ─────────────────────────────────────
    fig = fig_drivers(ct_dedup, ct_full)
    for ext in ("png", "pdf"):
        out_path = FIG_DIR / f"FS8_drivers.{ext}"
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"Figure saved → {out_path}")
    plt.close(fig)

if __name__ == "__main__":
    main()
