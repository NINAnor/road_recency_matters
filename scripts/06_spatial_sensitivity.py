"""Script 06: Spatial autocorrelation diagnostics and sensitivity analyses.

Two active sections, addressing whether residual spatial autocorrelation on
the primary model's network-level residuals invalidates the road-category
odds ratios from script 05. Moran's I is computed at runtime (see
spatial_diagnostics.csv / console output for the current value).

Section 1 — Spatial diagnostics (diagnostic figure, not in the paper)
  Aggregate pixel residuals to network centroids. Build k-NN spatial weights
  (k=8). Run Moran's I test (999-permutation p-value). Compute empirical
  variogram (5,000-point subsample, up to 500 km). Produce Moran scatter plot.

Section 2 — Spatial smooth sensitivity (diagnostic figure, not in the paper)
  Adds a tensor-product cubic regression spline cr(lon, df=SPLINE_DF):
  cr(lat, df=SPLINE_DF) (SPLINE_DF=3, patsy's minimum supported value → 9
  basis functions) to the model, refit as a cluster-robust logit
  (network_id), to absorb large-scale geographic gradients. Equivalent to a
  low-rank thin-plate spline over the 2-D spatial domain.

Inputs
------
  data/processed/pixel_model_residuals.parquet   (Section 1)
  data/processed/pixel_sample.parquet            (Section 2)
  data/processed/pixel_model_coefs.csv
  data/processed/pixel_model_diagnostics.csv

Outputs
-------
  data/processed/spatial_diagnostics.csv
  data/processed/pixel_model_coefs_spline.csv
  data/processed/pixel_model_diagnostics_spline.csv
  data/processed/pixel_model_residuals_spline.parquet
  figures/diagnostics/spatial_diagnostics.png
  figures/diagnostics/spatial_smooth.png
"""

import faulthandler
import logging
import sys
import warnings
from pathlib import Path

import libpysal
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from patsy import dmatrices, dmatrix
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from utils import (
    MODEL_FORMULA,
    coef_table,
    model_population,
    network_residuals,
    run_morans_i,
)

faulthandler.enable()
warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
PIXEL_SAMPLE = Path("data/processed/pixel_sample.parquet")
RESIDUALS    = Path("data/processed/pixel_model_residuals.parquet")
BASE_COEFS   = Path("data/processed/pixel_model_coefs.csv")
BASE_DIAG    = Path("data/processed/pixel_model_diagnostics.csv")

DIAG_CSV         = Path("data/processed/spatial_diagnostics.csv")
OUT_COEFS_SPLINE = Path("data/processed/pixel_model_coefs_spline.csv")
OUT_DIAG_SPLINE  = Path("data/processed/pixel_model_diagnostics_spline.csv")
OUT_RESID_SPLINE = Path("data/processed/pixel_model_residuals_spline.parquet")

# Diagnostic figures (not part of the paper; numbers are reported in the text)
FIG_DIR = Path("figures/diagnostics")

# ── Style ─────────────────────────────────────────────────────────────────────
FIG_W   = 7.09
FIG_DPI = 300
plt.rcParams.update({
    "font.family":       "sans-serif",
    "font.size":         8,
    "axes.labelsize":    8.5,
    "axes.titlesize":    9,
    "axes.titleweight":  "bold",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.linewidth":    0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.labelsize":   7.5,
    "ytick.labelsize":   7.5,
    "legend.fontsize":   7,
    "legend.frameon":    False,
    "figure.dpi":        FIG_DPI,
})

# ── Shared parameters ─────────────────────────────────────────────────────────
KNN_K          = 8
N_PERMUTATIONS = 999
VARIOGRAM_N    = 5_000
VARIOGRAM_BINS = 25
VARIOGRAM_MAX_KM = 500

FOCUS_PATTERNS = [
    "new_pioneer]",
    "new_proximate]",
    "new_reopening]",
    "road_age",
]

# ── Model formulas ─────────────────────────────────────────────────────────────
_BASE = MODEL_FORMULA

# Spline parameters
SPLINE_DF = 3  # df per spatial dimension → 3×3 = 9 basis functions
# Note: patsy's cr() (natural cubic spline) requires df >= 3 internally
# (its penalty-matrix construction fails for df=2); df=3 is the minimum
# supported value.


# ═════════════════════════════════════════════════════════════════════════════
# Shared helpers
# ═════════════════════════════════════════════════════════════════════════════

def _extract_effects(coefs: pd.DataFrame, model_label: str,
                     patterns: list[str] = FOCUS_PATTERNS) -> pd.DataFrame:
    """Pull terms matching any pattern, main effects only (no interactions)."""
    tbl = coefs[coefs["model"] == model_label]
    rows = []
    for pat in patterns:
        match = tbl[
            tbl["term"].str.contains(pat, regex=False)
            & ~tbl["term"].str.contains(":", regex=False)
        ]
        if not match.empty:
            rows.append(match.iloc[0])
    return pd.DataFrame(rows).reset_index(drop=True)


def _short(t: str) -> str:
    if "road_age" in t:
        return "log(road_age)"
    if "hansen" in t:
        return "hansen_landscape"
    return t.split("[T.")[-1].rstrip("]") if "[T." in t else t


# ═════════════════════════════════════════════════════════════════════════════
# Section 1: Spatial diagnostics
# ═════════════════════════════════════════════════════════════════════════════

def _haversine_km(lon1, lat1, lon2, lat2):
    """Vectorised haversine distance in km."""
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def empirical_variogram(net: pd.DataFrame,
                        n_sample: int = VARIOGRAM_N,
                        max_km: float = VARIOGRAM_MAX_KM,
                        n_bins: int = VARIOGRAM_BINS,
                        seed: int = 42) -> pd.DataFrame:
    """Compute empirical semivariance in distance bins."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(net), size=min(n_sample, len(net)), replace=False)
    sub = net.iloc[idx].reset_index(drop=True)
    logger.info("Computing variogram on %d-point subsample …", len(sub))

    n    = len(sub)
    lons = sub["lon"].values
    lats = sub["lat"].values
    z    = sub["resid"].values

    i_idx, j_idx = np.triu_indices(n, k=1)
    dist     = _haversine_km(lons[i_idx], lats[i_idx], lons[j_idx], lats[j_idx])
    sq_diff  = 0.5 * (z[i_idx] - z[j_idx]) ** 2

    bins    = np.linspace(0, max_km, n_bins + 1)
    bin_mid = (bins[:-1] + bins[1:]) / 2
    gamma   = np.zeros(n_bins)
    n_pairs = np.zeros(n_bins, dtype=int)

    for b in range(n_bins):
        mask      = (dist >= bins[b]) & (dist < bins[b + 1])
        n_pairs[b] = mask.sum()
        gamma[b]  = sq_diff[mask].mean() if n_pairs[b] > 0 else np.nan

    return pd.DataFrame({"lag_km": bin_mid, "gamma": gamma, "n_pairs": n_pairs})


def _fig_diagnostics(net: pd.DataFrame, mi, w, vario: pd.DataFrame) -> None:
    fig = plt.figure(figsize=(FIG_W, FIG_W * 0.85))
    gs  = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.35)
    ax_map   = fig.add_subplot(gs[0, :])
    ax_moran = fig.add_subplot(gs[1, 0])
    ax_vario = fig.add_subplot(gs[1, 1])

    # A: spatial map of residuals
    vmax = np.percentile(np.abs(net["resid"]), 95)
    sc = ax_map.scatter(
        net["lon"], net["lat"], c=net["resid"],
        cmap="RdBu_r", vmin=-vmax, vmax=vmax,
        s=1.5, linewidths=0, alpha=0.6, rasterized=True,
    )
    cb = fig.colorbar(sc, ax=ax_map, fraction=0.025, pad=0.01)
    cb.set_label("Mean Pearson residual", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    ax_map.set_xlabel("Longitude")
    ax_map.set_ylabel("Latitude")
    ax_map.set_title("A  Network-level mean residuals (Logit Pearson)")

    # B: Moran scatter
    z     = net["resid"].values
    z_std = (z - z.mean()) / z.std()
    wz    = libpysal.weights.lag_spatial(w, z_std)

    hl       = z_std > 0
    quadrant = np.where(hl & (wz > 0), "HH",
               np.where(~hl & (wz <= 0), "LL",
               np.where(hl & (wz <= 0), "HL", "LH")))
    q_color  = {"HH": "#d73027", "LL": "#4575b4", "HL": "#fc8d59", "LH": "#91bfdb"}

    for q, col in q_color.items():
        mask = quadrant == q
        ax_moran.scatter(z_std[mask], wz[mask], c=col, s=1.5,
                         alpha=0.4, linewidths=0, label=q, rasterized=True)
    m  = np.polyfit(z_std, wz, 1)
    xr = np.linspace(z_std.min(), z_std.max(), 100)
    ax_moran.plot(xr, np.polyval(m, xr), color="black", linewidth=1.2)
    ax_moran.axhline(0, color="grey", linewidth=0.5, linestyle=":")
    ax_moran.axvline(0, color="grey", linewidth=0.5, linestyle=":")
    ax_moran.set_xlabel("Standardised residual")
    ax_moran.set_ylabel("Spatial lag")
    ax_moran.set_title(f"B  Moran scatter  (I = {mi.I:.3f}, p = {mi.p_sim:.3f})")
    ax_moran.legend(markerscale=4, ncol=2, fontsize=6.5)

    # C: empirical variogram
    vario_valid = vario.dropna(subset=["gamma"])
    ax_vario.plot(vario_valid["lag_km"], vario_valid["gamma"],
                  color="#d94801", linewidth=1.6, marker="o", markersize=3.5)
    sill = net["resid"].var()
    ax_vario.axhline(sill, color="grey", linewidth=0.8, linestyle="--",
                     label=f"Variance = {sill:.3f}")
    ax_vario.set_xlabel("Lag distance (km)")
    ax_vario.set_ylabel("Semivariance γ(h)")
    ax_vario.set_title("C  Empirical variogram")
    ax_vario.legend(fontsize=6.5)

    fig.suptitle("Residual spatial autocorrelation diagnostics",
                 fontsize=10, fontweight="bold")
    out = FIG_DIR / "spatial_diagnostics.png"
    fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out)


def run_diagnostics() -> float:
    """Section 1: Moran's I + variogram + scatter. Returns Moran's I value."""
    logger.info("Loading residuals …")
    df  = pd.read_parquet(RESIDUALS)
    logger.info("  %d pixels, %d networks", len(df), df["network_id"].nunique())
    net = network_residuals(df)
    net["n_pixels"] = df.groupby("network_id").size().reindex(net["network_id"]).values
    logger.info("  Network residuals: n=%d, mean=%.4f, std=%.4f",
                len(net), net["resid"].mean(), net["resid"].std())

    mi, w = run_morans_i(net, knn_k=KNN_K, n_permutations=N_PERMUTATIONS)

    logger.info("Computing empirical variogram …")
    vario = empirical_variogram(net)

    logger.info("Generating spatial diagnostics figure …")
    _fig_diagnostics(net, mi, w, vario)

    summary = pd.DataFrame([{
        "morans_I":       mi.I,
        "expected_I":     mi.EI,
        "z_score":        mi.z_norm,
        "p_sim":          mi.p_sim,
        "p_norm":         mi.p_norm,
        "n_networks":     len(net),
        "knn_k":          KNN_K,
        "n_permutations": N_PERMUTATIONS,
    }])
    summary.to_csv(DIAG_CSV, index=False)
    logger.info("Saved diagnostics → %s", DIAG_CSV)
    logger.info("RESULT: Moran's I = %.4f (expected %.4f), z = %.2f, p_sim = %.4f",
                mi.I, mi.EI, mi.z_norm, mi.p_sim)
    return mi.I


# ═════════════════════════════════════════════════════════════════════════════
# Section 2: Spatial smooth sensitivity
# ═════════════════════════════════════════════════════════════════════════════

def add_spline_columns(
    df: pd.DataFrame, df_per_dim: int = SPLINE_DF
) -> tuple[pd.DataFrame, list[str]]:
    """Append scaled tensor-product cr(lon) x cr(lat) columns to df."""
    logger.info(
        "Building cr(lon, df=%d):cr(lat, df=%d) basis (%d terms) …",
        df_per_dim, df_per_dim, df_per_dim ** 2,
    )
    sys.stdout.flush()
    basis = dmatrix(
        f"cr(lon, df={df_per_dim}):cr(lat, df={df_per_dim}) - 1",
        {"lon": df["lon"].values, "lat": df["lat"].values},
        return_type="dataframe",
    )
    basis.columns = [f"sp_{i:03d}" for i in range(basis.shape[1])]
    basis.index   = df.index

    scaler       = StandardScaler()
    basis_scaled = pd.DataFrame(
        scaler.fit_transform(basis), columns=basis.columns, index=basis.index,
    )

    low_var = basis_scaled.columns[basis_scaled.std() < 1e-6].tolist()
    if low_var:
        logger.info("  Dropping %d near-constant spline columns: %s", len(low_var), low_var)
        basis_scaled = basis_scaled.drop(columns=low_var)

    u, s, _ = np.linalg.svd(basis_scaled.values, full_matrices=False)
    rank = int(np.sum(s > 1e-10 * s[0]))
    if rank < basis_scaled.shape[1]:
        dropped = basis_scaled.shape[1] - rank
        logger.info(
            "  Spline basis rank-deficient (rank=%d < %d cols) — "
            "projecting onto %d orthogonal components (dropping %d "
            "near-zero singular values: %s)",
            rank, basis_scaled.shape[1], rank, dropped, s[rank:],
        )
        # Truncating raw columns would not remove the collinearity (the
        # null-space direction is spread across all spline columns); project
        # onto the leading left-singular-vector basis instead, which spans
        # the same function space but is guaranteed full column rank.
        basis_scaled = pd.DataFrame(
            u[:, :rank] * s[:rank],
            columns=[f"sp_{i:03d}" for i in range(rank)],
            index=basis_scaled.index,
        )

    new_cols = basis_scaled.columns.tolist()
    df       = pd.concat([df, basis_scaled], axis=1)
    logger.info("  Added %d scaled spline columns", len(new_cols))
    sys.stdout.flush()
    return df, new_cols


def build_spline_formula(spline_cols: list[str]) -> str:
    base = MODEL_FORMULA
    if not spline_cols:
        return base
    return base + " + " + " + ".join(spline_cols)


def fit_logit_spline(df: pd.DataFrame, formula: str):
    """Fit cluster-robust logit (sandwich SEs clustered on network_id) with
    spline terms — includes a design-matrix rank check.

    Cluster-robust logit on network_id gives point estimates equal to the
    primary model's fit (see utils.fit_cluster_logit); this keeps inference
    directly comparable to the base model.
    """
    logger.info("Fitting cluster-robust logit spline (n_rows=%d) …", len(df))
    sys.stdout.flush()

    try:
        _, X = dmatrices(formula, df, return_type="matrix")
        rank  = np.linalg.matrix_rank(np.asarray(X))
        ncols = np.asarray(X).shape[1]
        logger.info("  Design matrix: %d cols, rank %d", ncols, rank)
        if rank < ncols:
            logger.warning("  Rank-deficient (%d < %d) — may cause issues", rank, ncols)
    except Exception as e:
        logger.warning("  Could not check rank: %s", e)

    model  = smf.logit(formula, data=df)
    result = model.fit(
        cov_type="cluster",
        cov_kwds={"groups": df["network_id"]},
        disp=False,
        maxiter=200,
    )
    logger.info("Logit (cluster-robust on network_id) converged: %s", result.converged)
    return result


def _fig_smooth(base_coefs: pd.DataFrame, spline_coefs: pd.DataFrame,
                mi_base: float, mi_spline: float) -> None:
    road_patterns = ["new_pioneer]", "new_proximate]", "new_reopening]"]
    base_main   = _extract_effects(base_coefs,   "Logit",        road_patterns)
    spline_main = _extract_effects(spline_coefs, "Logit_spline", road_patterns)
    labels = [_short(t) for t in base_main["term"]]
    n, off = len(labels), 0.18

    fig, axes = plt.subplots(1, 2, figsize=(9, max(3, n * 0.7 + 1.5)))

    # A: OR comparison
    ax = axes[0]
    for df_m, color, yo, lbl in [
        (base_main,   "#5B7C99", off,  "Base logit"),
        (spline_main, "#C45B28", -off, "Spatial smooth logit"),
    ]:
        for i, row in enumerate(df_m.itertuples()):
            ax.plot([row.CI_lo, row.CI_hi], [i + yo, i + yo], color=color, linewidth=1.4)
            ax.scatter(row.OR, i + yo, color=color, s=22, zorder=3,
                       label=lbl if i == 0 else "")
            ax.text(row.CI_hi * 1.04, i + yo, f"{row.OR:.2f}",
                    va="center", ha="left", fontsize=7, color=color)
    ax.axvline(1, color="black", linewidth=0.7, linestyle=":")
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels)
    ax.set_xlabel("Odds ratio (ref = pre-2019, 30-100 m, undesignated)")
    ax.set_title("A  Road-category ORs: base vs spatial smooth")
    ax.legend()

    # B: Moran's I bar chart
    ax = axes[1]
    models = ["Base logit", "Spatial smooth logit"]
    values = [mi_base, mi_spline]
    colors = ["#5B7C99", "#C45B28"]
    ax.barh(models, values, color=colors, alpha=0.8)
    ax.axvline(0, color="black", linewidth=0.7)
    for i, v in enumerate(values):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8)
    ax.set_xlabel("Moran's I (network-level Pearson residuals)")
    ax.set_title("B  Residual spatial autocorrelation")
    ax.set_xlim(0, max(values) * 1.25)

    fig.suptitle("Spatial smooth sensitivity check", fontsize=10, fontweight="bold")
    fig.tight_layout()
    out = FIG_DIR / "spatial_smooth.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved %s", out)


def run_spatial_smooth(df: pd.DataFrame, mi_base: float) -> None:
    """Section 2: tensor-product spline logit."""
    df, spline_cols = add_spline_columns(df)
    formula = build_spline_formula(spline_cols)
    result  = fit_logit_spline(df, formula)

    y_true = df["alert_post"].values
    mu = np.clip(result.predict(), 1e-10, 1 - 1e-10)
    auc = roc_auc_score(y_true, mu)
    tjur_r2 = mu[y_true == 1].mean() - mu[y_true == 0].mean()
    efron_denominator = np.sum((y_true - y_true.mean()) ** 2)
    efron_r2 = 1.0 - np.sum((y_true - mu) ** 2) / efron_denominator
    pearson_resid = (y_true - mu) / np.sqrt(mu * (1 - mu))

    try:
        pseudo_r2 = float(result.prsquared)
    except Exception:
        pseudo_r2 = float("nan")

    diag = {
        "auc": auc,
        "tjur_r2": tjur_r2,
        "efron_r2": efron_r2,
        "pseudo_r2": pseudo_r2,
        "icc": float("nan"),
    }
    resid_df = pd.DataFrame({
        "network_id": df["network_id"].values,
        "lon": df["lon"].values,
        "lat": df["lat"].values,
        "y_true": y_true,
        "y_pred": mu,
        "pearson_resid": pearson_resid,
    })
    resid_df.to_parquet(OUT_RESID_SPLINE, index=False)
    pd.DataFrame([diag]).to_csv(OUT_DIAG_SPLINE, index=False)
    logger.info("Saved diagnostics → %s", OUT_DIAG_SPLINE)

    coefs       = coef_table(result, "Logit_spline")
    coefs_clean = coefs[~coefs["term"].str.startswith("sp_")]
    coefs_clean.to_csv(OUT_COEFS_SPLINE, index=False)
    logger.info("Saved %d coefficient rows → %s", len(coefs_clean), OUT_COEFS_SPLINE)

    net    = network_residuals(resid_df)
    mi_obj, _ = run_morans_i(net, knn_k=KNN_K, n_permutations=N_PERMUTATIONS)
    mi_spline = mi_obj.I

    base_coefs = pd.read_csv(BASE_COEFS)
    base_diag  = pd.read_csv(BASE_DIAG).iloc[0].to_dict()

    road_patterns = ["new_pioneer]", "new_proximate]", "new_reopening]"]
    base_main   = _extract_effects(base_coefs,   "Logit",        road_patterns)
    spline_main = _extract_effects(coefs_clean,  "Logit_spline", road_patterns)

    print("\n" + "=" * 75)
    print("OR COMPARISON — base logit vs spatial smooth logit")
    print("=" * 75)
    merged = base_main.merge(spline_main, on="term", suffixes=("_base", "_spline"))
    merged["pct_chg"] = (merged["OR_spline"] - merged["OR_base"]) / merged["OR_base"] * 100
    for _, r in merged.iterrows():
        print(f"  {_short(r['term']):<25s}"
              f"  base={r['OR_base']:.3f}"
              f"  spline={r['OR_spline']:.3f}"
              f"  ({r['pct_chg']:+.1f}%)")

    print("\n" + "=" * 75)
    print("DIAGNOSTICS COMPARISON")
    print("=" * 75)
    for key in ["auc", "pseudo_r2", "icc"]:
        print(f"  {key:<8s}  base={base_diag.get(key, float('nan')):.4f}"
              f"  spline={diag.get(key, float('nan')):.4f}")
    print(f"  {'Moran_I':<8s}  base={mi_base:.4f}  spline={mi_spline:.4f}")

    _fig_smooth(base_coefs, coefs_clean, mi_base, mi_spline)


BLOCK_DEG = 0.5
OUT_COEFS_BLOCK = Path("data/processed/pixel_model_coefs_blockcluster.csv")


def run_block_cluster(df: pd.DataFrame) -> None:
    """Section 3: refit the primary model with SEs clustered on 0.5° spatial
    blocks instead of road networks / pre-2019 segments.

    Pre-2019 road segments are separate clusters in the primary model even
    when they touch, so between-cluster independence may be optimistic.
    Spatial blocks group neighbouring roads of every source; point estimates
    are unchanged, only the standard errors differ.
    """
    block = (
        np.floor(df["lon"].values / BLOCK_DEG).astype(int) * 10_000
        + np.floor(df["lat"].values / BLOCK_DEG).astype(int)
    )
    logger.info("  %d spatial blocks of %.1f°", len(np.unique(block)), BLOCK_DEG)
    result = smf.logit(build_spline_formula([]), data=df).fit(
        cov_type="cluster", cov_kwds={"groups": block}, disp=False, maxiter=200,
    )
    coefs = coef_table(result, "Logit_blockcluster")
    coefs.to_csv(OUT_COEFS_BLOCK, index=False)
    logger.info("Saved %d coefficient rows → %s", len(coefs), OUT_COEFS_BLOCK)

    base = pd.read_csv(BASE_COEFS)
    merged = base.merge(coefs, on="term", suffixes=("_net", "_block"))
    merged["se_ratio"] = merged["log_SE_block"] / merged["log_SE_net"]
    logger.info(
        "  SE ratio block/network: median %.2f, max %.2f",
        merged.se_ratio.median(), merged.se_ratio.max(),
    )
    main = merged[merged.term.str.contains("road_category") & ~merged.term.str.contains(":")]
    print(main[["term", "OR_net", "CI_lo_net", "CI_hi_net", "CI_lo_block", "CI_hi_block"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("=== Section 1: Spatial diagnostics ===")
    mi_base = run_diagnostics()

    logger.info("=== Loading pixel sample for Section 2 ===")
    df = pd.read_parquet(PIXEL_SAMPLE)
    df = model_population(df)
    logger.info("  %d rows, %d networks", len(df), df["network_id"].nunique())

    logger.info("=== Section 3: Spatial-block clustering ===")
    run_block_cluster(df)

    logger.info("=== Section 2: Spatial smooth ===")
    run_spatial_smooth(df, mi_base)

    logger.info("Done.")


if __name__ == "__main__":
    main()
