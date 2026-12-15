"""Script 08: Reverse-causality (placebo) sensitivity analysis.

Tests whether new roads are placed where deforestation was *already*
happening (reverse causality) rather than causing it. For every new road,
we compare the RADD alert rate in a symmetric window BEFORE road detection
(fdd) to the rate in an equal-length window AFTER, using the per-pixel
alert timing (`alert_days`, `fdd_days`) added to pixel_presample.parquet by
03_pixel_sample.py.

If roads cause clearing rather than follow it, the pre-road rate should be
flat/low (background level) while the post-road rate is elevated.

Design
------
Symmetric window, W = 2 years (WINDOW_YEARS). A raw pre-vs-post comparison
over each road's full available history would be confounded by window
length (roads detected in 2019 have almost no pre-window because the
Jan-2019 forest mask strips pre-2019 loss; roads detected in 2023 have a
long pre-window but a short post-window). Using an equal-length window on
both sides of `fdd` removes this confound. New roads are kept only if a
full W-year window fits on both sides within the RADD-valid period
(forest-mask start 2019-01-01 -> OBS_END 2025-01-01), i.e.
fdd in [2019-01-01 + W, 2025-01-01 - W] (~2021-2023 for W=2).

Sample
------
Built from the *unconditioned* pre-sample (not the alert-conditioned
case-control pixel_sample.parquet used for the main model), filtered to
road_source == "new", road_type != "connector". land_status, slope, and
dist_to_settlement are attached fresh to this subset only.
pixel_sample.parquet (the frozen main-model input) is never touched.

Risk sets and calendar control
------------------------------
RADD stores one (first) alert per pixel, so a pixel alerted in the pre window
cannot be alerted in the post window. Each period therefore only includes
pixels still undisturbed at its start (discrete-time hazard comparison):
pre = (fdd - W, fdd], post = (fdd, fdd + W], both W days long.

Alert frequency also changes with calendar time. Pixels near pre-2019 roads
are used as a contemporaneous control: each gets a pseudo-opening date drawn
from the new-road opening dates, and the same windows are applied. The
period x road_category interaction (reference = pre-2019 roads) is then a
difference-in-differences contrast: the post/pre change near new roads beyond
the calendar change near pre-2019 roads. Because road categories differ in
their opening-date distributions, opening-quarter cohort and cohort x period
effects are included, so every contrast is made within the same calendar
windows.

Model
-----
Long-format pixel x period (period in {pre, post}); cluster-robust logit
(sandwich SEs clustered on network_id):

  alert ~ C(period, Treatment('pre')) * C(road_category, Treatment('static'))
        + C(cohort) * C(period)
        + slope + np.log1p(dist_to_settlement) + C(tmf_class_3) + C(land_status)

road_age is dropped: within the narrow retained fdd band its range is
small and it is partially collinear with the window-eligibility filter.

Outputs
-------
  data/processed/reverse_causality_sample.parquet
  data/processed/reverse_causality_coefs.csv
  data/processed/reverse_causality_counts.csv
  data/processed/reverse_causality_diagnostics.csv
  data/processed/reverse_causality_adjusted_probabilities.csv
  figures/analysis/FS6_reverse_causality.{png,pdf}
"""

import importlib
import logging
import sys
import warnings
from datetime import datetime
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import statsmodels.formula.api as smf
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from utils import build_features, coef_table

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).resolve().parent))
_s03 = importlib.import_module("03_pixel_sample")
_s04 = importlib.import_module("04_enrich_covariates")

# ── Paths ─────────────────────────────────────────────────────────────────────
PRESAMPLE = Path("data/processed/pixel_presample.parquet")
BOUNDARIES_PROTECTED = Path("data/processed/boundaries_protected.parquet")
BOUNDARIES_CONCESSIONS = Path("data/processed/boundaries_concessions.parquet")
EDT_TIF = _s04.EDT_OUT

OUT_SAMPLE = Path("data/processed/reverse_causality_sample.parquet")
OUT_COEFS = Path("data/processed/reverse_causality_coefs.csv")
OUT_COUNTS = Path("data/processed/reverse_causality_counts.csv")
OUT_DIAG = Path("data/processed/reverse_causality_diagnostics.csv")
OUT_ADJ = Path("data/processed/reverse_causality_adjusted_probabilities.csv")
FIG_DIR = Path("figures/analysis")

# ── Constants (mirrors 03_pixel_sample.py) ────────────────────────────────────
RADD_EPOCH = datetime(2014, 12, 31)
FOREST_MASK_START = datetime(2019, 1, 1)
OBS_END = datetime(2025, 1, 1)
MASK_START_DAYS = (FOREST_MASK_START - RADD_EPOCH).days   # 1462 = 1 Jan 2019
OBS_DAYS = (OBS_END - RADD_EPOCH).days                    # 3654 = 1 Jan 2025 (exclusive)

WINDOW_YEARS = 2.0
WINDOW_DAYS = round(WINDOW_YEARS * 365.25)

RNG_SEED = 42

FIG_W = 7.09
FIG_DPI = 300
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 8,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "figure.dpi": FIG_DPI,
})

ROAD_CAT_ORDER = ["static", "new_pioneer", "new_proximate", "new_reopening"]
ROAD_CAT_LABELS = {
    "static": "Pre-2019\n(calendar control)",
    "new_pioneer": "Pioneer",
    "new_proximate": "Proximate",
    "new_reopening": "Reopening",
}


# ═════════════════════════════════════════════════════════════════════════════
# Step 1: build windowed, unconditioned new-road sample
# ═════════════════════════════════════════════════════════════════════════════

def load_windowed_presample() -> pd.DataFrame:
    """Load the pre-sample, keep new roads with a full W-year window on both
    sides of fdd plus a calendar-control sample of pre-2019-road pixels, and
    derive at-risk indicators and alert_pre / alert_post_win outcomes."""
    logger.info("Loading pixel pre-sample …")
    pre = pd.read_parquet(PRESAMPLE)
    logger.info("  %d rows", len(pre))

    new = pre[(pre.road_source == "new") & (pre.road_type != "connector")].copy()
    logger.info("  %d new-road (non-connector) rows", len(new))
    # pre window (fdd - W, fdd] starts on/after 1 Jan 2019; post window
    # (fdd, fdd + W] ends before 1 Jan 2025.
    eligible = (
        (new.fdd_days - WINDOW_DAYS + 1 >= MASK_START_DAYS)
        & (new.fdd_days + WINDOW_DAYS < OBS_DAYS)
    )
    new = new[eligible]
    logger.info("  %d new-road rows after W=%.1f yr window-eligibility filter", len(new), WINDOW_YEARS)

    rng = np.random.default_rng(RNG_SEED)
    static = pre[pre.road_source == "static"]
    static = static.iloc[rng.choice(len(static), size=min(len(new), len(static)), replace=False)].copy()
    static["fdd_days"] = rng.choice(new.fdd_days.values, size=len(static), replace=True)
    logger.info("  %d pre-2019-road calendar-control rows (pseudo opening dates)", len(static))

    df = pd.concat([new, static], ignore_index=True)
    has_alert = df.alert_days > 0
    start_pre = df.fdd_days - WINDOW_DAYS
    df["at_risk_pre"] = ~(has_alert & (df.alert_days <= start_pre))
    df["at_risk_post"] = ~(has_alert & (df.alert_days <= df.fdd_days))
    df["alert_pre"] = (
        has_alert & (df.alert_days > start_pre) & (df.alert_days <= df.fdd_days)
    ).astype(np.int8)
    df["alert_post_win"] = (
        has_alert
        & (df.alert_days > df.fdd_days)
        & (df.alert_days <= df.fdd_days + WINDOW_DAYS)
    ).astype(np.int8)
    opening = pd.Timestamp(RADD_EPOCH) + pd.to_timedelta(df.fdd_days, unit="D")
    df["cohort"] = opening.dt.year.astype(str) + "Q" + opening.dt.quarter.astype(str)
    return df


def report_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Retained pixel/network counts and raw alert rates by road_type."""
    rows = []
    for rt, g in df.groupby("road_type"):
        rows.append({
            "road_type": rt,
            "n_pixels": len(g),
            "n_networks": g.network_id.nunique(),
            "pre_rate_pct": 100 * g.loc[g.at_risk_pre, "alert_pre"].mean(),
            "post_rate_pct": 100 * g.loc[g.at_risk_post, "alert_post_win"].mean(),
        })
        rows[-1]["rate_ratio"] = (
            rows[-1]["post_rate_pct"] / rows[-1]["pre_rate_pct"]
            if rows[-1]["pre_rate_pct"] > 0 else np.nan
        )
    counts = pd.DataFrame(rows)
    logger.info("Retained counts by road_type:\n%s", counts.to_string(index=False))
    return counts


# ═════════════════════════════════════════════════════════════════════════════
# Step 2: attach covariates (land_status, slope, dist_to_settlement)
# ═════════════════════════════════════════════════════════════════════════════

def attach_covariates(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Attaching land_status …")
    prot = gpd.read_parquet(BOUNDARIES_PROTECTED)
    conc = gpd.read_parquet(BOUNDARIES_CONCESSIONS)
    df = _s04.assign_land_status(df, prot, conc)

    logger.info("Attaching slope (Copernicus GLO-30) …")
    df = _s03.add_slope(df)

    logger.info("Attaching dist_to_settlement (existing EDT raster) …")
    with rasterio.open(EDT_TIF) as src:
        edt = src.read(1)
        transform = src.transform
        crs = src.crs
    dist = _s04.sample_edt(edt, transform, crs, df["lon"].values, df["lat"].values)
    df["dist_to_settlement"] = dist
    del edt
    logger.info(
        "  dist_to_settlement: mean=%.0f m, NaN=%d", np.nanmean(dist), int(np.isnan(dist).sum())
    )

    df = build_features(df)
    df = df[df.road_category != "new_other"]
    n0 = len(df)
    df = df.dropna(subset=["slope", "dist_to_settlement", "tmf_class_3"]).reset_index(drop=True)
    logger.info("  dropped %d rows with missing covariates", n0 - len(df))
    return df


# ═════════════════════════════════════════════════════════════════════════════
# Step 3: reshape to long format, fit cluster-robust logit
# ═════════════════════════════════════════════════════════════════════════════

FORMULA = (
    "alert ~ C(period, Treatment('pre')) * C(road_category, Treatment('static'))"
    " + C(cohort) * C(period, Treatment('pre'))"
    " + slope"
    " + np.log1p(dist_to_settlement)"
    " + C(tmf_class_3, Treatment('intact'))"
    " + C(land_status, Treatment('undesignated'))"
)


def to_long(df: pd.DataFrame) -> pd.DataFrame:
    keep = [
        "network_id", "road_category", "cohort", "slope", "dist_to_settlement",
        "tmf_class_3", "land_status",
    ]
    pre = df.loc[df.at_risk_pre, keep].copy()
    pre["period"] = "pre"
    pre["alert"] = df.loc[df.at_risk_pre, "alert_pre"].values

    post = df.loc[df.at_risk_post, keep].copy()
    post["period"] = "post"
    post["alert"] = df.loc[df.at_risk_post, "alert_post_win"].values

    long = pd.concat([pre, post], ignore_index=True)
    logger.info("Long-format sample: %d rows (%d pixels; at-risk rows only)", len(long), len(df))
    return long


def fit_placebo_logit(long_df: pd.DataFrame):
    logger.info("Fitting cluster-robust logit (network_id), n=%d …", len(long_df))
    model = smf.logit(FORMULA, data=long_df)
    result = model.fit(
        cov_type="cluster",
        cov_kwds={"groups": long_df["network_id"]},
        disp=False,
        maxiter=200,
    )
    logger.info("Converged: %s", result.converged)
    return result


def compute_diag(result, long_df: pd.DataFrame) -> dict:
    y_true = long_df["alert"].values
    mu = np.clip(result.predict(), 1e-10, 1 - 1e-10)
    auc = roc_auc_score(y_true, mu)
    tjur_r2 = mu[y_true == 1].mean() - mu[y_true == 0].mean()
    efron_denominator = np.sum((y_true - y_true.mean()) ** 2)
    efron_r2 = 1.0 - np.sum((y_true - mu) ** 2) / efron_denominator
    diag = {"auc": auc, "tjur_r2": tjur_r2, "efron_r2": efron_r2, "n": len(long_df)}
    logger.info("AUC=%.4f  Tjur R2=%.4f  Efron R2=%.4f", auc, tjur_r2, efron_r2)
    return diag


# ═════════════════════════════════════════════════════════════════════════════
# Step 4: adjusted pre/post probabilities per road_category + figure
# ═════════════════════════════════════════════════════════════════════════════

def adjusted_probabilities(result, df: pd.DataFrame) -> pd.DataFrame:
    """Average adjusted predictions of alert probability for each
    (road_category, period) cell, marginalising over the observed
    distribution of slope / dist_to_settlement / tmf_class_3 / land_status
    within each road_category (covariates held at each pixel's own value;
    only period and road_category are swept)."""
    import patsy

    design_info = result.model.data.design_info
    beta = result.params.values
    cov = result.cov_params().values

    rows = []
    for cat in ROAD_CAT_ORDER:
        sub = df[df.road_category == cat]
        if sub.empty:
            continue
        for period in ("pre", "post"):
            at_risk = sub.at_risk_pre if period == "pre" else sub.at_risk_post
            mod = sub.loc[
                at_risk, ["cohort", "slope", "dist_to_settlement", "tmf_class_3", "land_status"]
            ].copy()
            if mod.empty:
                continue
            mod["road_category"] = cat
            mod["period"] = period
            (X,) = patsy.build_design_matrices([design_info], mod, return_type="dataframe")
            Xv = X.values
            eta = Xv @ beta
            p = expit(eta)
            prob_avg = float(p.mean())
            g = (p * (1 - p))[:, None] * Xv / len(Xv)
            g = g.sum(axis=0)
            var = float(g @ cov @ g)
            se = np.sqrt(max(var, 0.0))
            rows.append({
                "road_category": cat,
                "period": period,
                "prob": prob_avg,
                "prob_lo": max(prob_avg - 1.96 * se, 0.0),
                "prob_hi": min(prob_avg + 1.96 * se, 1.0),
                "n_category": len(sub),
                "n_at_risk": len(mod),
            })
    return pd.DataFrame(rows)


def make_figure(adj: pd.DataFrame, counts: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(FIG_W * 0.6, FIG_W * 0.5))

    n = len(ROAD_CAT_ORDER)
    x = np.arange(n)
    width = 0.32
    colors = {"pre": "#4292c6", "post": "#d94801"}

    for i, period in enumerate(["pre", "post"]):
        sub = adj[adj.period == period].set_index("road_category").reindex(ROAD_CAT_ORDER)
        y = sub["prob"].values * 100
        lo = y - sub["prob_lo"].values * 100
        hi = sub["prob_hi"].values * 100 - y
        xo = x + (i - 0.5) * width
        ax.bar(xo, y, width=width, color=colors[period], alpha=0.85,
               label=f"{WINDOW_YEARS:.0f} years {'before' if period == 'pre' else 'after'} detection")
        ax.errorbar(xo, y, yerr=[lo, hi], fmt="none", ecolor="black",
                    elinewidth=1.0, capsize=3)

    ax.set_xticks(x)
    ax.set_xticklabels([ROAD_CAT_LABELS[c] for c in ROAD_CAT_ORDER])
    ax.set_ylabel("Adjusted predicted probability\nof RADD alert (%)")
    ax.set_xlabel("Road category")
    ax.legend(frameon=False)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        out = FIG_DIR / f"FS6_reverse_causality.{ext}"
        fig.savefig(out, dpi=FIG_DPI, bbox_inches="tight", facecolor="white")
        logger.info("Saved %s", out)
    plt.close(fig)


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    Path("data/processed").mkdir(parents=True, exist_ok=True)

    df = load_windowed_presample()
    df = attach_covariates(df)
    counts = report_counts(df)
    counts.to_csv(OUT_COUNTS, index=False)
    logger.info("Saved retained counts (after covariate filtering) → %s", OUT_COUNTS)
    logger.info(
        "Final sample: %d pixels, %d networks, road_category:\n%s",
        len(df), df.network_id.nunique(), df.road_category.value_counts().to_string(),
    )
    df.to_parquet(OUT_SAMPLE, index=False)
    logger.info("Saved sample → %s", OUT_SAMPLE)

    long_df = to_long(df)
    result = fit_placebo_logit(long_df)
    diag = compute_diag(result, long_df)
    pd.DataFrame([diag]).to_csv(OUT_DIAG, index=False)
    logger.info("Saved diagnostics → %s", OUT_DIAG)

    coefs = coef_table(result, "Placebo_logit")
    coefs.to_csv(OUT_COEFS, index=False)
    logger.info("Saved %d coefficient rows → %s", len(coefs), OUT_COEFS)

    print("\n=== Placebo model — period x road_category terms ===")
    focus = coefs[
        coefs.term.str.contains("period", regex=False)
    ]
    print(focus[["term", "OR", "CI_lo", "CI_hi", "pvalue"]]
          .to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    adj = adjusted_probabilities(result, df)
    adj.to_csv(OUT_ADJ, index=False)
    print("\n=== Adjusted pre/post alert probability by road_category ===")
    print(adj.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    make_figure(adj, counts)
    logger.info("Done.")


if __name__ == "__main__":
    main()
