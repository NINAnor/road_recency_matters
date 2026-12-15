"""Shared utilities for pixel modelling scripts (05, 06, 07).

Functions
---------
build_features               — derive road_category + tmf_class_3 columns
coef_table                   — extract OR / CI / p-value table from a fitted model
fit_cluster_logit             — fit a cluster-robust logit (Binomial/Logit link,
                                  sandwich SEs clustered on network_id)
compute_diagnostics           — AUC, pseudo-R2, ICC, Pearson residuals
network_residuals             — aggregate pixel residuals to network level
run_morans_i                  — Moran's I on network-level residuals
compute_predicted_probabilities — population-calibrated predicted probabilities
                                  (King & Zeng 2001 prior/intercept correction)
compute_marginal_effects      — average adjusted predictions (predictive margins)
                                  for individual covariates, marginalising over the
                                  observed distribution of all other covariates
compute_cell_margins          — average adjusted predictions (predictive margins)
                                  for the joint road_category x ring_label x
                                  land_status grid
"""

import logging
from itertools import product
from pathlib import Path

import esda
import libpysal
import numpy as np
import pandas as pd
import patsy
import statsmodels.formula.api as smf
from scipy.special import expit
from sklearn.metrics import roc_auc_score

logger = logging.getLogger(__name__)

# Moran's I defaults
KNN_K = 8
N_PERMUTATIONS = 999


# ── Feature engineering ───────────────────────────────────────────────────────

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive road_category and tmf_class_3 from raw road_source / road_type."""
    df = df.copy()
    df["road_category"] = "new_other"
    df.loc[df["road_source"] == "static", "road_category"] = "static"
    df.loc[
        (df["road_source"] == "new") & (df["road_type"] == "pioneer"),
        "road_category",
    ] = "new_pioneer"
    df.loc[
        (df["road_source"] == "new")
        & (df["road_type"].isin(["proximate", "junction", "extension"])),
        "road_category",
    ] = "new_proximate"
    df.loc[
        (df["road_source"] == "new") & (df["road_type"] == "reopening"),
        "road_category",
    ] = "new_reopening"
    # Forest condition at the end of 2018 (TMF; 1 = intact, 2 = degraded).
    df["tmf_class_3"] = df["tmf_2018"].map({1: "intact", 2: "degraded"})
    # Network-level settlement distance (median per network). Script 04 computes it
    # on the outcome-unconditioned pre-sample; only fall back to computing it here
    # when that column is absent.
    if "dist_to_settlement_net" not in df.columns and "dist_to_settlement" in df.columns:
        df["dist_to_settlement_net"] = (
            df.groupby("network_id")["dist_to_settlement"].transform("median")
        )
    return df


# Main model. Land designation enters through two-way interactions with road
# category and with distance band; a three-way term is not estimable because
# strict protected areas contain very few pixels near new roads (e.g. one
# reopening network within 100 m). Reference: pre-2019 road, 30-100 m,
# undesignated forest.
_RC = "C(road_category, Treatment('static'))"
_RL = "C(ring_label, Treatment('30-100m'))"
_LS = "C(land_status, Treatment('undesignated'))"
MODEL_FORMULA = (
    f"alert_post ~ {_RC} * {_RL} + {_RC} * {_LS} + {_RL} * {_LS}"
    " + C(tmf_class_3, Treatment('intact'))"
    " + slope"
    " + np.log(road_age)"
    " + np.log1p(dist_to_settlement_net)"
)


MODEL_COLUMNS = [
    "alert_post", "road_category", "ring_label", "land_status",
    "tmf_class_3", "slope", "road_age", "dist_to_settlement_net", "network_id",
]


def model_population(df: pd.DataFrame, require_covariates: bool = True) -> pd.DataFrame:
    """Apply the eligibility rules shared by the model, the prior correction
    (tau) and the descriptive figures.

    - derive road_category / tmf_class_3
    - drop connector roads (new_other)
    - drop pixels with a high-confidence alert on/before their road opened
      (already disturbed, so not at risk of a post-road alert)
    - optionally drop rows with missing model covariates (logged explicitly)
    """
    df = build_features(df)
    n0 = len(df)
    df = df[df.road_category != "new_other"]
    n1 = len(df)
    if "pre_road_alert" in df.columns:
        df = df[~df.pre_road_alert.astype(bool)]
    n2 = len(df)
    if require_covariates:
        cols = [c for c in MODEL_COLUMNS if c in df.columns]
        df = df.dropna(subset=cols)
    logger.info(
        "Model population: %d rows → %d (no connectors) → %d (no pre-road alert) → %d (complete)",
        n0, n1, n2, len(df),
    )
    return df.reset_index(drop=True)


# ── Model fitting ─────────────────────────────────────────────────────────────

def fit_cluster_logit(df: pd.DataFrame, formula: str, label: str = "Logit"):
    """Fit a cluster-robust logistic regression (sandwich SEs clustered on
    network_id).

    Point estimates are identical to an ordinary (unclustered) logit fit;
    only the reported standard errors differ, correctly accounting for the
    substantial within-network correlation (ICC ~0.22) via a cluster-robust
    "sandwich" covariance rather than any within-cluster reweighting during
    estimation. This keeps a marginal / population-averaged interpretation
    with honest, clustering-aware inference.
    """
    logger.info("Fitting cluster-robust logit [%s] (n=%d) …", label, len(df))
    model = smf.logit(formula, data=df)
    result = model.fit(
        cov_type="cluster",
        cov_kwds={"groups": df["network_id"]},
        maxiter=200,
        disp=False,
    )
    logger.info("Logit [%s] converged: %s", label, result.converged)
    return result


# ── Results formatting ────────────────────────────────────────────────────────

def coef_table(result, label: str) -> pd.DataFrame:
    """Extract OR, 95% CI, and p-value table from a fitted model result."""
    params = result.params
    ci = result.conf_int()
    pvals = result.pvalues
    rows = []
    for term in params.index:
        if term == "Intercept":
            continue
        b = params[term]
        lo, hi = ci.loc[term]
        rows.append({
            "model": label,
            "term": term,
            "OR": np.exp(b),
            "CI_lo": np.exp(lo),
            "CI_hi": np.exp(hi),
            "pvalue": pvals[term],
            "log_OR": b,
            "log_SE": (hi - lo) / (2 * 1.96),
        })
    return pd.DataFrame(rows)


# ── Joint significance (Wald tests) ──────────────────────────────────────────

def compute_joint_wald_tests(result) -> pd.DataFrame:
    """Joint (cluster-robust) Wald chi-squared tests for every formula term
    block (e.g. an entire interaction, across all its dummy columns), using
    `result.wald_test_terms()`.

    patsy/statsmodels expose each main effect and each interaction (e.g.
    A, B, A:B) as a separate "term", each possibly spanning several
    dummy-variable columns; `wald_test_terms` runs one joint test per term
    using the model's actual covariance (here, the cluster-robust sandwich
    covariance from `fit_cluster_logit`), e.g. the joint significance of the
    road_category x land_status interaction.

    Parameters
    ----------
    result : fitted statsmodels Logit result (from `fit_cluster_logit`),
             fitted via a formula (so `result.model.data.design_info` has
             named terms)

    Returns
    -------
    DataFrame with columns: term, chi2, df, pvalue
    """
    wtt = result.wald_test_terms(skip_single=False, scalar=True)
    table = wtt.table
    out = table.reset_index().rename(
        columns={"index": "term", "statistic": "chi2", "df_constraint": "df"}
    )
    out = out[["term", "chi2", "df", "pvalue"]]
    for _, row in out.iterrows():
        logger.info(
            "Wald test [%s]: chi2=%.2f df=%d p=%.3g",
            row["term"], row["chi2"], row["df"], row["pvalue"],
        )
    return out


# ── Diagnostics ───────────────────────────────────────────────────────────────

def compute_diagnostics(
    result,
    df: pd.DataFrame,
    resid_path: Path | None = None,
) -> tuple[dict, pd.DataFrame]:
    """Compute fit diagnostics and Pearson residuals for a fitted cluster-robust
    logit result.

    Parameters
    ----------
    result      : fitted statsmodels Logit result (from `fit_cluster_logit`)
    df          : DataFrame used to fit the model (must contain alert_post)
    resid_path  : if given, save residuals parquet to this path

    Returns
    -------
    (diag dict, residuals DataFrame)
    """
    y_true = df["alert_post"].values
    # NB: for statsmodels discrete Logit results, .fittedvalues is the linear
    # predictor (Xb), NOT the fitted probability — unlike GLM/GEE results.
    # Use .predict() to get probabilities.
    y_pred = result.predict()
    auc = roc_auc_score(y_true, y_pred)
    mu = np.clip(y_pred, 1e-10, 1 - 1e-10)
    tjur_r2 = mu[y_true == 1].mean() - mu[y_true == 0].mean()
    efron_denominator = np.sum((y_true - y_true.mean()) ** 2)
    efron_r2 = 1.0 - np.sum((y_true - mu) ** 2) / efron_denominator

    try:
        pseudo_r2 = float(result.prsquared)
    except Exception:
        pseudo_r2 = np.nan

    pearson_resid = (y_true - mu) / np.sqrt(mu * (1 - mu))

    # ICC of the Pearson residuals across network_id clusters, via the standard
    # one-way random-effects (ANOVA) estimator. This is computed directly from
    # the residuals rather than from a fitted working-correlation parameter, so
    # it remains meaningful regardless of the covariance estimator used for
    # inference (cluster-robust sandwich on network_id — see fit_cluster_logit
    # docstring).
    try:
        icc_df = pd.DataFrame({
            "network_id": df["network_id"].values,
            "resid": pearson_resid,
        })
        group_means = icc_df.groupby("network_id")["resid"].transform("mean")
        grand_mean = icc_df["resid"].mean()

        N = len(icc_df)
        k = icc_df["network_id"].nunique()
        group_sizes = icc_df.groupby("network_id")["resid"].size()

        ss_between = np.sum(group_sizes * (icc_df.groupby("network_id")["resid"].mean() - grand_mean) ** 2)
        msb = ss_between / (k - 1)
        ss_within = np.sum((icc_df["resid"] - group_means) ** 2)
        msw = ss_within / (N - k)
        n0 = (N - np.sum(group_sizes ** 2) / N) / (k - 1)
        alpha = (msb - msw) / (msb + (n0 - 1) * msw)
    except Exception:
        logger.warning("ICC computation failed", exc_info=True)
        alpha = np.nan

    resid_df = pd.DataFrame({
        "network_id": df["network_id"].values,
        "lon": df["lon"].values,
        "lat": df["lat"].values,
        "y_true": y_true,
        "y_pred": mu,
        "pearson_resid": pearson_resid,
    })

    if resid_path is not None:
        resid_df.to_parquet(resid_path, index=False)
        logger.info("Saved residuals → %s", resid_path)

    diag = {
        "auc": auc,
        "tjur_r2": tjur_r2,
        "efron_r2": efron_r2,
        "pseudo_r2": pseudo_r2,
        "icc": alpha,
    }
    logger.info(
        "AUC=%.4f  Tjur R2=%.4f  Efron R2=%.4f  Pseudo R2=%.4f  ICC=%.4f",
        auc, tjur_r2, efron_r2, pseudo_r2, alpha,
    )
    return diag, resid_df


# ── Predicted probabilities (prior/intercept correction) ─────────────────────

CAT_ORDER  = ["static", "new_pioneer", "new_proximate", "new_reopening"]
RING_ORDER = ["30-100m", "100-250m", "250-500m", "500-1km", "1-2km", "2-5km"]
LS_ORDER   = ["protected", "concession", "undesignated"]


def compute_predicted_probabilities(
    result,
    df: pd.DataFrame,
    tau: float,
) -> pd.DataFrame:
    """Population-calibrated predicted probabilities for every
    (road_category x ring_label x land_status) cell.

    The model was fitted on a 2:1 case-control subsample, so its intercept is
    biased upward relative to the true population prevalence `tau`, while the
    slopes (log-ORs) remain unbiased (Prentice & Pyke, 1979). Because
    case-control sampling multiplies the odds of every cell by the same
    constant factor, the intercept can be corrected by a known offset —
    the King & Zeng (2001) prior correction:

        offset = logit(tau) - logit(ybar)

    where `ybar` is the case fraction actually observed in the fitted sample.
    Adding this constant to every predicted linear predictor recovers
    population-scale probabilities without altering any odds ratio.

    Other covariates (tmf_class_3, slope, road_age, dist_to_settlement_net) are
    held fixed at representative values (intact forest; sample means) so the
    72 cells are only differentiated by road_category x ring_label x
    land_status, exactly as in the reported odds ratios.

    Parameters
    ----------
    result : fitted statsmodels Logit result (from `fit_cluster_logit`)
    df     : DataFrame used to fit the model (must contain alert_post and all
             model covariates)
    tau    : true population prevalence (e.g. the `alert_post` mean from the
             uniform pre-sample), used to compute the intercept offset

    Returns
    -------
    DataFrame with columns: road_category, ring_label, land_status,
    prob, prob_lo, prob_hi (95% CI), log_odds_offset, tau, ybar
    """
    y_true = df["alert_post"].values
    ybar = float(np.mean(y_true))
    offset = float(np.log(tau / (1 - tau)) - np.log(ybar / (1 - ybar)))
    logger.info(
        "Prior correction: tau=%.5f  ybar=%.5f  offset=%.4f", tau, ybar, offset
    )

    design_info = result.model.data.design_info

    grid = pd.DataFrame(
        list(product(CAT_ORDER, RING_ORDER, LS_ORDER)),
        columns=["road_category", "ring_label", "land_status"],
    )
    grid["tmf_class_3"] = "intact"
    grid["slope"] = float(df["slope"].mean())
    # Representative road age per category: population-weighted median of the
    # category's own observed ages (pre-2019 roads: the fixed reference age).
    rep_age = {}
    for cat in CAT_ORDER:
        rows = df[df.road_category == cat]
        w = _population_weights(rows["alert_post"].values, tau, ybar)
        order = np.argsort(rows["road_age"].values)
        cw = np.cumsum(w[order]) / w.sum()
        rep_age[cat] = float(rows["road_age"].values[order][np.searchsorted(cw, 0.5)])
    logger.info("Representative road age per category: %s", rep_age)
    grid["road_age"] = grid["road_category"].map(rep_age)
    grid["dist_to_settlement_net"] = float(df["dist_to_settlement_net"].mean())

    (X_grid,) = patsy.build_design_matrices([design_info], grid, return_type="dataframe")

    beta = result.params.values
    cov = result.cov_params().values
    eta = X_grid.values @ beta
    se_eta = np.sqrt(np.einsum("ij,jk,ik->i", X_grid.values, cov, X_grid.values))

    eta_corr = eta + offset
    prob = expit(eta_corr)
    prob_lo = expit(eta_corr - 1.96 * se_eta)
    prob_hi = expit(eta_corr + 1.96 * se_eta)

    out = grid[["road_category", "ring_label", "land_status"]].copy()
    out["prob"] = prob
    out["prob_lo"] = prob_lo
    out["prob_hi"] = prob_hi
    out["log_odds_offset"] = offset
    out["tau"] = tau
    out["ybar"] = ybar

    ref = out[
        (out.road_category == "static")
        & (out.ring_label == "30-100m")
        & (out.land_status == "undesignated")
    ]
    if not ref.empty:
        logger.info(
            "Reference cell (static, 30-100m, undesignated): predicted prob = %.4f",
            ref.iloc[0]["prob"],
        )
    return out


# ── Marginal effects (average adjusted predictions) ──────────────────────────

CONTINUOUS_PREDICTORS = ["road_age", "slope", "dist_to_settlement_net"]
CATEGORICAL_PREDICTORS = {
    "tmf_class_3": ["intact", "degraded"],
    "land_status": LS_ORDER,
}

# Per-predictor grid-bound overrides. By default, continuous grids span the
# 5th-95th percentile of the full dataset. road_age is overridden to start at
# its observed minimum (1) rather than the 5th percentile (~3.2), so the
# concave shape of the modelled np.log(road_age) effect is visible over the
# full range of the data rather than clipped to the age-dense upper tail.
CONTINUOUS_GRID_BOUNDS = {"road_age": ("min", "max")}


def _population_weights(y: np.ndarray, tau: float, ybar: float) -> np.ndarray:
    return np.where(y == 1, tau / ybar, (1 - tau) / (1 - ybar))


def _category_road_ages(
    df: pd.DataFrame, cat: str, n: int, tau: float, ybar: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Road ages drawn from the population-weighted observed distribution of
    road category `cat`.

    road_age only varies among new roads (all pre-2019 roads share the fixed
    1 Jan 2019 reference), so predictions for a category must use that
    category's own ages rather than every row's age; otherwise new-road cells
    would be evaluated mostly at the pre-2019 age and pre-2019 cells at
    new-road ages that are never observed for them.
    """
    rows = df[df.road_category == cat]
    w = _population_weights(rows["alert_post"].values, tau, ybar)
    return rng.choice(rows["road_age"].values, size=n, replace=True, p=w / w.sum())


def _average_adjusted_prediction(
    mod_df: pd.DataFrame,
    design_info,
    beta: np.ndarray,
    cov: np.ndarray,
    weights: np.ndarray,
    w_sum: float,
    offset: float,
) -> tuple[float, float]:
    """Population-reweighted average predicted probability (and its delta-method
    SE) over the rows of `mod_df`, for a fitted logit's design/params/cov.

    Shared by `compute_marginal_effects` (single-predictor sweeps) and
    `compute_cell_margins` (joint road_category x ring_label x land_status
    grid) so both use identical King & Zeng offset + weighting + delta-method
    machinery.
    """
    (X,) = patsy.build_design_matrices([design_info], mod_df, return_type="dataframe")
    Xv = X.values
    eta = Xv @ beta + offset
    p = expit(eta)
    prob_avg = float(np.sum(weights * p) / w_sum)
    # Delta method: g = d(prob_avg)/d(beta), evaluated at beta_hat.
    # d(p_i)/d(beta) = p_i(1-p_i) * x_i, so
    # g = sum_i w_i * p_i(1-p_i) * x_i / sum(w_i)
    g = (weights * p * (1 - p)) @ Xv / w_sum
    var = float(g @ cov @ g)
    se = np.sqrt(max(var, 0.0))
    return prob_avg, se


def compute_marginal_effects(
    result,
    df: pd.DataFrame,
    tau: float,
    seed: int = 42,
    n_subsample: int = 250_000,
    n_grid: int = 30,
) -> pd.DataFrame:
    """Average adjusted predictions (predictive margins) for individual
    covariates, correctly marginalising over the *observed* distribution of
    every other covariate, including the two-way interactions of
    road_category, ring_label and land_status.

    For a covariate x, and a value v on its grid, this sets x=v for every row
    of a fixed random subsample while leaving every other covariate at each
    row's own observed value, predicts a probability for every row, and takes
    the (King & Zeng population-reweighted) mean. This differs from
    `compute_predicted_probabilities`, which holds *all* other covariates
    fixed at representative values for a small number of discrete cells; here
    only the covariate of interest is swept, and the rest of the sample's
    natural covariate distribution (and interaction structure) is retained,
    matching Stata/R "margins"-style average adjusted predictions.

    Uses the same King & Zeng (2001) prior/intercept correction as
    `compute_predicted_probabilities` to place probabilities on the
    population (pre-sample) scale, and a delta-method standard error
    (see module docstring) computed directly on the probability scale.

    Parameters
    ----------
    result      : fitted statsmodels Logit result (from `fit_cluster_logit`)
    df          : DataFrame used to fit the model (must contain alert_post and
                  all model covariates)
    tau         : true population prevalence (pre-sample mean of alert_post)
    seed        : RNG seed for the fixed random subsample
    n_subsample : size of the subsample used to average over (for speed on a
                  ~3M-row dataset); population weighting still applies
    n_grid      : number of points per continuous-predictor grid (5th-95th
                  percentile of the full `df`, except road_age which spans
                  its full observed min-max range; see CONTINUOUS_GRID_BOUNDS)

    Returns
    -------
    DataFrame with columns: predictor, kind ("continuous"/"categorical"),
    x_value (grid value, NaN for categorical rows), level (category label,
    None for continuous rows), prob, prob_lo, prob_hi (95% CI), tau, ybar
    """
    y_true = df["alert_post"].values
    ybar = float(np.mean(y_true))
    offset = float(np.log(tau / (1 - tau)) - np.log(ybar / (1 - ybar)))
    logger.info(
        "Marginal effects: tau=%.5f  ybar=%.5f  offset=%.4f", tau, ybar, offset
    )

    rng = np.random.default_rng(seed)
    n = len(df)
    if n_subsample < n:
        idx = rng.choice(n, size=n_subsample, replace=False)
        sub = df.iloc[idx].reset_index(drop=True)
    else:
        sub = df.reset_index(drop=True)
    logger.info("Marginal effects: using subsample n=%d (of %d)", len(sub), n)

    y_sub = sub["alert_post"].values
    weights = np.where(y_sub == 1, tau / ybar, (1 - tau) / (1 - ybar))
    w_sum = weights.sum()

    design_info = result.model.data.design_info
    beta = result.params.values
    cov = result.cov_params().values

    def _predict_margin(mod_df: pd.DataFrame) -> tuple[float, float]:
        return _average_adjusted_prediction(
            mod_df, design_info, beta, cov, weights, w_sum, offset
        )

    rows: list[dict] = []

    new_mask = (sub["road_category"] != "static").values
    weights_new = weights[new_mask]
    w_sum_new = weights_new.sum()

    for col in CONTINUOUS_PREDICTORS:
        # road_age only varies among new roads: sweep it over new-road rows
        # only, so pre-2019 roads are never evaluated at unobserved ages.
        if col == "road_age":
            col_vals = df.loc[df.road_category != "static", col].values
            lo, hi = np.nanmin(col_vals), np.nanmax(col_vals)
            grid = np.linspace(lo, hi, n_grid)
            for val in grid:
                mod = sub[new_mask].copy()
                mod[col] = val
                prob, se = _average_adjusted_prediction(
                    mod, design_info, beta, cov, weights_new, w_sum_new, offset
                )
                rows.append({
                    "predictor": col,
                    "kind": "continuous",
                    "x_value": float(val),
                    "level": None,
                    "prob": prob,
                    "prob_lo": max(prob - 1.96 * se, 0.0),
                    "prob_hi": min(prob + 1.96 * se, 1.0),
                })
            logger.info("  marginal effect: %s done (new roads only, %d grid points)", col, n_grid)
            continue
        if col in CONTINUOUS_GRID_BOUNDS:
            lo_spec, hi_spec = CONTINUOUS_GRID_BOUNDS[col]
            col_vals = df[col].values
            lo = np.nanmin(col_vals) if lo_spec == "min" else np.nanpercentile(col_vals, lo_spec)
            hi = np.nanmax(col_vals) if hi_spec == "max" else np.nanpercentile(col_vals, hi_spec)
        else:
            lo, hi = np.nanpercentile(df[col].values, [5, 95])
        grid = np.linspace(lo, hi, n_grid)
        for val in grid:
            mod = sub.copy()
            mod[col] = val
            prob, se = _predict_margin(mod)
            rows.append({
                "predictor": col,
                "kind": "continuous",
                "x_value": float(val),
                "level": None,
                "prob": prob,
                "prob_lo": max(prob - 1.96 * se, 0.0),
                "prob_hi": min(prob + 1.96 * se, 1.0),
            })
        logger.info("  marginal effect: %s done (%d grid points)", col, n_grid)

    for col, levels in CATEGORICAL_PREDICTORS.items():
        for lvl in levels:
            mod = sub.copy()
            mod[col] = lvl
            prob, se = _predict_margin(mod)
            rows.append({
                "predictor": col,
                "kind": "categorical",
                "x_value": np.nan,
                "level": lvl,
                "prob": prob,
                "prob_lo": max(prob - 1.96 * se, 0.0),
                "prob_hi": min(prob + 1.96 * se, 1.0),
            })
        logger.info("  marginal effect: %s done (%d levels)", col, len(levels))

    out = pd.DataFrame(rows)
    out["tau"] = tau
    out["ybar"] = ybar
    return out


def compute_cell_margins(
    result,
    df: pd.DataFrame,
    tau: float,
    seed: int = 42,
    n_subsample: int = 250_000,
) -> pd.DataFrame:
    """Average adjusted predictions (predictive margins) for the joint
    road_category x ring_label x land_status grid (72 cells).

    For each cell, this sets road_category/ring_label/land_status to the
    cell's values for every row of a fixed random subsample, while leaving
    every other covariate (tmf_class_3, slope, road_age,
    dist_to_settlement_net) at each row's own *observed* value — unlike
    `compute_predicted_probabilities`, which holds those covariates fixed at
    representative values (intact forest; sample means) for the same 72
    cells. This function instead marginalises over the real, observed
    covariate distribution (including the true mix of forest conditions),
    matching Stata/R "margins"-style average adjusted predictions and using
    the same population-reweighting machinery as `compute_marginal_effects`.

    Parameters
    ----------
    result      : fitted statsmodels Logit result (from `fit_cluster_logit`)
    df          : DataFrame used to fit the model (must contain alert_post and
                  all model covariates)
    tau         : true population prevalence (pre-sample mean of alert_post)
    seed        : RNG seed for the fixed random subsample
    n_subsample : size of the subsample used to average over

    Returns
    -------
    DataFrame with columns: road_category, ring_label, land_status,
    prob, prob_lo, prob_hi (95% CI), tau, ybar
    """
    y_true = df["alert_post"].values
    ybar = float(np.mean(y_true))
    offset = float(np.log(tau / (1 - tau)) - np.log(ybar / (1 - ybar)))
    logger.info(
        "Cell margins: tau=%.5f  ybar=%.5f  offset=%.4f", tau, ybar, offset
    )

    rng = np.random.default_rng(seed)
    n = len(df)
    if n_subsample < n:
        idx = rng.choice(n, size=n_subsample, replace=False)
        sub = df.iloc[idx].reset_index(drop=True)
    else:
        sub = df.reset_index(drop=True)
    logger.info("Cell margins: using subsample n=%d (of %d)", len(sub), n)

    y_sub = sub["alert_post"].values
    weights = np.where(y_sub == 1, tau / ybar, (1 - tau) / (1 - ybar))
    w_sum = weights.sum()

    design_info = result.model.data.design_info
    beta = result.params.values
    cov = result.cov_params().values

    age_rng = np.random.default_rng(seed + 1)
    cat_ages = {
        cat: _category_road_ages(df, cat, len(sub), tau, ybar, age_rng) for cat in CAT_ORDER
    }

    rows: list[dict] = []
    for cat, ring, ls in product(CAT_ORDER, RING_ORDER, LS_ORDER):
        mod = sub.copy()
        mod["road_age"] = cat_ages[cat]
        mod["road_category"] = cat
        mod["ring_label"] = ring
        mod["land_status"] = ls
        prob, se = _average_adjusted_prediction(
            mod, design_info, beta, cov, weights, w_sum, offset
        )
        rows.append({
            "road_category": cat,
            "ring_label": ring,
            "land_status": ls,
            "prob": prob,
            "prob_lo": max(prob - 1.96 * se, 0.0),
            "prob_hi": min(prob + 1.96 * se, 1.0),
        })
    logger.info("Cell margins: done (%d cells)", len(rows))

    out = pd.DataFrame(rows)
    out["tau"] = tau
    out["ybar"] = ybar

    ref = out[
        (out.road_category == "static")
        & (out.ring_label == "30-100m")
        & (out.land_status == "undesignated")
    ]
    if not ref.empty:
        logger.info(
            "Reference cell (static, 30-100m, undesignated): predicted margin prob = %.4f",
            ref.iloc[0]["prob"],
        )
    return out


# ── Spatial diagnostics ───────────────────────────────────────────────────────

def network_residuals(resid_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate pixel-level Pearson residuals to the network level (mean)."""
    return (
        resid_df.groupby("network_id")
        .agg(lon=("lon", "mean"), lat=("lat", "mean"), resid=("pearson_resid", "mean"))
        .reset_index()
    )


def run_morans_i(
    net: pd.DataFrame,
    knn_k: int = KNN_K,
    n_permutations: int = N_PERMUTATIONS,
):
    """Run Moran's I on network-level residuals.

    Parameters
    ----------
    net            : DataFrame with columns lon, lat, resid (one row per network)
    knn_k          : number of nearest neighbours for spatial weights
    n_permutations : permutation test replicates

    Returns
    -------
    (esda.Moran result, libpysal weights)
    """
    logger.info("Building KNN weights (k=%d, n=%d) …", knn_k, len(net))
    coords = list(zip(net["lon"], net["lat"]))
    w = libpysal.weights.KNN(coords, k=knn_k)
    w.transform = "r"
    logger.info("Running Moran's I (permutations=%d) …", n_permutations)
    np.random.seed(42)  # esda permutations use the global NumPy RNG
    mi = esda.Moran(net["resid"].values, w, permutations=n_permutations)
    logger.info("Moran's I = %.4f  p_sim = %.4f", mi.I, mi.p_sim)
    return mi, w
