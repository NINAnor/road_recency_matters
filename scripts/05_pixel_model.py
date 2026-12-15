"""Script 05: Pixel-level logistic model (cluster-robust logit).

Fits a cluster-robust logistic regression on data/processed/pixel_sample.parquet:

Primary — logistic regression with cluster-robust ("sandwich") standard
  errors, clustered on network_id. Point estimates are identical to an
  ordinary (unclustered) logit fit; only the reported standard errors differ,
  correctly accounting for within-network correlation.

Formula:
  alert_post ~ C(road_category) * C(ring_label)
             + C(road_category) * C(land_status)
             + C(ring_label) * C(land_status)
             + C(tmf_class_3) + slope + log(road_age)
             + log1p(dist_to_settlement_net)
  (utils.MODEL_FORMULA; reference: pre-2019 road, 30-100 m, undesignated)

  Land designation uses strict national protected areas (IUCN Ia-IV or
  national parks). These contain very few pixels near new roads, so the
  road x distance x designation term is not estimable and is omitted.

  Settlement distance is entered at the *network* level (per-network median
  over the uniform pre-sample, see build_features) rather than the pixel
  level, as a measure of the accessibility of the road network as a whole.
  Pre-2019 segments have no network ID, so each segment is its own network.

road_category encoding (4 levels, ref = "static"):
  static         — pre-2019 Kleinschroth roads
  new_proximate  — new roads within 2 km of an active static road, or with an
                   endpoint connecting to an active road (junction/extension
                   merged into proximate in 01_prepare_roads.py)
  new_reopening  — new roads in networks where >= 10% of segments individually
                   overlap an abandoned static road corridor (network-level
                   classification)
  new_pioneer    — new roads > 2 km from any active road and not in a reopening
                   network

  The `new_other` category (connectors only after the junction/extension merge)
  is excluded from the model. Connectors bridge two existing active roads without
  extending into new territory and make up only ~2% of new segments.

ring_label reference: '30-100m' (closest band; effects decay outward)
land_status reference: 'undesignated'

Joint significance (Wald tests)
--------------------------------
For every formula term block (each main effect and each interaction, across
all its dummy-variable columns), we run a joint cluster-robust Wald
chi-squared test via `compute_joint_wald_tests` (statsmodels
`wald_test_terms`). These are reported in Table S4b.

Predicted probabilities
------------------------
Because the model is fitted on a 2:1 case-control subsample, the fitted
intercept is biased upward relative to the true population prevalence, while
odds ratios remain unbiased (Prentice & Pyke, 1979). To support results
expressed as absolute (population-scale) probabilities rather than only odds
ratios, we additionally compute a King & Zeng (2001) prior/intercept
correction using the true prevalence `tau` estimated from the uniform
pre-sample (data/processed/pixel_presample.parquet), and predict probabilities
for every road_category x ring_label x land_status cell, holding other
covariates fixed at representative values (intact forest; sample means;
pixel_model_probabilities.csv, not used in the paper). This does not change
any odds ratio — only the absolute probability scale.

We also compute the same 72 road_category x ring_label x land_status cells as
average adjusted predictions (`compute_cell_margins`) — i.e. marginalising
over the *observed* distribution of the other covariates (including the true
mix of forest conditions) rather than holding them at representative values.
This is the scale used by Figure 4 and Table S5.

Marginal effects (average adjusted predictions)
------------------------------------------------
For Figure 5, we also compute average adjusted predictions
(predictive margins) for road_age, slope, dist_to_settlement_net, tmf_class_3
and land_status individually: each covariate is swept over a grid (or its
category levels) while every other covariate is left at its own observed
value across a large random subsample, marginalising over the two-way
interactions and the natural covariate distribution. See
`compute_marginal_effects` in utils.py.

Output
------
  data/processed/pixel_model_coefs.csv
  data/processed/pixel_model_diagnostics.csv
  data/processed/pixel_model_wald.csv
  data/processed/pixel_model_probabilities.csv
  data/processed/pixel_model_probabilities_margins.csv
  data/processed/pixel_model_marginal_effects.csv
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from utils import (
    MODEL_FORMULA,
    coef_table,
    compute_cell_margins,
    compute_diagnostics,
    compute_joint_wald_tests,
    compute_marginal_effects,
    compute_predicted_probabilities,
    fit_cluster_logit,
    model_population,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

PIXEL_SAMPLE = Path("data/processed/pixel_sample.parquet")
PIXEL_PRESAMPLE = Path("data/processed/pixel_presample.parquet")

MODEL_LABEL = "Logit"

FORMULA = MODEL_FORMULA


# ── Feature engineering ───────────────────────────────────────────────────────
# build_features imported from utils

# ── Models ────────────────────────────────────────────────────────────────────

def _fit_logit(df: pd.DataFrame):
    return fit_cluster_logit(df, FORMULA, label=MODEL_LABEL)


def model_diagnostics(result, df: pd.DataFrame) -> dict:
    """Compute fit diagnostics and save Pearson residuals for spatial diagnostics."""
    resid_path = Path("data/processed/pixel_model_residuals.parquet")
    diag, _ = compute_diagnostics(result, df, resid_path=resid_path)
    logger.info(
        "  AUC=%.4f  Tjur R2=%.4f  Efron R2=%.4f  Pseudo R2=%.4f  ICC=%.4f",
        diag["auc"], diag["tjur_r2"], diag["efron_r2"],
        diag["pseudo_r2"], diag["icc"],
    )
    return diag


# ── Results formatting ────────────────────────────────────────────────────────
# coef_table imported from utils

# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    logger.info("Loading pixel sample …")
    df = pd.read_parquet(PIXEL_SAMPLE)
    logger.info("  %d rows, %d networks", len(df), df.network_id.nunique())

    required = {"land_status", "slope", "dist_to_settlement_net", "tmf_2018", "pre_road_alert"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"Missing columns: {missing}. Run scripts 03 and 04 first.")

    # Connectors (new_other) are excluded: heterogeneous category with sparse
    # cells in the 3-way interaction. Pixels with a pre-road alert and rows with
    # missing covariates are also dropped (see utils.model_population).
    df_all = model_population(df, require_covariates=False)
    df = model_population(df)

    logger.info("road_category:\n%s", df.road_category.value_counts().to_string())
    logger.info("land_status:\n%s", df.land_status.value_counts().to_string())
    logger.info("tmf_class_3:\n%s", df.tmf_class_3.value_counts().to_string())

    res = _fit_logit(df)
    diag = model_diagnostics(res, df)
    coef_tbl = coef_table(res, MODEL_LABEL)

    # Print road_category main effects and land_status interactions
    road_terms = coef_tbl[coef_tbl.term.str.contains("road_category")]["term"].tolist()
    land_terms = [t for t in road_terms if "land_status" in t]
    main_terms = [t for t in road_terms if "land_status" not in t and "ring_label" not in t]
    print(f"\n=== {MODEL_LABEL} — road_category main effects at 30–100 m (undesignated) ===")
    print(
        coef_tbl[coef_tbl.term.isin(main_terms)][["term", "OR", "CI_lo", "CI_hi", "pvalue"]]
        .to_string(index=False, float_format=lambda x: f"{x:.3f}")
    )
    print(f"\n=== {MODEL_LABEL} — road_category × land_status interactions ===")
    print(
        coef_tbl[coef_tbl.term.isin(land_terms)][["term", "OR", "CI_lo", "CI_hi", "pvalue"]]
        .to_string(index=False, float_format=lambda x: f"{x:.3f}")
    )

    out_csv = Path("data/processed/pixel_model_coefs.csv")
    coef_tbl.to_csv(out_csv, index=False)
    res.cov_params().to_csv(Path("data/processed/pixel_model_cov.csv"))
    logger.info("Saved %d coefficient rows → %s", len(coef_tbl), out_csv)

    diag_csv = Path("data/processed/pixel_model_diagnostics.csv")
    pd.DataFrame([diag]).to_csv(diag_csv, index=False)
    logger.info("Saved diagnostics → %s", diag_csv)
    logger.info(
        "  AUC=%.4f  Tjur R2=%.4f  Efron R2=%.4f  Pseudo R2=%.4f  ICC=%.4f",
        diag["auc"], diag["tjur_r2"], diag["efron_r2"],
        diag["pseudo_r2"], diag["icc"],
    )

    # ── Joint significance (Wald tests) ──────────────────────────────────
    wald_tbl = compute_joint_wald_tests(res)
    wald_csv = Path("data/processed/pixel_model_wald.csv")
    wald_tbl.to_csv(wald_csv, index=False)
    logger.info("Saved %d Wald-test rows → %s", len(wald_tbl), wald_csv)
    print("\n=== Joint Wald tests (per formula term) ===")
    print(wald_tbl.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # ── Predicted probabilities (prior-corrected to population prevalence) ──
    if not PIXEL_PRESAMPLE.exists():
        logger.warning(
            "  %s not found — skipping predicted-probability export. "
            "Run script 03 to regenerate the pre-sample.", PIXEL_PRESAMPLE,
        )
    else:
        # King & Zeng prior correction from the actual sampling design. Within
        # the eligible population, cases and controls were drawn with
        # fractions s_case and s_ctrl, so the intercept offset is
        # log(s_ctrl / s_case). This stays valid after the complete-case
        # covariate filter (which the pre-sample cannot reproduce: it has no
        # slope). `tau` below is the effective prevalence implied by that
        # offset and the fitted sample's case fraction, which is what the
        # prediction helpers expect.
        presample = model_population(
            pd.read_parquet(
                PIXEL_PRESAMPLE,
                columns=["alert_post", "road_source", "road_type", "tmf_2018",
                         "network_id", "pre_road_alert"],
            ),
            require_covariates=False,
        )
        s_case = df_all.alert_post.sum() / presample.alert_post.sum()
        s_ctrl = (1 - df_all.alert_post).sum() / (1 - presample.alert_post).sum()
        offset = float(np.log(s_ctrl / s_case))
        ybar = float(df["alert_post"].mean())
        tau = float(expit(offset + np.log(ybar / (1 - ybar))))
        logger.info(
            "Pre-sample prevalence %.5f (n=%d); sampling fractions case=%.4f ctrl=%.6f; "
            "effective tau for the complete-case fit = %.5f",
            presample.alert_post.mean(), len(presample), s_case, s_ctrl, tau,
        )
        prob_df = compute_predicted_probabilities(res, df, tau=tau)
        prob_csv = Path("data/processed/pixel_model_probabilities.csv")
        prob_df.to_csv(prob_csv, index=False)
        logger.info("Saved %d predicted-probability rows → %s", len(prob_df), prob_csv)

        # ── Joint road x ring x governance cell margins (average adjusted
        # predictions, marginalising over the observed covariate distribution)
        cell_margins_df = compute_cell_margins(res, df, tau=tau)
        cell_margins_csv = Path("data/processed/pixel_model_probabilities_margins.csv")
        cell_margins_df.to_csv(cell_margins_csv, index=False)
        logger.info(
            "Saved %d cell-margin probability rows → %s",
            len(cell_margins_df), cell_margins_csv,
        )

        # ── Marginal effects (average adjusted predictions) ──────────────
        margins_df = compute_marginal_effects(res, df, tau=tau)
        margins_csv = Path("data/processed/pixel_model_marginal_effects.csv")
        margins_df.to_csv(margins_csv, index=False)
        logger.info("Saved %d marginal-effect rows → %s", len(margins_df), margins_csv)


if __name__ == "__main__":
    main()
