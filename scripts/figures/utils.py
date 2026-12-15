"""Shared style, palettes, paths and helpers for all figure scripts."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT            = Path(__file__).resolve().parents[2]
FIG_DIR         = ROOT / "figures/analysis"
PIXEL_SAMPLE    = ROOT / "data/processed/pixel_sample.parquet"
PIXEL_PRESAMPLE = ROOT / "data/processed/pixel_presample.parquet"
COEFS_CSV       = ROOT / "data/processed/pixel_model_coefs.csv"
COV_CSV         = ROOT / "data/processed/pixel_model_cov.csv"
PROBS_MARGINS_CSV = ROOT / "data/processed/pixel_model_probabilities_margins.csv"
MARGINS_CSV     = ROOT / "data/processed/pixel_model_marginal_effects.csv"
ROADS_NEW       = ROOT / "data/processed/roads_new.parquet"
ROADS_STATIC    = ROOT / "data/processed/roads_static.parquet"

# ── Global style ──────────────────────────────────────────────────────────────
FIG_W   = 7.09   # inches = 180 mm
FIG_DPI = 300

RCPARAMS = {
    "font.family":       "sans-serif",
    "font.sans-serif":   ["Helvetica Neue", "Helvetica", "DejaVu Sans"],
    "font.size":         8,
    "axes.labelsize":    8.5,
    "axes.titlesize":    9,
    "axes.titleweight":  "bold",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.linewidth":    0.6,
    "axes.edgecolor":    "#555555",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.labelsize":   7.5,
    "ytick.labelsize":   7.5,
    "xtick.direction":   "in",
    "ytick.direction":   "in",
    "legend.fontsize":   7,
    "legend.frameon":    False,
    "figure.dpi":        FIG_DPI,
    "pdf.fonttype":      42,
    "ps.fonttype":       42,
}

plt.rcParams.update(RCPARAMS)

# ── Colour palettes ───────────────────────────────────────────────────────────
PALETTE = {
    "static":        "#5B7C99",
    "new_pioneer":   "#C45B28",
    "new_proximate": "#2A7F7F",
    "new_reopening": "#7A5195",
}
LABELS = {
    "static":        "Pre-2019",
    "new_pioneer":   "New: pioneer",
    "new_proximate": "New: proximate",
    "new_reopening": "New: reopening",
}
CAT_ORDER   = ["static", "new_pioneer", "new_proximate", "new_reopening"]
RING_ORDER  = ["30-100m", "100-250m", "250-500m", "500-1km", "1-2km", "2-5km"]
RING_LABELS = ["30-100", "100-250", "250-500", "500-1k", "1-2k", "2-5k"]

TMF_COLORS = {"intact": "#4E9B6B", "degraded": "#E8A64C", "other": "#C4C4C4"}
TMF_ORDER  = ["intact", "degraded"]
TMF_LABELS = {"intact": "Intact", "degraded": "Degraded"}

LS_PALETTE = {
    "protected":    "#2E7D32",
    "concession":   "#A67C52",
    "undesignated": "#6B7B8D",
}
LS_LABELS = {
    "protected":    "Protected\narea",
    "concession":   "Logging\nconcession",
    "undesignated": "Undesignated",
}
LS_ORDER = ["protected", "concession", "undesignated"]


# ── Data helpers ──────────────────────────────────────────────────────────────

def derive_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add road_category and tmf_class_3 columns; drop new_other and pixels
    with a pre-road alert (same eligibility as the model, see scripts/utils.py)."""
    import numpy as np  # noqa: PLC0415
    df = df.copy()
    df["road_category"] = np.select(
        [
            df.road_source == "static",
            df.road_type == "pioneer",
            df.road_type == "proximate",
            df.road_type == "reopening",
        ],
        ["static", "new_pioneer", "new_proximate", "new_reopening"],
        default="new_other",
    )
    df = df[df.road_category != "new_other"]
    if "pre_road_alert" in df.columns:
        df = df[~df.pre_road_alert.astype(bool)]
    df = df.reset_index(drop=True)
    df["tmf_class_3"] = df["tmf_2018"].map({1: "intact", 2: "degraded"})
    return df


def compute_combined_ors(coefs: pd.DataFrame) -> pd.DataFrame:
    """Combined OR for every (road_category x ring x land designation) cell,
    relative to (pre-2019, 30-100 m, undesignated), for the two-way model
    (scripts/utils.MODEL_FORMULA). Variance c' V c uses the full
    cluster-robust covariance matrix.
    """
    logit_coefs = coefs[coefs.model == "Logit"].set_index("term")
    cov = pd.read_csv(COV_CSV, index_col=0)

    def _rc(cat):
        return f"C(road_category, Treatment('static'))[T.{cat}]"

    def _rl(ring):
        return f"C(ring_label, Treatment('30-100m'))[T.{ring}]"

    def _ls(ls):
        return f"C(land_status, Treatment('undesignated'))[T.{ls}]"

    rows = []
    for cat in CAT_ORDER:
        for ring in RING_ORDER:
            for ls in LS_ORDER:
                terms = []
                if cat != "static":
                    terms.append(_rc(cat))
                if ring != "30-100m":
                    terms.append(_rl(ring))
                if ls != "undesignated":
                    terms.append(_ls(ls))
                if cat != "static" and ring != "30-100m":
                    terms.append(f"{_rc(cat)}:{_rl(ring)}")
                if cat != "static" and ls != "undesignated":
                    terms.append(f"{_rc(cat)}:{_ls(ls)}")
                if ring != "30-100m" and ls != "undesignated":
                    terms.append(f"{_rl(ring)}:{_ls(ls)}")

                missing = [t for t in terms if t not in logit_coefs.index]
                if missing:
                    raise KeyError(f"Model terms not found: {missing}")
                log_or = float(logit_coefs.loc[terms, "log_OR"].sum())
                log_se = float(np.sqrt(cov.loc[terms, terms].values.sum())) if terms else 0.0
                rows.append({
                    "road_category": cat,
                    "ring_label":    ring,
                    "land_status":   ls,
                    "OR":    np.exp(log_or),
                    "CI_lo": np.exp(log_or - 1.96 * log_se),
                    "CI_hi": np.exp(log_or + 1.96 * log_se),
                })

    return pd.DataFrame(rows)


# ── Axes helpers ──────────────────────────────────────────────────────────────

def panel_label(ax: plt.Axes, letter: str) -> None:
    """Place bold panel label at top-left of axes."""
    ax.text(-0.02, 1.06, f"({letter})", transform=ax.transAxes,
            fontsize=10, fontweight="bold", va="bottom", ha="right")


def despine(ax: plt.Axes, left: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if not left:
        ax.spines["left"].set_visible(False)
        ax.tick_params(left=False)

