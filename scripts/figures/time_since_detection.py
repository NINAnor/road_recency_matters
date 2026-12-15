"""time_since_detection: annual alert rate near new roads by distance band
and year since road detection (Figure 3d-f, drawn by F03_descriptive.py, and
Table S7). This script only writes the tables used in the text.

For year k after detection (k = 1..5), the annual alert rate in a distance band
is the share of pixels that receive their first high-confidence RADD alert in
(fdd + k-1 yr, fdd + k yr], among pixels with no alert by fdd + k-1 yr and with
complete follow-up for that year (fdd + k yr before 1 Jan 2025).

Inputs
------
  data/processed/pixel_presample.parquet
Outputs
-------
  data/processed/time_since_detection_hazard.csv
  data/processed/time_since_detection_far_share.csv
"""

import logging
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from utils import (
    PIXEL_PRESAMPLE,
    RCPARAMS,
    RING_ORDER,
    ROOT,
    derive_features,
)

plt.rcParams.update(RCPARAMS)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

OBS_DAYS = (datetime(2025, 1, 1) - datetime(2014, 12, 31)).days  # exclusive end
YEAR = 365.25
N_YEARS = 5
NEW_CATS = ["new_pioneer", "new_proximate", "new_reopening"]
OUT_HAZARD = ROOT / "data/processed/time_since_detection_hazard.csv"
OUT_FAR = ROOT / "data/processed/time_since_detection_far_share.csv"
YEAR_COLORS = plt.get_cmap("viridis")(np.linspace(0.0, 0.85, N_YEARS))


def annual_hazard(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    has_alert = df.alert_days > 0
    for k in range(N_YEARS):
        start = df.fdd_days + k * YEAR
        end = start + YEAR
        at_risk = (end < OBS_DAYS) & ~(has_alert & (df.alert_days <= start))
        event = at_risk & has_alert & (df.alert_days > start) & (df.alert_days <= end)
        g = pd.DataFrame({
            "road_category": df.road_category[at_risk],
            "ring_label": df.ring_label[at_risk],
            "event": event[at_risk],
        })
        for cat, sub in [("all_new", g), *[(c, g[g.road_category == c]) for c in NEW_CATS]]:
            agg = sub.groupby("ring_label").event.agg(["mean", "size"])
            for ring, r in agg.iterrows():
                rows.append({"road_category": cat, "year": k + 1, "ring_label": ring,
                             "rate_pct": 100 * r["mean"], "n_at_risk": int(r["size"])})
    return pd.DataFrame(rows)


def far_share(df: pd.DataFrame) -> pd.DataFrame:
    """Share of year-k alerts located > 250 m from the road, using the same
    year windows and full-follow-up rule as annual_hazard()."""
    a = df[df.alert_days > 0].copy()
    a["year"] = np.ceil((a.alert_days - a.fdd_days) / YEAR).astype(int)
    a = a[(a.year >= 1) & (a.year <= N_YEARS)]
    a = a[a.fdd_days + a.year * YEAR < OBS_DAYS]
    a["far"] = ~a.ring_label.isin(["30-100m", "100-250m"])
    out = a.groupby(["road_category", "year"]).far.agg(["mean", "size"]).reset_index()
    out = out.rename(columns={"mean": "share_beyond_250m", "size": "n_alerts"})
    out["share_beyond_250m"] *= 100
    return out


def main():
    df = derive_features(pd.read_parquet(
        PIXEL_PRESAMPLE,
        columns=["road_source", "road_type", "tmf_2018", "pre_road_alert", "alert_post",
                 "alert_days", "fdd_days", "ring_label"],
    ))
    df = df[df.road_category.isin(NEW_CATS)].reset_index(drop=True)
    logger.info("New-road pixels: %d", len(df))

    hz = annual_hazard(df)
    hz.to_csv(OUT_HAZARD, index=False)
    fs = far_share(df)
    fs.to_csv(OUT_FAR, index=False)
    logger.info("Saved %s and %s", OUT_HAZARD, OUT_FAR)
    print(hz[hz.road_category == "all_new"].pivot(index="year", columns="ring_label",
          values="rate_pct")[RING_ORDER].round(2).to_string())
    print(fs.pivot(index="road_category", columns="year", values="share_beyond_250m").round(1))


if __name__ == "__main__":
    main()
