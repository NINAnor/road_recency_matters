"""Script 00: Download all raster tiles required for the analysis.

Downloads 24 files covering 4 tile IDs: 10N_010E, 10N_020E, 00N_010E, 00N_020E.

Per tile:
  - data/raw/radd/radd_<tile>.tif           (WUR RADD alerts via GFW, needs API key)
  - data/raw/tmf/JRC_TMF_TransitionMap_MainClasses_<tile>.tif  (JRC, no auth)
  - data/raw/tmf/JRC_TMF_DeforestationYear_<tile>.tif  (JRC, no auth)
  - data/raw/tmf/JRC_TMF_DegradationYear_<tile>.tif    (JRC, no auth)
  - data/raw/hansen/Hansen_GFC-2023-v1.11_lossyear_<tile>.tif  (GCS, no auth)
  - data/raw/hansen/Hansen_GFC-2023-v1.11_treecover2000_<tile>.tif  (GCS, no auth)

RADD downloads need a personal (free) Global Forest Watch API key. It is read
from the GFW_API_KEY environment variable or, if that is not set, from a
config.local.yaml file at the project root (gitignored; see
config.example.yaml). No key is included in this repository.
Files that already exist and are > 100 kB are skipped.
"""

import logging
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]

def _load_api_key() -> str:
    """Return the user's GFW API key (env var GFW_API_KEY or config.local.yaml)."""
    key = os.environ.get("GFW_API_KEY", "").strip()
    if key:
        return key
    p = ROOT / "config.local.yaml"
    if p.exists():
        cfg = yaml.safe_load(p.read_text()) or {}
        return str(cfg.get("gfw_api_key", "")).strip()
    return ""


# ── Tile definitions ──────────────────────────────────────────────────────────
# All 4 tiles covering the study area (10-30°E, 10°S-10°N)
TILE_IDS = ["10N_010E", "10N_020E", "00N_010E", "00N_020E"]

# JRC TMF tile name convention uses N/E prefix (N10_E10 etc.)
_TMF_ID = {
    "10N_010E": "N10_E10",
    "10N_020E": "N10_E20",
    "00N_010E": "N0_E10",
    "00N_020E": "N0_E20",
}


def _tile_downloads(tile_id: str, api_key: str) -> list[tuple[str, Path, bool]]:
    """Return list of (url, local_path, needs_auth) for one tile ID."""
    tmf_id = _TMF_ID[tile_id]
    return [
        (
            f"https://data-api.globalforestwatch.org/dataset/wur_radd_alerts"
            f"/latest/download/geotiff?grid=10/100000&tile_id={tile_id}&pixel_meaning=date_conf",
            ROOT / f"data/raw/radd/radd_{tile_id}.tif",
            True,
        ),
        (
            f"https://ies-ows.jrc.ec.europa.eu/iforce/tmf_v1/download.py"
            f"?type=tile&dataset=TransitionMap_MainClasses"
            f"&lat={tmf_id.split('_')[0]}&lon={tmf_id.split('_')[1]}",
            ROOT / f"data/raw/tmf/JRC_TMF_TransitionMap_MainClasses_{tmf_id}.tif",
            False,
        ),
        *[
            (
                f"https://ies-ows.jrc.ec.europa.eu/iforce/tmf_v1/download.py"
                f"?type=tile&dataset={layer}"
                f"&lat={tmf_id.split('_')[0]}&lon={tmf_id.split('_')[1]}",
                ROOT / f"data/raw/tmf/JRC_TMF_{layer}_{tmf_id}.tif",
                False,
            )
            for layer in ("DeforestationYear", "DegradationYear")
        ],
        (
            f"https://storage.googleapis.com/earthenginepartners-hansen"
            f"/GFC-2023-v1.11/Hansen_GFC-2023-v1.11_lossyear_{tile_id}.tif",
            ROOT / f"data/raw/hansen/Hansen_GFC-2023-v1.11_lossyear_{tile_id}.tif",
            False,
        ),
        (
            f"https://storage.googleapis.com/earthenginepartners-hansen"
            f"/GFC-2023-v1.11/Hansen_GFC-2023-v1.11_treecover2000_{tile_id}.tif",
            ROOT / f"data/raw/hansen/Hansen_GFC-2023-v1.11_treecover2000_{tile_id}.tif",
            False,
        ),
    ]


# ── Download helpers ──────────────────────────────────────────────────────────

def _download(url: str, out: Path, api_key: str = "") -> bool:
    """Download url → out. Uses curl with API key header if api_key is given,
    otherwise wget with urllib fallback. Skips if file already exists (> 100 kB).
    Returns True on success."""
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size > 100_000:
        logger.info("  Already exists: %s (%.1f MB)", out.name, out.stat().st_size / 1e6)
        return True
    logger.info("  Downloading → %s", out)

    if api_key:
        try:
            result = subprocess.run(
                ["curl", "-sL", "-H", f"x-api-key: {api_key}", "-o", str(out), url],
                timeout=1200,
            )
            ok = result.returncode == 0 and out.exists() and out.stat().st_size > 100_000
        except subprocess.TimeoutExpired:
            logger.error("  curl timed out")
            out.unlink(missing_ok=True)
            return False
    else:
        ok = False
        try:
            result = subprocess.run(
                ["wget", "-q", "--show-progress", "-O", str(out), url],
                timeout=1200,
            )
            ok = result.returncode == 0 and out.exists() and out.stat().st_size > 100_000
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass
        if not ok:
            logger.info("  wget failed — trying urllib …")
            try:
                urllib.request.urlretrieve(url, out)
                ok = out.exists() and out.stat().st_size > 100_000
            except Exception as e:
                logger.error("  urllib failed: %s", e)
                out.unlink(missing_ok=True)
                return False

    if ok:
        logger.info("  OK (%.1f MB)", out.stat().st_size / 1e6)
    else:
        logger.error("  Download produced empty/missing file: %s", out)
        out.unlink(missing_ok=True)
    return ok


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    api_key = _load_api_key()
    if not api_key:
        logger.error(
            "No GFW API key found. Get a free key at https://www.globalforestwatch.org "
            "and set the GFW_API_KEY environment variable, or put "
            "'gfw_api_key: <your key>' in config.local.yaml (see config.example.yaml)."
        )
        sys.exit(1)

    results: dict[str, bool] = {}
    for tile_id in TILE_IDS:
        logger.info("\n── Tile %s ──────────────────────────────────────────", tile_id)
        for url, out, needs_auth in _tile_downloads(tile_id, api_key):
            key = out.name
            results[key] = _download(url, out, api_key=api_key if needs_auth else "")

    logger.info("\n── Summary ───────────────────────────────────────────────")
    failed = [name for name, ok in results.items() if not ok]
    ok_count = len(results) - len(failed)
    logger.info("  %d / %d files OK", ok_count, len(results))
    if failed:
        for name in failed:
            logger.error("  FAILED: %s", name)
        sys.exit(1)
    else:
        logger.info("All tiles downloaded. Ready to run the pipeline.")


if __name__ == "__main__":
    main()
