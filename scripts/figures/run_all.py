"""run_all: Draw all paper figures from the saved pipeline outputs.

Run the analysis pipeline first (scripts 00-08, see README). Figures S6 and S8
are drawn by 08_reverse_causality.py and 07_wri_drivers.py, together with
their model outputs, and are therefore not re-run here.

Usage
-----
  uv run python scripts/figures/run_all.py
"""

import logging
import subprocess
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

SCRIPTS_DIR = Path(__file__).parent

FIGURE_SCRIPTS = [
    # Main text
    "F01_study_area.py",
    "F02_road_examples.py",
    "F03_descriptive.py",
    "F04_probability_distance.py",
    "F05_covariates.py",
    # Supplementary
    "FS2_road_datasets.py",
    "FS5_odds_ratio_distance.py",
    # Tables for Figure 3d-f and Table S7
    "time_since_detection.py",
]


def main():
    failed = []
    for script in FIGURE_SCRIPTS:
        path = SCRIPTS_DIR / script
        logger.info("Running %s ...", script)
        result = subprocess.run(
            [sys.executable, str(path)],
            capture_output=False,
        )
        if result.returncode != 0:
            logger.error("FAILED: %s (exit code %d)", script, result.returncode)
            failed.append(script)
        else:
            logger.info("OK: %s", script)

    if failed:
        logger.error("Failed scripts: %s", failed)
        sys.exit(1)
    else:
        logger.info("All figure scripts completed successfully.")


if __name__ == "__main__":
    main()
