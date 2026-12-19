"""
data_download.py — Download the US Drought Meteorological dataset from Kaggle.

Usage:
    python scripts/prepare_data.py --download

Requirements:
    - Kaggle API credentials in ~/.kaggle/kaggle.json
      OR environment variables KAGGLE_USERNAME and KAGGLE_KEY
    - pip install kaggle
"""

from __future__ import annotations

import os
import shutil
import zipfile
from pathlib import Path
from typing import Optional

from .utils import get_logger, ensure_dirs

logger = get_logger(__name__)

KAGGLE_DATASET_ID = "cdminix/us-drought-meteorological-data"
EXPECTED_FILES = [
    "train_timeseries.csv",
    "validation_timeseries.csv",
    "test_timeseries.csv",
    "soil_data.csv",
]


def check_kaggle_credentials() -> bool:
    """Return True if Kaggle credentials appear to be configured."""
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    has_file = kaggle_json.exists()
    has_env = bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    return has_file or has_env


def expected_files_present(raw_dir: str | Path) -> bool:
    """Return True if all expected dataset files already exist in raw_dir."""
    raw_dir = Path(raw_dir)
    missing = [f for f in EXPECTED_FILES if not (raw_dir / f).exists()]
    if missing:
        logger.info(f"Missing files in {raw_dir}: {missing}")
        return False
    logger.info(f"All expected files already present in {raw_dir}")
    return True


def download_dataset(raw_dir: str | Path = "data/raw", force: bool = False) -> None:
    """
    Download the US Drought Meteorological dataset from Kaggle.

    Parameters
    ----------
    raw_dir : str or Path
        Directory where raw data files should be saved.
    force : bool
        If True, re-download even if files already exist.
    """
    raw_dir = Path(raw_dir)
    ensure_dirs(raw_dir)

    if not force and expected_files_present(raw_dir):
        logger.info("Dataset already downloaded. Skipping. Pass force=True to re-download.")
        return

    if not check_kaggle_credentials():
        _print_manual_download_instructions(raw_dir)
        return

    try:
        import kaggle  # noqa: F401
    except ImportError:
        logger.error("kaggle package not installed. Run: pip install kaggle")
        _print_manual_download_instructions(raw_dir)
        return

    logger.info(f"Downloading dataset '{KAGGLE_DATASET_ID}' to {raw_dir} ...")
    try:
        import subprocess
        result = subprocess.run(
            [
                "kaggle", "datasets", "download",
                "-d", KAGGLE_DATASET_ID,
                "-p", str(raw_dir),
                "--unzip",
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            logger.error(f"kaggle CLI failed:\n{result.stderr}")
            _print_manual_download_instructions(raw_dir)
            return

        logger.info("Download complete.")
        _verify_downloaded_files(raw_dir)

    except FileNotFoundError:
        logger.error("kaggle CLI not found. Trying Python API...")
        _download_via_python_api(raw_dir)


def _download_via_python_api(raw_dir: Path) -> None:
    """Fallback: use the kaggle Python API directly."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApiExtended
        api = KaggleApiExtended()
        api.authenticate()
        api.dataset_download_files(KAGGLE_DATASET_ID, path=str(raw_dir), unzip=True)
        logger.info("Download via Python API complete.")
        _verify_downloaded_files(raw_dir)
    except Exception as exc:
        logger.error(f"Python API download failed: {exc}")
        _print_manual_download_instructions(raw_dir)


def _verify_downloaded_files(raw_dir: Path) -> None:
    """Check that all expected files are present after download."""
    missing = [f for f in EXPECTED_FILES if not (raw_dir / f).exists()]
    if missing:
        logger.warning(
            f"Download may be incomplete. Missing files: {missing}\n"
            f"Check {raw_dir} for the actual file names."
        )
    else:
        logger.info("All expected files verified successfully.")


def _print_manual_download_instructions(raw_dir: Path) -> None:
    """Print clear manual download instructions when automated download fails."""
    instructions = f"""
╔══════════════════════════════════════════════════════════════════╗
║           MANUAL DATASET DOWNLOAD REQUIRED                       ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  Dataset: Predict Droughts using Weather & Soil Data             ║
║  Kaggle:  https://www.kaggle.com/datasets/                       ║
║           cdminix/us-drought-meteorological-data                 ║
║                                                                  ║
║  Steps:                                                          ║
║  1. Go to the Kaggle URL above.                                  ║
║  2. Click "Download" (requires free Kaggle account).             ║
║  3. Unzip the downloaded archive.                                ║
║  4. Move these 4 files to:  {str(raw_dir):<30}║
║                                                                  ║
║     • train_timeseries.csv                                       ║
║     • validation_timeseries.csv                                  ║
║     • test_timeseries.csv                                        ║
║     • soil_data.csv                                              ║
║                                                                  ║
║  OR configure the Kaggle API:                                    ║
║  1. Kaggle → Account → Create API Token → download kaggle.json   ║
║  2. Place kaggle.json in ~/.kaggle/kaggle.json                   ║
║  3. chmod 600 ~/.kaggle/kaggle.json  (Linux/Mac)                 ║
║  4. Re-run this script.                                          ║
║                                                                  ║
║  For Google Colab:                                               ║
║  from google.colab import files                                  ║
║  files.upload()  # upload kaggle.json                            ║
║  !mkdir ~/.kaggle && mv kaggle.json ~/.kaggle/                   ║
║  !chmod 600 ~/.kaggle/kaggle.json                                ║
╚══════════════════════════════════════════════════════════════════╝
"""
    print(instructions)
