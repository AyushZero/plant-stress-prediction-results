"""
data_inspection.py — Load, inspect, and profile the raw dataset.

Produces a dataset quality report including:
  - File sizes
  - Shape and dtypes
  - Missing value counts
  - Target distribution
  - Temporal coverage
  - Unique county counts
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .utils import get_logger, DROUGHT_SHORT_NAMES

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_split(
    raw_dir: str | Path,
    split: str,  # "train" | "validation" | "test"
    n_counties: Optional[int] = None,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Load one time-series CSV split.

    Parameters
    ----------
    raw_dir : path to the raw data directory
    split   : one of "train", "validation", "test"
    n_counties : if set, subsample this many counties (for lite mode)
    seed    : random seed for county subsampling
    """
    raw_dir = Path(raw_dir)
    fname = f"{split}_timeseries.csv"
    fpath = raw_dir / fname

    if not fpath.exists():
        raise FileNotFoundError(
            f"File not found: {fpath}\nRun data_download first."
        )

    logger.info(f"Loading {fname} ...")
    df = pd.read_csv(fpath, parse_dates=["date"])
    logger.info(f"  Shape: {df.shape}")

    if n_counties is not None:
        available = df["fips"].unique()
        rng = np.random.default_rng(seed)
        chosen = rng.choice(available, size=min(n_counties, len(available)), replace=False)
        df = df[df["fips"].isin(chosen)].copy()
        logger.info(f"  Subsampled to {len(chosen)} counties → {df.shape}")

    return df


def load_soil(raw_dir: str | Path) -> pd.DataFrame:
    """Load the static soil data and return a DataFrame indexed by fips."""
    fpath = Path(raw_dir) / "soil_data.csv"
    if not fpath.exists():
        raise FileNotFoundError(f"Soil file not found: {fpath}")
    df = pd.read_csv(fpath)
    logger.info(f"Soil data loaded: {df.shape}")
    return df


def load_all_splits(
    raw_dir: str | Path,
    n_counties: Optional[int] = None,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, validation, test, and soil data."""
    train = load_split(raw_dir, "train", n_counties, seed)
    val   = load_split(raw_dir, "validation", n_counties, seed)
    test  = load_split(raw_dir, "test", n_counties, seed)
    soil  = load_soil(raw_dir)
    return train, val, test, soil


# ---------------------------------------------------------------------------
# Inspection
# ---------------------------------------------------------------------------

def inspect_dataframe(df: pd.DataFrame, name: str = "DataFrame") -> Dict:
    """Return a dict of basic quality metrics for one split."""
    report = {
        "name": name,
        "shape": list(df.shape),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_values": df.isnull().sum().to_dict(),
        "missing_pct": (df.isnull().mean() * 100).round(2).to_dict(),
        "n_counties": int(df["fips"].nunique()) if "fips" in df.columns else None,
        "date_range": None,
        "target_distribution": None,
    }

    if "date" in df.columns:
        report["date_range"] = {
            "start": str(df["date"].min().date()),
            "end": str(df["date"].max().date()),
            "n_days": int((df["date"].max() - df["date"].min()).days),
        }

    if "score" in df.columns:
        counts = (
            df["score"]
            .dropna()
            .astype(int)
            .value_counts()
            .sort_index()
        )
        report["target_distribution"] = {
            DROUGHT_SHORT_NAMES[k] if 0 <= k < 6 else str(k): int(v)
            for k, v in counts.items()
        }

    return report


def print_inspection_report(report: Dict) -> None:
    """Pretty-print an inspection report to stdout."""
    print(f"\n{'='*60}")
    print(f"  Dataset: {report['name']}")
    print(f"{'='*60}")
    print(f"  Shape:       {report['shape'][0]:,} rows × {report['shape'][1]} cols")
    if report.get("n_counties"):
        print(f"  Counties:    {report['n_counties']:,}")
    if report.get("date_range"):
        dr = report["date_range"]
        print(f"  Date range:  {dr['start']}  →  {dr['end']}  ({dr['n_days']:,} days)")

    if report.get("missing_pct"):
        print(f"\n  Missing values (top 10):")
        mv = sorted(report["missing_pct"].items(), key=lambda x: -x[1])[:10]
        for col, pct in mv:
            if pct > 0:
                print(f"    {col:<30} {pct:>6.2f}%")

    if report.get("target_distribution"):
        print(f"\n  Target (score) distribution:")
        for cls, cnt in report["target_distribution"].items():
            print(f"    {cls:<25} {cnt:>9,}")

    print(f"{'='*60}\n")


def full_inspection_report(
    raw_dir: str | Path,
    n_counties: Optional[int] = None,
    save_path: Optional[str | Path] = None,
) -> Dict:
    """
    Load all splits and produce a combined inspection report.

    Parameters
    ----------
    raw_dir    : raw data directory
    n_counties : subsample counties (None = all)
    save_path  : if provided, save the report as JSON
    """
    train, val, test, soil = load_all_splits(raw_dir, n_counties)

    reports = {
        "train": inspect_dataframe(train, "Training Split (2000–2009)"),
        "validation": inspect_dataframe(val, "Validation Split (2010–2011)"),
        "test": inspect_dataframe(test, "Test Split (2012–2020)"),
        "soil": {
            "name": "Soil Data",
            "shape": list(soil.shape),
            "columns": list(soil.columns),
        },
    }

    for r in reports.values():
        print_inspection_report(r)

    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f:
            json.dump(reports, f, indent=2)
        logger.info(f"Inspection report saved to {save_path}")

    return reports
