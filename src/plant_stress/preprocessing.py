"""
preprocessing.py — Feature engineering, scaling, and merging for the
US Drought Meteorological dataset.

Design principles:
  - Scalers fitted on training data ONLY.
  - Same fitted scaler applied to validation and test splits.
  - Soil features merged as static context per county.
  - No future information used to fill missing values.
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

from .utils import get_logger, ensure_dirs

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Meteorological feature columns (18 NASA POWER variables)
# ---------------------------------------------------------------------------

MET_FEATURES = [
    "T2M",          # Temperature at 2 meters (°C)
    "T2M_MAX",      # Maximum temperature
    "T2M_MIN",      # Minimum temperature
    "T2MDEW",       # Dew/frost point temperature
    "T2MWET",       # Wet bulb temperature
    "T2M_RANGE",    # Temperature range
    "TS",           # Earth skin temperature
    "WS10M",        # Wind speed at 10 meters
    "WS10M_MAX",    # Maximum wind speed
    "WS10M_MIN",    # Minimum wind speed
    "WS10M_RANGE",  # Wind speed range
    "WS50M",        # Wind speed at 50 meters
    "WS50M_MAX",    # Maximum wind speed at 50 m
    "WS50M_MIN",    # Minimum wind speed at 50 m
    "WS50M_RANGE",  # Wind speed range at 50 m
    "QV2M",         # Specific humidity at 2 meters
    "RH2M",         # Relative humidity
    "PRECTOT",      # Total precipitation
    "PS",           # Surface pressure
]

# Actual columns differ slightly across Kaggle versions; we dynamically detect them.
TARGET_COL = "score"
ID_COLS = ["fips", "date"]


def get_met_feature_cols(df: pd.DataFrame) -> List[str]:
    """Return the meteorological feature columns present in df."""
    return [c for c in MET_FEATURES if c in df.columns]


def get_soil_feature_cols(soil_df: pd.DataFrame) -> List[str]:
    """Return soil feature columns (excluding fips and any identifier columns)."""
    return [c for c in soil_df.columns if c.lower() not in ("fips",)]


# ---------------------------------------------------------------------------
# Missing value handling
# ---------------------------------------------------------------------------

def handle_missing(df: pd.DataFrame, method: str = "forward_fill") -> pd.DataFrame:
    """
    Handle missing values in the time-series.

    Parameters
    ----------
    method : "forward_fill" | "linear_interp" | "mean_fill" | "drop"
    """
    df = df.copy()

    # Sort by county and date first to ensure correct temporal fill
    df = df.sort_values(["fips", "date"]).reset_index(drop=True)

    feat_cols = get_met_feature_cols(df)

    if method == "forward_fill":
        df[feat_cols] = df.groupby("fips")[feat_cols].transform(
            lambda x: x.ffill().bfill()
        )
    elif method == "linear_interp":
        df[feat_cols] = df.groupby("fips")[feat_cols].transform(
            lambda x: x.interpolate(method="linear", limit_direction="both")
        )
    elif method == "mean_fill":
        means = df[feat_cols].mean()
        df[feat_cols] = df[feat_cols].fillna(means)
    elif method == "drop":
        df = df.dropna(subset=feat_cols)
    else:
        raise ValueError(f"Unknown missing-value method: {method}")

    return df


# ---------------------------------------------------------------------------
# Scaling
# ---------------------------------------------------------------------------

def build_scaler(method: str = "standard"):
    """Return an unfitted sklearn scaler."""
    if method == "standard":
        return StandardScaler()
    elif method == "minmax":
        return MinMaxScaler()
    elif method == "robust":
        return RobustScaler()
    else:
        raise ValueError(f"Unknown scaler: {method}")


def fit_scaler(
    train_df: pd.DataFrame,
    feat_cols: List[str],
    method: str = "standard",
) -> object:
    """Fit a scaler on training data and return it."""
    scaler = build_scaler(method)
    scaler.fit(train_df[feat_cols].values)
    logger.info(f"Scaler ({method}) fitted on {len(feat_cols)} features.")
    return scaler


def apply_scaler(
    df: pd.DataFrame,
    feat_cols: List[str],
    scaler,
) -> pd.DataFrame:
    """Apply a pre-fitted scaler to df (in-place, float32 to save memory)."""
    df[feat_cols] = scaler.transform(df[feat_cols].values).astype("float32")
    return df


# ---------------------------------------------------------------------------
# Soil merging
# ---------------------------------------------------------------------------

def merge_soil(
    ts_df: pd.DataFrame,
    soil_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Left-join static soil features onto the time-series by fips.

    Returns
    -------
    merged_df  : DataFrame with soil columns added
    soil_cols  : list of the appended soil column names
    """
    soil_cols = get_soil_feature_cols(soil_df)
    # Rename to avoid clashes
    soil_renamed = soil_df[["fips"] + soil_cols].copy()
    merged = ts_df.merge(soil_renamed, on="fips", how="left")
    missing_soil = merged[soil_cols].isnull().mean().max()
    if missing_soil > 0:
        logger.warning(
            f"After soil merge, up to {missing_soil*100:.1f}% of soil rows are NaN "
            "(counties without soil data). Filling with column means."
        )
        col_means = merged[soil_cols].mean()
        merged[soil_cols] = merged[soil_cols].fillna(col_means)
    logger.info(f"Soil features merged ({len(soil_cols)} columns).")
    return merged, soil_cols


# ---------------------------------------------------------------------------
# Target handling
# ---------------------------------------------------------------------------

def extract_labels(df: pd.DataFrame) -> pd.Series:
    """
    Return the score column as integers, dropping NaN rows.
    The score is present only on Tuesdays (weekly); other days are NaN.
    """
    return df[TARGET_COL].dropna().astype(int)


def filter_label_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only rows where a drought score is recorded (weekly rows)."""
    return df.dropna(subset=[TARGET_COL]).copy()


# ---------------------------------------------------------------------------
# Full preprocessing pipeline
# ---------------------------------------------------------------------------

class PreprocessingPipeline:
    """
    Encapsulates the complete preprocessing logic.

    Usage
    -----
    pipeline = PreprocessingPipeline(cfg)
    train_df = pipeline.fit_transform(raw_train, soil)
    val_df   = pipeline.transform(raw_val, soil)
    test_df  = pipeline.transform(raw_test, soil)
    pipeline.save("artifacts/models/pipeline.pkl")
    """

    def __init__(self, cfg: Dict):
        self.cfg = cfg
        self.scaler = None
        self.feat_cols: List[str] = []
        self.soil_cols: List[str] = []
        self.all_feature_cols: List[str] = []
        self._fitted = False

    def fit_transform(
        self,
        train_ts: pd.DataFrame,
        soil_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Fit pipeline on training data and transform it."""
        logger.info("Fitting preprocessing pipeline on training data...")

        # 1. Sort
        train_ts = train_ts.sort_values(["fips", "date"]).reset_index(drop=True)

        # 2. Handle missing met values
        train_ts = handle_missing(train_ts, self.cfg["preprocessing"]["handle_missing"])

        # 3. Merge soil
        if self.cfg["preprocessing"].get("include_soil", True):
            train_ts, self.soil_cols = merge_soil(train_ts, soil_df)

        # 4. Identify feature columns
        self.feat_cols = get_met_feature_cols(train_ts)
        self.all_feature_cols = self.feat_cols + self.soil_cols

        # 5. Fit scaler on training features only
        self.scaler = fit_scaler(
            train_ts, self.all_feature_cols,
            self.cfg["preprocessing"]["scale_method"]
        )

        # 6. Scale
        train_ts = apply_scaler(train_ts, self.all_feature_cols, self.scaler)

        self._fitted = True
        logger.info(
            f"Pipeline fitted. Features: {len(self.all_feature_cols)} "
            f"(met={len(self.feat_cols)}, soil={len(self.soil_cols)})"
        )
        return train_ts

    def transform(
        self,
        ts_df: pd.DataFrame,
        soil_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Transform a validation or test split using the fitted pipeline."""
        if not self._fitted:
            raise RuntimeError("Pipeline not fitted yet. Call fit_transform first.")

        ts_df = ts_df.sort_values(["fips", "date"]).reset_index(drop=True)
        ts_df = handle_missing(ts_df, self.cfg["preprocessing"]["handle_missing"])

        if self.cfg["preprocessing"].get("include_soil", True):
            ts_df, _ = merge_soil(ts_df, soil_df)

        ts_df = apply_scaler(ts_df, self.all_feature_cols, self.scaler)
        return ts_df

    def save(self, path: str | Path) -> None:
        """Serialize the fitted pipeline to disk."""
        path = Path(path)
        ensure_dirs(path.parent)
        with open(path, "wb") as f:
            pickle.dump(self, f)
        logger.info(f"Pipeline saved to {path}")

    @staticmethod
    def load(path: str | Path) -> "PreprocessingPipeline":
        """Load a serialized pipeline from disk."""
        with open(path, "rb") as f:
            pipeline = pickle.load(f)
        logger.info(f"Pipeline loaded from {path}")
        return pipeline
