"""
sequence_generation.py — Convert per-county time-series into
sliding-window sequences suitable for BiLSTM input.

Leakage prevention:
  - Windows are formed within single county timelines.
  - The target for window ending at day T is the drought score
    at day T + horizon (forecast horizon).
  - Only rows with valid scores are used as prediction targets.
  - County boundaries are respected: no window spans two counties.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from .utils import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Sequence builder
# ---------------------------------------------------------------------------

def build_sequences(
    df: pd.DataFrame,
    feature_cols: List[str],
    window_size: int = 16,
    horizon: int = 7,
    stride: int = 7,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build sliding-window sequences from a preprocessed time-series DataFrame.

    The DataFrame must be sorted by (fips, date) and have a 'score' column
    that is non-NaN on the weekly rows that serve as prediction targets.

    Parameters
    ----------
    df           : preprocessed DataFrame (already scaled)
    feature_cols : list of input feature column names
    window_size  : number of consecutive daily observations per input sequence
    horizon      : number of days ahead to predict (7 = next week's score)
    stride       : step size between consecutive windows (7 = weekly stride)

    Returns
    -------
    X  : float32 array of shape (N, window_size, n_features)
    y  : int64 array of shape (N,)
    fips_arr : int array of shape (N,) — county identifier for each sequence
    """
    X_list, y_list, fips_list = [], [], []

    # Work county by county to avoid cross-boundary windows
    for fips, group in df.groupby("fips", sort=False):
        group = group.sort_values("date").reset_index(drop=True)
        features = group[feature_cols].values.astype(np.float32)
        scores = group["score"].values  # NaN on non-reporting days

        # Find target indices where valid drought label exists with sufficient history
        valid_targets = np.where(~np.isnan(scores))[0]
        min_target_idx = window_size + horizon - 1
        valid_targets = valid_targets[valid_targets >= min_target_idx]

        step = max(1, stride // 7) if stride >= 7 else 1
        valid_targets = valid_targets[::step]

        for target_idx in valid_targets:
            start_idx = target_idx - window_size - horizon + 1
            X_list.append(features[start_idx : start_idx + window_size])
            y_list.append(int(scores[target_idx]))
            fips_list.append(int(fips))

    if not X_list:
        raise ValueError(
            "No valid sequences generated. Check window_size, horizon, and label coverage."
        )

    X = np.stack(X_list, axis=0)            # (N, T, F)
    y = np.array(y_list, dtype=np.int64)    # (N,)
    fips_arr = np.array(fips_list, dtype=np.int64)

    logger.info(
        f"Sequences built: {X.shape[0]:,} samples | "
        f"shape {X.shape} | "
        f"classes {np.unique(y).tolist()}"
    )
    return X, y, fips_arr


def build_sequences_for_split(
    df: pd.DataFrame,
    feature_cols: List[str],
    cfg: dict,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convenience wrapper using config values."""
    return build_sequences(
        df=df,
        feature_cols=feature_cols,
        window_size=cfg["preprocessing"]["window_size"],
        horizon=cfg["preprocessing"]["horizon"],
        stride=cfg["preprocessing"]["stride"],
    )


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------

class DroughtSequenceDataset(Dataset):
    """
    PyTorch Dataset wrapping pre-built (X, y) arrays.

    Parameters
    ----------
    X     : numpy float32 array (N, T, F)
    y     : numpy int64 array (N,)
    """

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X)          # (N, T, F) float32
        self.y = torch.from_numpy(y)          # (N,) int64

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


def build_dataloaders(
    X_train: np.ndarray, y_train: np.ndarray,
    X_val: np.ndarray, y_val: np.ndarray,
    X_test: np.ndarray, y_test: np.ndarray,
    batch_size: int = 512,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Build PyTorch DataLoaders from pre-built sequence arrays."""
    train_ds = DroughtSequenceDataset(X_train, y_train)
    val_ds   = DroughtSequenceDataset(X_val,   y_val)
    test_ds  = DroughtSequenceDataset(X_test,  y_test)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size * 2, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size * 2, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    logger.info(
        f"DataLoaders built: "
        f"train={len(train_ds):,} | val={len(val_ds):,} | test={len(test_ds):,}"
    )
    return train_loader, val_loader, test_loader


# ---------------------------------------------------------------------------
# Class weight computation
# ---------------------------------------------------------------------------

def compute_class_weights(y: np.ndarray, num_classes: int) -> torch.Tensor:
    """
    Compute inverse-frequency class weights for imbalanced classification.

    Returns a float32 tensor of shape (num_classes,).
    """
    counts = np.bincount(y, minlength=num_classes).astype(np.float32)
    counts = np.where(counts == 0, 1, counts)   # avoid division by zero
    weights = counts.sum() / (num_classes * counts)
    weights = weights / weights.sum() * num_classes  # normalize
    logger.info(f"Class weights: {np.round(weights, 3).tolist()}")
    return torch.tensor(weights, dtype=torch.float32)
