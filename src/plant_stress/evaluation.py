"""
evaluation.py — Test-set evaluation, metrics, and model comparison.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from .utils import get_logger, DROUGHT_SHORT_NAMES, ensure_dirs

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Prediction collection
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Run inference on a DataLoader.

    Returns
    -------
    preds        : predicted class indices (N,)
    probs        : softmax probabilities (N, num_classes)
    targets      : ground-truth labels (N,)
    """
    model.eval()
    all_preds, all_probs, all_targets = [], [], []

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device, non_blocking=True)
        logits, _ = model(X_batch)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        preds = probs.argmax(axis=-1)
        all_probs.append(probs)
        all_preds.append(preds)
        all_targets.append(y_batch.numpy())

    return (
        np.concatenate(all_preds),
        np.concatenate(all_probs, axis=0),
        np.concatenate(all_targets),
    )


def predict_rf(clf, X_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Run Random Forest inference on flattened test sequences."""
    X_flat = X_test.reshape(X_test.shape[0], -1)
    preds = clf.predict(X_flat)
    probs = clf.predict_proba(X_flat)
    return preds, probs


def compute_early_warning_index(probs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute Continuous Agro-Climatic Early Warning Index (EWI) and predictive entropy.

    Parameters
    ----------
    probs : (N, num_classes) array of predicted class probabilities.

    Returns
    -------
    ewi     : (N,) array of expected severity score in [0.0, num_classes - 1]
    entropy : (N,) array of predictive uncertainty entropy H(p) = -sum p_k * log(p_k + 1e-12)
    """
    num_classes = probs.shape[1]
    tiers = np.arange(num_classes, dtype=np.float32)
    ewi = np.dot(probs, tiers)
    eps = 1e-12
    entropy = -np.sum(probs * np.log(probs + eps), axis=-1)
    return ewi, entropy


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 6,
    class_names: Optional[List[str]] = None,
    probs: Optional[np.ndarray] = None,
) -> Dict:
    """
    Compute the full set of classification metrics.

    Returns a dict suitable for JSON serialization.
    """
    if class_names is None:
        class_names = DROUGHT_SHORT_NAMES[:num_classes]

    labels = list(range(num_classes))

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0)
        ),
        "adjacent_accuracy": float(np.mean(np.abs(y_true - y_pred) <= 1)),
        "mean_absolute_severity_error": float(np.mean(np.abs(y_true - y_pred))),
        "extreme_false_alarm_rate": float(np.mean((y_true == 0) & (y_pred >= 4))),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        "classification_report": classification_report(
            y_true, y_pred,
            labels=labels,
            target_names=class_names,
            zero_division=0,
            output_dict=True,
        ),
        "per_class": {},
    }

    # Per-class breakdown
    per_class_p = precision_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
    per_class_r = recall_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
    per_class_f = f1_score(y_true, y_pred, average=None, labels=labels, zero_division=0)

    for i, name in enumerate(class_names):
        metrics["per_class"][name] = {
            "precision": float(per_class_p[i]),
            "recall": float(per_class_r[i]),
            "f1": float(per_class_f[i]),
            "support": int((y_true == i).sum()),
        }

    if probs is not None:
        ewi, entropy = compute_early_warning_index(probs)
        metrics["mean_ewi"] = float(np.mean(ewi))
        metrics["mean_predictive_entropy"] = float(np.mean(entropy))

    return metrics


def print_metrics_summary(metrics: Dict, model_name: str = "") -> None:
    """Print a compact metrics summary to stdout."""
    label = f"  [{model_name}]" if model_name else ""
    print(f"\n{'='*55}")
    print(f"  Evaluation Results{label}")
    print(f"{'='*55}")
    print(f"  Accuracy      : {metrics['accuracy']:.4f}")
    print(f"  Macro F1      : {metrics['macro_f1']:.4f}")
    print(f"  Weighted F1   : {metrics['weighted_f1']:.4f}")
    print(f"  Macro Prec.   : {metrics['macro_precision']:.4f}")
    print(f"  Macro Recall  : {metrics['macro_recall']:.4f}")
    print(f"\n  Per-class F1:")
    for cls, vals in metrics["per_class"].items():
        print(f"    {cls:<28} F1={vals['f1']:.3f}  (n={vals['support']:,})")
    print(f"{'='*55}\n")


# ---------------------------------------------------------------------------
# Save/load metrics
# ---------------------------------------------------------------------------

def save_metrics(
    metrics: Dict,
    path: str | Path,
    model_name: str = "model",
) -> None:
    """Save metrics dict as JSON."""
    path = Path(path)
    ensure_dirs(path.parent)
    payload = {"model": model_name, "metrics": metrics}
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    logger.info(f"Metrics saved to {path}")


def save_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    path: str | Path,
    class_names: Optional[List[str]] = None,
) -> None:
    """Save per-sample predictions to CSV."""
    path = Path(path)
    ensure_dirs(path.parent)
    if class_names is None:
        class_names = DROUGHT_SHORT_NAMES[:probs.shape[1]]
    df = pd.DataFrame({"y_true": y_true, "y_pred": y_pred})
    for i, name in enumerate(class_names):
        df[f"prob_{name}"] = probs[:, i]
    df.to_csv(path, index=False)
    logger.info(f"Predictions saved to {path}")


# ---------------------------------------------------------------------------
# Model comparison table
# ---------------------------------------------------------------------------

def build_comparison_table(results: Dict[str, Dict]) -> pd.DataFrame:
    """
    Build a comparison DataFrame from a dict of {model_name: metrics_dict}.

    Returns a DataFrame with one row per model.
    """
    rows = []
    for name, m in results.items():
        row = {
            "Model": name,
            "Accuracy": round(m["accuracy"], 4),
            "Macro F1": round(m["macro_f1"], 4),
            "Weighted F1": round(m["weighted_f1"], 4),
            "Macro Precision": round(m["macro_precision"], 4),
            "Macro Recall": round(m["macro_recall"], 4),
        }
        if "adjacent_accuracy" in m:
            row["Adjacent Acc (±1)"] = round(m["adjacent_accuracy"], 4)
        if "mean_absolute_severity_error" in m:
            row["MASE"] = round(m["mean_absolute_severity_error"], 4)
        rows.append(row)
    df = pd.DataFrame(rows).set_index("Model")
    return df


def save_comparison_table(table: pd.DataFrame, path: str | Path) -> None:
    path = Path(path)
    ensure_dirs(path.parent)
    table.to_csv(path)
    logger.info(f"Comparison table saved to {path}")
