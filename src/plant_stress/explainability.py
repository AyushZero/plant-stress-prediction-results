"""
explainability.py — SHAP-based feature attribution and temporal attention
extraction for the Plant Stress Prediction project.

SHAP explainer choice: DeepExplainer
  - Compatible with PyTorch neural networks.
  - Uses a background dataset to estimate expected feature contributions.
  - Returns SHAP values per time step per feature → shape (N, T, F).
  - Aggregated across time steps to produce per-feature global importance.

Temporal attention:
  - Extracted directly from the model's forward pass (no extra computation).
  - Returns weights across T time steps for each sample.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .utils import get_logger, ensure_dirs

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Attention extraction
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_attention_weights(
    model: nn.Module,
    X: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    """
    Run model forward pass and collect temporal attention weights.

    Parameters
    ----------
    model      : trained model that returns (logits, attn_weights)
    X          : input sequences (N, T, F) as float32 numpy array
    device     : torch device
    batch_size : inference batch size

    Returns
    -------
    attn_weights : (N, T) array of attention probabilities, or None if model
                   does not produce attention weights.
    """
    model.eval()
    all_weights = []
    n = X.shape[0]

    for start in range(0, n, batch_size):
        batch = torch.from_numpy(X[start : start + batch_size]).to(device)
        _, weights = model(batch)
        if weights is None:
            logger.warning("Model does not output attention weights.")
            return None
        all_weights.append(weights.cpu().numpy())

    return np.concatenate(all_weights, axis=0)   # (N, T)


# ---------------------------------------------------------------------------
# SHAP computation
# ---------------------------------------------------------------------------

def _wrap_model_for_shap(model: nn.Module, device: torch.device):
    """
    Return a callable that wraps model.forward so SHAP can call it.
    Input/output must be numpy arrays for DeepExplainer compatibility.
    """
    model.eval()

    class _ModelWrapper(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, x):
            logits, _ = self.inner(x)
            return logits

    return _ModelWrapper(model).to(device)


def compute_shap_values(
    model: nn.Module,
    X_background: np.ndarray,
    X_explain: np.ndarray,
    device: torch.device,
    nsamples: int = 200,
) -> Optional[np.ndarray]:
    """
    Compute SHAP values using DeepExplainer.

    Parameters
    ----------
    model         : trained PyTorch model
    X_background  : background reference samples (n_bg, T, F) float32
    X_explain     : samples to explain (n_exp, T, F) float32
    device        : torch device
    nsamples      : not used for DeepExplainer but kept for API symmetry

    Returns
    -------
    shap_values : list of arrays, one per class, each (N, T, F)
                  or None if SHAP computation fails.
    """
    try:
        import shap
    except ImportError:
        logger.error("shap not installed. Run: pip install shap")
        return None

    wrapped = _wrap_model_for_shap(model, device)

    bg_tensor = torch.from_numpy(X_background).to(device)
    exp_tensor = torch.from_numpy(X_explain).to(device)

    logger.info(
        f"Computing SHAP values: "
        f"{X_background.shape[0]} background, {X_explain.shape[0]} explain samples"
    )

    try:
        explainer = shap.DeepExplainer(wrapped, bg_tensor)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            shap_values = explainer.shap_values(exp_tensor)
        # shap_values: list of (N, T, F) per class, or single (N, T, F)
        if not isinstance(shap_values, list):
            shap_values = [shap_values]
        logger.info(
            f"SHAP computation complete. "
            f"Shape per class: {shap_values[0].shape}"
        )
        return shap_values
    except Exception as exc:
        logger.error(f"DeepExplainer failed: {exc}")
        logger.info("Falling back to GradientExplainer...")
        return _compute_shap_gradient(wrapped, bg_tensor, exp_tensor)


def _compute_shap_gradient(wrapped, bg_tensor, exp_tensor):
    """Fallback: GradientExplainer (less accurate but more stable)."""
    try:
        import shap
        explainer = shap.GradientExplainer(wrapped, bg_tensor)
        shap_values = explainer.shap_values(exp_tensor)
        if not isinstance(shap_values, list):
            shap_values = [shap_values]
        logger.info("GradientExplainer SHAP computation complete.")
        return shap_values
    except Exception as exc:
        logger.error(f"GradientExplainer also failed: {exc}")
        return None


# ---------------------------------------------------------------------------
# SHAP aggregation helpers
# ---------------------------------------------------------------------------

def aggregate_shap_mean_abs(
    shap_values: List[np.ndarray],
    feature_names: List[str],
    predicted_class: int = None,
) -> np.ndarray:
    """
    Aggregate SHAP values across time steps and samples.

    If predicted_class is given, use SHAP values for that class only.
    Otherwise, sum absolute SHAP values across all classes.

    Returns feature_importance of shape (n_features,).
    """
    if predicted_class is not None:
        sv = np.abs(shap_values[predicted_class])   # (N, T, F)
    else:
        sv = np.sum([np.abs(sv) for sv in shap_values], axis=0)  # (N, T, F)

    # Mean over samples and time steps
    return sv.mean(axis=(0, 1))  # (F,)


def get_top_features(
    importance: np.ndarray,
    feature_names: List[str],
    top_k: int = 10,
) -> Tuple[List[str], np.ndarray]:
    """Return top_k features sorted by mean absolute SHAP importance."""
    idx = np.argsort(importance)[::-1][:top_k]
    return [feature_names[i] for i in idx], importance[idx]


def shap_per_class_importance(
    shap_values: List[np.ndarray],
    feature_names: List[str],
    class_names: List[str],
) -> Dict[str, Dict[str, float]]:
    """
    For each class, compute mean absolute SHAP importance per feature.

    Returns a dict: {class_name: {feature_name: importance}}
    """
    result = {}
    for cls_idx, cls_name in enumerate(class_names):
        sv = np.abs(shap_values[cls_idx]).mean(axis=(0, 1))  # (F,)
        result[cls_name] = {
            feat: float(val) for feat, val in zip(feature_names, sv)
        }
    return result


# ---------------------------------------------------------------------------
# Save SHAP artefacts
# ---------------------------------------------------------------------------

def save_shap_results(
    shap_values: List[np.ndarray],
    feature_names: List[str],
    class_names: List[str],
    output_dir: str | Path,
    prefix: str = "shap",
) -> None:
    """Save SHAP value arrays and aggregated importance to disk."""
    output_dir = Path(output_dir)
    ensure_dirs(output_dir)

    # Save raw arrays per class (compressed)
    for i, cls_name in enumerate(class_names):
        fname = output_dir / f"{prefix}_class_{i}_{cls_name.replace(' ', '_')}.npy"
        np.save(fname, shap_values[i])

    # Save aggregated importance as CSV
    import pandas as pd
    rows = {"feature": feature_names}
    for i, cls_name in enumerate(class_names):
        imp = np.abs(shap_values[i]).mean(axis=(0, 1))
        rows[cls_name] = imp
    pd.DataFrame(rows).to_csv(output_dir / f"{prefix}_feature_importance.csv", index=False)
    logger.info(f"SHAP results saved to {output_dir}")


def compute_attention_shap_congruence(
    attn_weights: np.ndarray,
    shap_values: List[np.ndarray],
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """
    Compute Attention-Attribution Congruence Score (AACS).
    Quantifies the Pearson correlation between daily temporal attention alpha_t
    and total daily SHAP feature importance sum_j |phi_{t,j}| for predicted classes.
    """
    n_samples = attn_weights.shape[0]
    correlations = []

    for i in range(n_samples):
        cls = int(y_pred[i])
        sv_sample = shap_values[cls][i]  # (T, F)
        daily_shap_mass = np.abs(sv_sample).sum(axis=-1)  # (T,)
        daily_attn = attn_weights[i]                      # (T,)

        if np.std(daily_attn) > 1e-8 and np.std(daily_shap_mass) > 1e-8:
            r = np.corrcoef(daily_attn, daily_shap_mass)[0, 1]
            if not np.isnan(r):
                correlations.append(float(r))

    mean_aacs = float(np.mean(correlations)) if correlations else 0.0
    median_aacs = float(np.median(correlations)) if correlations else 0.0
    return {
        "mean_aacs": round(mean_aacs, 4),
        "median_aacs": round(median_aacs, 4),
        "congruence_samples": len(correlations),
    }

