"""
visualization.py — All plotting functions for the Plant Stress Prediction project.

Every function saves figures to disk and returns the matplotlib Figure object
so they can also be displayed inline in notebooks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")   # non-interactive backend safe for scripts
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

from .utils import get_logger, ensure_dirs, DROUGHT_SHORT_NAMES

logger = get_logger(__name__)

# Consistent color palette across all plots
PALETTE = sns.color_palette("Set2", n_colors=6)
CLASS_COLORS = {name: PALETTE[i] for i, name in enumerate(DROUGHT_SHORT_NAMES)}

FIGDIR = Path("artifacts/figures")


def _save_fig(fig: plt.Figure, path: str | Path, dpi: int = 150) -> None:
    path = Path(path)
    ensure_dirs(path.parent)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    logger.info(f"Figure saved: {path}")


# ---------------------------------------------------------------------------
# Training curves
# ---------------------------------------------------------------------------

def plot_training_curves(
    history: Dict,
    model_name: str = "model",
    save_dir: str | Path = FIGDIR,
) -> plt.Figure:
    """Plot loss and accuracy/F1 training curves."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss
    axes[0].plot(epochs, history["train_loss"], label="Train", color="#2196F3")
    axes[0].plot(epochs, history["val_loss"], label="Val", color="#FF5722", linestyle="--")
    axes[0].set_title("Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Accuracy
    axes[1].plot(epochs, history["train_acc"], label="Train", color="#2196F3")
    axes[1].plot(epochs, history["val_acc"], label="Val", color="#FF5722", linestyle="--")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    # Macro F1
    axes[2].plot(epochs, history["val_macro_f1"], label="Val Macro F1", color="#4CAF50")
    best_ep = history.get("best_epoch", 0)
    best_f1 = history.get("best_val_macro_f1", 0)
    axes[2].axvline(best_ep, color="red", linestyle=":", linewidth=1.5,
                    label=f"Best epoch {best_ep}")
    axes[2].set_title("Validation Macro F1")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Macro F1")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    fig.suptitle(f"Training Curves — {model_name}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    _save_fig(fig, Path(save_dir) / f"training_curves_{model_name}.png")
    return fig


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Optional[List[str]] = None,
    model_name: str = "model",
    normalize: bool = True,
    save_dir: str | Path = FIGDIR,
) -> plt.Figure:
    """Plot a confusion matrix heatmap."""
    if class_names is None:
        class_names = DROUGHT_SHORT_NAMES[:cm.shape[0]]

    if normalize:
        cm_plot = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
        fmt = ".2f"
        title_suffix = "(Normalized)"
    else:
        cm_plot = cm
        fmt = "d"
        title_suffix = "(Counts)"

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm_plot,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.5,
        ax=ax,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title(f"Confusion Matrix {title_suffix}\n{model_name}", fontsize=12)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    _save_fig(fig, Path(save_dir) / f"confusion_matrix_{model_name}.png")
    return fig


# ---------------------------------------------------------------------------
# Model comparison bar chart
# ---------------------------------------------------------------------------

def plot_model_comparison(
    comparison_df: pd.DataFrame,
    metric: str = "Macro F1",
    save_dir: str | Path = FIGDIR,
) -> plt.Figure:
    """Horizontal bar chart comparing models on a chosen metric."""
    df = comparison_df.reset_index()
    df = df.sort_values(metric, ascending=True)

    fig, ax = plt.subplots(figsize=(9, max(4, len(df) * 0.8)))
    bars = ax.barh(df["Model"], df[metric], color=PALETTE[:len(df)], edgecolor="white")
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=9)
    ax.set_xlabel(metric, fontsize=11)
    ax.set_title(f"Model Comparison — {metric}", fontsize=12, fontweight="bold")
    ax.set_xlim(0, min(1.05, df[metric].max() * 1.15))
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    _save_fig(fig, Path(save_dir) / f"model_comparison_{metric.replace(' ', '_').lower()}.png")
    return fig


# ---------------------------------------------------------------------------
# Temporal attention visualization
# ---------------------------------------------------------------------------

def plot_attention_weights(
    attn_weights: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    feature_names: Optional[List[str]] = None,
    n_samples: int = 5,
    class_names: Optional[List[str]] = None,
    save_dir: str | Path = FIGDIR,
) -> plt.Figure:
    """
    Plot temporal attention weight distributions for a selection of samples.

    Parameters
    ----------
    attn_weights : (N, T) attention weights
    y_true       : true class labels (N,)
    y_pred       : predicted class labels (N,)
    n_samples    : number of samples to plot
    """
    if class_names is None:
        class_names = DROUGHT_SHORT_NAMES

    T = attn_weights.shape[1]
    time_steps = np.arange(1, T + 1)

    # Select one sample per class (if available)
    selected_idx = []
    for cls in range(6):
        cls_idx = np.where((y_true == cls) & (y_pred == cls))[0]
        if len(cls_idx) > 0:
            selected_idx.append(cls_idx[0])
    selected_idx = selected_idx[:n_samples]

    if not selected_idx:
        logger.warning("No matching samples for attention plot.")
        return None

    n = len(selected_idx)
    fig, axes = plt.subplots(n, 1, figsize=(10, 2.5 * n), sharex=True)
    if n == 1:
        axes = [axes]

    for ax, idx in zip(axes, selected_idx):
        weights = attn_weights[idx]  # (T,)
        cls = y_true[idx]
        color = PALETTE[cls % len(PALETTE)]
        ax.bar(time_steps, weights, color=color, alpha=0.8, width=0.7)
        ax.set_ylabel("Attention\nWeight", fontsize=8)
        ax.set_title(
            f"Sample {idx}  |  True: {class_names[cls]}  "
            f"|  Pred: {class_names[y_pred[idx]]}",
            fontsize=9,
        )
        ax.set_ylim(0, max(weights.max() * 1.2, 0.3))
        ax.grid(axis="y", alpha=0.3)
        # Mark peak
        peak = weights.argmax()
        ax.annotate(
            f"Day {peak+1}",
            xy=(peak + 1, weights[peak]),
            xytext=(peak + 1, weights[peak] * 1.08),
            ha="center", fontsize=7,
            arrowprops=dict(arrowstyle="-", color="gray"),
        )

    axes[-1].set_xlabel("Time Step (days before prediction)", fontsize=10)
    fig.suptitle("Temporal Attention Weights by Sample", fontsize=12, fontweight="bold")
    plt.tight_layout()
    _save_fig(fig, Path(save_dir) / "attention_weights_samples.png")
    return fig


def plot_attention_by_class(
    attn_weights: np.ndarray,
    y_true: np.ndarray,
    class_names: Optional[List[str]] = None,
    save_dir: str | Path = FIGDIR,
) -> plt.Figure:
    """Average temporal attention profile per class."""
    if class_names is None:
        class_names = DROUGHT_SHORT_NAMES

    T = attn_weights.shape[1]
    time_steps = np.arange(1, T + 1)
    num_classes = len(class_names)

    fig, ax = plt.subplots(figsize=(11, 5))
    for cls in range(num_classes):
        mask = y_true == cls
        if mask.sum() == 0:
            continue
        mean_attn = attn_weights[mask].mean(axis=0)
        ax.plot(
            time_steps, mean_attn,
            label=class_names[cls],
            color=PALETTE[cls % len(PALETTE)],
            linewidth=2, marker="o", markersize=4,
        )

    ax.set_xlabel("Time Step (days before prediction)", fontsize=11)
    ax.set_ylabel("Mean Attention Weight", fontsize=11)
    ax.set_title("Average Temporal Attention Profile by Stress Class", fontsize=12, fontweight="bold")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    _save_fig(fig, Path(save_dir) / "attention_by_class.png")
    return fig


# ---------------------------------------------------------------------------
# SHAP visualization
# ---------------------------------------------------------------------------

def plot_shap_summary(
    shap_values: list,
    X_explain: np.ndarray,
    feature_names: List[str],
    class_names: Optional[List[str]] = None,
    max_display: int = 15,
    save_dir: str | Path = FIGDIR,
) -> None:
    """
    Plot SHAP summary (beeswarm) for each class.
    Uses the shap library's own plotting API.
    """
    try:
        import shap
        import matplotlib
        matplotlib.use("Agg")
    except ImportError:
        logger.error("shap not installed.")
        return

    if class_names is None:
        class_names = DROUGHT_SHORT_NAMES[:len(shap_values)]

    save_dir = Path(save_dir)
    ensure_dirs(save_dir)

    # Flatten time dimension for summary: (N, T*F)
    n_samples = X_explain.shape[0]
    X_flat = X_explain.reshape(n_samples, -1)

    for cls_idx, cls_name in enumerate(class_names):
        sv_flat = shap_values[cls_idx].reshape(n_samples, -1)  # (N, T*F)

        # Create extended feature names: feat_t1, feat_t2, ...
        T = X_explain.shape[1]
        ext_names = [f"{f}_t{t+1}" for t in range(T) for f in feature_names]

        # Select top features by mean abs SHAP
        imp = np.abs(sv_flat).mean(axis=0)
        top_idx = np.argsort(imp)[::-1][:max_display]
        sv_top = sv_flat[:, top_idx]
        X_top = X_flat[:, top_idx]
        names_top = [ext_names[i] for i in top_idx]

        fig, ax = plt.subplots(figsize=(10, max(5, max_display * 0.4)))
        shap.summary_plot(
            sv_top, X_top,
            feature_names=names_top,
            show=False,
            plot_type="dot",
            max_display=max_display,
        )
        plt.title(f"SHAP Feature Importance — {cls_name}", fontsize=11, fontweight="bold")
        plt.tight_layout()
        fname = save_dir / f"shap_summary_class_{cls_idx}.png"
        plt.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"SHAP summary saved: {fname}")


def plot_shap_bar_global(
    shap_values: list,
    feature_names: List[str],
    class_names: Optional[List[str]] = None,
    top_k: int = 15,
    save_dir: str | Path = FIGDIR,
) -> plt.Figure:
    """
    Horizontal bar chart of global SHAP feature importance
    (mean |SHAP| across all classes and time steps).
    """
    if class_names is None:
        class_names = DROUGHT_SHORT_NAMES[:len(shap_values)]

    # Sum |SHAP| over classes, average over samples and time steps
    combined = np.sum([np.abs(sv).mean(axis=(0, 1)) for sv in shap_values], axis=0)  # (F,)
    top_idx = np.argsort(combined)[::-1][:top_k]
    top_feats = [feature_names[i] for i in top_idx]
    top_vals = combined[top_idx]

    fig, ax = plt.subplots(figsize=(9, max(5, top_k * 0.45)))
    bars = ax.barh(top_feats[::-1], top_vals[::-1], color="#5C85D6", edgecolor="white")
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=8)
    ax.set_xlabel("Mean |SHAP| Value (all classes, all time steps)", fontsize=10)
    ax.set_title("Global Feature Importance (SHAP)", fontsize=12, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    _save_fig(fig, Path(save_dir) / "shap_global_importance.png")
    return fig


# ---------------------------------------------------------------------------
# Target distribution
# ---------------------------------------------------------------------------

def plot_class_distribution(
    y: np.ndarray,
    class_names: Optional[List[str]] = None,
    split_name: str = "Dataset",
    save_dir: str | Path = FIGDIR,
) -> plt.Figure:
    """Bar chart of class label distribution."""
    if class_names is None:
        class_names = DROUGHT_SHORT_NAMES

    num_classes = len(class_names)
    counts = np.bincount(y, minlength=num_classes)

    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.bar(class_names, counts, color=PALETTE[:num_classes], edgecolor="white")
    ax.bar_label(bars, fmt="%d", padding=3, fontsize=9)
    ax.set_xlabel("Drought Class", fontsize=11)
    ax.set_ylabel("Number of Sequences", fontsize=11)
    ax.set_title(f"Class Distribution — {split_name}", fontsize=12, fontweight="bold")
    plt.xticks(rotation=20, ha="right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    _save_fig(fig, Path(save_dir) / f"class_distribution_{split_name.lower().replace(' ', '_')}.png")
    return fig
