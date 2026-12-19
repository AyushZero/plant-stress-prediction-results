"""
training.py — Training loop, validation, checkpointing, and early stopping
for all models in the Plant Stress Prediction project.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

from .utils import get_logger, ensure_dirs

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Early Stopping
# ---------------------------------------------------------------------------

class EarlyStopping:
    """
    Monitor a validation metric and stop training when it stops improving.

    Parameters
    ----------
    patience  : epochs to wait after last improvement
    mode      : "max" (higher is better) or "min" (lower is better)
    min_delta : minimum change to qualify as improvement
    """

    def __init__(self, patience: int = 8, mode: str = "max", min_delta: float = 1e-4):
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.best_score: Optional[float] = None
        self.counter = 0
        self.best_epoch = 0

    def __call__(self, score: float, epoch: int) -> bool:
        """Return True if training should stop."""
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            return False

        if self.mode == "max":
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta

        if improved:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                logger.info(
                    f"Early stopping triggered at epoch {epoch}. "
                    f"Best epoch: {self.best_epoch} (score={self.best_score:.4f})"
                )
                return True
        return False


# ---------------------------------------------------------------------------
# One epoch
# ---------------------------------------------------------------------------

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    grad_clip: float = 1.0,
) -> Tuple[float, float]:
    """
    Run one training epoch.

    Returns
    -------
    avg_loss : mean cross-entropy loss over batches
    accuracy : fraction of correct predictions
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)

        optimizer.zero_grad()
        logits, _ = model(X_batch)
        loss = criterion(logits, y_batch)
        loss.backward()

        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

        total_loss += loss.item() * X_batch.size(0)
        preds = logits.argmax(dim=-1)
        correct += (preds == y_batch).sum().item()
        total += X_batch.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float]:
    """
    Evaluate on a dataloader.

    Returns
    -------
    avg_loss   : mean cross-entropy
    accuracy   : fraction correct
    macro_f1   : macro-averaged F1 score
    """
    model.eval()
    total_loss = 0.0
    all_preds, all_targets = [], []

    for X_batch, y_batch in loader:
        X_batch = X_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)

        logits, _ = model(X_batch)
        loss = criterion(logits, y_batch)

        total_loss += loss.item() * X_batch.size(0)
        preds = logits.argmax(dim=-1).cpu().numpy()
        all_preds.extend(preds)
        all_targets.extend(y_batch.cpu().numpy())

    n = len(all_targets)
    accuracy = sum(p == t for p, t in zip(all_preds, all_targets)) / n
    macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)

    return total_loss / n, accuracy, macro_f1


# ---------------------------------------------------------------------------
# Full training loop
# ---------------------------------------------------------------------------

def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: Dict,
    device: torch.device,
    class_weights: Optional[torch.Tensor] = None,
    model_name: str = "model",
) -> Dict:
    """
    Full training loop with early stopping, LR scheduling, and checkpointing.

    Parameters
    ----------
    model          : PyTorch model
    train_loader   : training DataLoader
    val_loader     : validation DataLoader
    cfg            : experiment config dict
    device         : torch device
    class_weights  : optional class weight tensor for cross-entropy
    model_name     : name prefix for checkpoint files

    Returns
    -------
    history : dict with training curves and best metrics
    """
    tcfg = cfg["training"]
    ensure_dirs(tcfg["checkpoint_dir"], tcfg["log_dir"])

    model = model.to(device)

    # Loss
    if class_weights is not None and tcfg.get("class_weighting", True):
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    else:
        criterion = nn.CrossEntropyLoss()

    # Optimizer
    optimizer = Adam(
        model.parameters(),
        lr=tcfg["learning_rate"],
        weight_decay=tcfg["weight_decay"],
    )

    # Scheduler
    sched_name = tcfg.get("scheduler", "none").lower()
    if sched_name == "cosine":
        scheduler = CosineAnnealingLR(optimizer, T_max=tcfg["epochs"], eta_min=1e-6)
    elif sched_name == "step":
        scheduler = StepLR(optimizer, step_size=10, gamma=0.5)
    else:
        scheduler = None

    # Early stopping
    es_metric = tcfg.get("early_stopping_metric", "val_macro_f1")
    mode = "min" if "loss" in es_metric else "max"
    early_stopper = EarlyStopping(patience=tcfg["early_stopping_patience"], mode=mode)

    checkpoint_path = Path(tcfg["checkpoint_dir"]) / f"{model_name}_best.pt"

    history = {
        "train_loss": [], "train_acc": [],
        "val_loss": [], "val_acc": [], "val_macro_f1": [],
        "lr": [],
        "best_val_macro_f1": 0.0,
        "best_epoch": 0,
        "epochs_trained": 0,
    }

    logger.info(f"Starting training: {model_name} | {tcfg['epochs']} epochs max")
    t0 = time.time()

    for epoch in range(1, tcfg["epochs"] + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device,
            grad_clip=tcfg.get("gradient_clip", 1.0)
        )
        val_loss, val_acc, val_f1 = evaluate_epoch(model, val_loader, criterion, device)

        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(round(train_loss, 5))
        history["train_acc"].append(round(train_acc, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["val_acc"].append(round(val_acc, 5))
        history["val_macro_f1"].append(round(val_f1, 5))
        history["lr"].append(current_lr)

        # Determine metric for early stopping
        monitor_val = val_f1 if "f1" in es_metric else val_loss

        # Save best checkpoint
        if val_f1 > history["best_val_macro_f1"]:
            history["best_val_macro_f1"] = round(val_f1, 5)
            history["best_epoch"] = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_macro_f1": val_f1,
                "val_acc": val_acc,
            }, checkpoint_path)

        if epoch % 5 == 0 or epoch == 1:
            elapsed = time.time() - t0
            logger.info(
                f"Epoch {epoch:>3}/{tcfg['epochs']} | "
                f"Train loss={train_loss:.4f} acc={train_acc:.3f} | "
                f"Val loss={val_loss:.4f} acc={val_acc:.3f} f1={val_f1:.3f} | "
                f"LR={current_lr:.2e} | {elapsed:.0f}s"
            )

        if scheduler:
            scheduler.step()

        history["epochs_trained"] = epoch

        if early_stopper(monitor_val, epoch):
            break

    total_time = time.time() - t0
    logger.info(
        f"Training complete: {history['epochs_trained']} epochs in {total_time:.1f}s | "
        f"Best val F1={history['best_val_macro_f1']:.4f} at epoch {history['best_epoch']}"
    )

    # Save history
    log_path = Path(tcfg["log_dir"]) / f"{model_name}_history.json"
    with open(log_path, "w") as f:
        json.dump(history, f, indent=2)

    return history


# ---------------------------------------------------------------------------
# Load best checkpoint
# ---------------------------------------------------------------------------

def load_best_checkpoint(
    model: nn.Module,
    checkpoint_dir: str | Path,
    model_name: str,
    device: torch.device,
) -> nn.Module:
    """Load the best saved checkpoint into the model."""
    path = Path(checkpoint_dir) / f"{model_name}_best.pt"
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    logger.info(
        f"Loaded checkpoint: {path} "
        f"(epoch={ckpt['epoch']}, val_f1={ckpt.get('val_macro_f1', '?'):.4f})"
    )
    return model


# ---------------------------------------------------------------------------
# Random Forest baseline
# ---------------------------------------------------------------------------

def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    class_weight: str = "balanced",
    n_estimators: int = 200,
    seed: int = 42,
):
    """
    Train a Random Forest on flattened sequences.
    X_train : (N, T, F) → flattened to (N, T*F)
    """
    from sklearn.ensemble import RandomForestClassifier
    logger.info("Training Random Forest baseline ...")
    X_flat = X_train.reshape(X_train.shape[0], -1)
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        class_weight=class_weight,
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(X_flat, y_train)
    logger.info("Random Forest training complete.")
    return clf
