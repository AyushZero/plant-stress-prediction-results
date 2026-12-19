"""
scripts/evaluate.py — Load a trained model and evaluate on the test set.

Usage:
    python scripts/evaluate.py --config configs/full.yaml --model residual_bilstm_attention
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import torch

from plant_stress.utils import load_config, set_seed, get_device, get_logger, ensure_dirs
from plant_stress.models import build_model
from plant_stress.sequence_generation import build_dataloaders
from plant_stress.training import load_best_checkpoint
from plant_stress.evaluation import (
    predict, compute_metrics, save_metrics,
    save_predictions, print_metrics_summary,
)
from plant_stress.visualization import plot_confusion_matrix, plot_class_distribution

logger = get_logger("evaluate")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/full.yaml")
    parser.add_argument("--model", default=None,
                        help="Model type (default: from config)")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["experiment"]["seed"])
    device = get_device()

    model_type = args.model or cfg["model"]["type"]
    proc_dir = Path(cfg["dataset"]["processed_dir"])
    metrics_dir = Path("artifacts/metrics")
    ensure_dirs(metrics_dir)

    # Load data
    X_train = np.load(proc_dir / "X_train.npy")
    y_train = np.load(proc_dir / "y_train.npy")
    X_val   = np.load(proc_dir / "X_val.npy")
    y_val   = np.load(proc_dir / "y_val.npy")
    X_test  = np.load(proc_dir / "X_test.npy")
    y_test  = np.load(proc_dir / "y_test.npy")

    # Build model and load checkpoint
    import copy; model_cfg = copy.deepcopy(cfg)
    model_cfg["model"]["type"] = model_type
    model = build_model(model_cfg, input_size=X_train.shape[2])
    model = load_best_checkpoint(model, cfg["training"]["checkpoint_dir"], model_type, device)

    # Build loaders (only test loader needed)
    _, _, test_loader = build_dataloaders(
        X_train, y_train, X_val, y_val, X_test, y_test,
        batch_size=cfg["training"]["batch_size"] * 2,
    )

    # Predict
    preds, probs, targets = predict(model, test_loader, device)

    # Metrics
    metrics = compute_metrics(
        targets, preds,
        num_classes=cfg["target"]["num_classes"],
        class_names=cfg["target"]["class_names"],
    )
    print_metrics_summary(metrics, model_name=model_type)
    save_metrics(metrics, metrics_dir / f"metrics_{model_type}.json", model_type)
    save_predictions(targets, preds, probs,
                     metrics_dir / f"predictions_{model_type}.csv",
                     cfg["target"]["class_names"])

    # Plots
    cm = np.array(metrics["confusion_matrix"])
    plot_confusion_matrix(cm, cfg["target"]["class_names"], model_type)
    plot_class_distribution(targets, cfg["target"]["class_names"], f"Test ({model_type})")

    logger.info("Evaluation complete.")


if __name__ == "__main__":
    main()
