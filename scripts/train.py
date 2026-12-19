"""
scripts/train.py — Train one or all models.

Usage:
    # Train proposed model only:
    python scripts/train.py --config configs/full.yaml

    # Train all models (baselines + proposed):
    python scripts/train.py --config configs/full.yaml --all-models

    # Train a specific model:
    python scripts/train.py --config configs/full.yaml --model bilstm_attention
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import torch

from plant_stress.utils import load_config, set_seed, get_device, get_logger, ensure_dirs
from plant_stress.models import build_model, get_all_baseline_configs, MODEL_REGISTRY
from plant_stress.sequence_generation import build_dataloaders, compute_class_weights
from plant_stress.training import train_model, train_random_forest
from plant_stress.evaluation import compute_metrics, save_metrics, predict, predict_rf

logger = get_logger("train")


def parse_args():
    parser = argparse.ArgumentParser(description="Train plant stress prediction models")
    parser.add_argument("--config", default="configs/full.yaml")
    parser.add_argument("--all-models", action="store_true",
                        help="Train all baselines + proposed model")
    parser.add_argument("--model", default=None,
                        help="Model type to train (overrides config)")
    parser.add_argument("--skip-rf", action="store_true",
                        help="Skip Random Forest baseline (saves time)")
    return parser.parse_args()


def load_data(cfg):
    proc_dir = Path(cfg["dataset"]["processed_dir"])
    X_train = np.load(proc_dir / "X_train.npy")
    y_train = np.load(proc_dir / "y_train.npy")
    X_val   = np.load(proc_dir / "X_val.npy")
    y_val   = np.load(proc_dir / "y_val.npy")
    X_test  = np.load(proc_dir / "X_test.npy")
    y_test  = np.load(proc_dir / "y_test.npy")
    logger.info(f"Data loaded: train={X_train.shape}, val={X_val.shape}, test={X_test.shape}")
    return X_train, y_train, X_val, y_val, X_test, y_test


def train_dl_model(model_type, cfg, X_train, y_train, X_val, y_val,
                   X_test, y_test, device):
    """Train a single deep learning model and return its test metrics."""
    import copy
    model_cfg = copy.deepcopy(cfg)
    model_cfg["model"]["type"] = model_type

    input_size = X_train.shape[2]
    model = build_model(model_cfg, input_size)

    train_loader, val_loader, test_loader = build_dataloaders(
        X_train, y_train, X_val, y_val, X_test, y_test,
        batch_size=cfg["training"]["batch_size"],
    )

    class_weights = compute_class_weights(y_train, cfg["target"]["num_classes"])

    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=model_cfg,
        device=device,
        class_weights=class_weights,
        model_name=model_type,
    )

    # Load best checkpoint and evaluate on test
    from plant_stress.training import load_best_checkpoint
    model = load_best_checkpoint(model, cfg["training"]["checkpoint_dir"], model_type, device)

    preds, probs, targets = predict(model, test_loader, device)
    metrics = compute_metrics(
        targets, preds,
        num_classes=cfg["target"]["num_classes"],
        class_names=cfg["target"]["class_names"],
    )

    metrics_dir = Path("artifacts/metrics")
    ensure_dirs(metrics_dir)
    save_metrics(metrics, metrics_dir / f"metrics_{model_type}.json", model_type)

    # Save predictions
    from plant_stress.evaluation import save_predictions
    save_predictions(targets, preds, probs,
                     metrics_dir / f"predictions_{model_type}.csv",
                     cfg["target"]["class_names"])

    return metrics, history


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["experiment"]["seed"])
    device = get_device()

    X_train, y_train, X_val, y_val, X_test, y_test = load_data(cfg)

    all_results = {}

    # ── Random Forest ─────────────────────────────────────────────────────
    if not args.skip_rf:
        rf_model = train_random_forest(X_train, y_train, seed=cfg["experiment"]["seed"])
        rf_preds, rf_probs = predict_rf(rf_model, X_test)
        rf_metrics = compute_metrics(
            y_test, rf_preds,
            num_classes=cfg["target"]["num_classes"],
            class_names=cfg["target"]["class_names"],
        )
        metrics_dir = Path("artifacts/metrics")
        ensure_dirs(metrics_dir)
        save_metrics(rf_metrics, metrics_dir / "metrics_random_forest.json", "random_forest")
        all_results["Random Forest"] = rf_metrics

        # Save RF model
        import pickle
        model_dir = Path(cfg["training"]["checkpoint_dir"])
        ensure_dirs(model_dir)
        with open(model_dir / "random_forest.pkl", "wb") as f:
            pickle.dump(rf_model, f)
        logger.info("Random Forest saved.")

    # ── Deep Learning models ───────────────────────────────────────────────
    if args.all_models:
        model_types = list(MODEL_REGISTRY.keys())
    elif args.model:
        model_types = [args.model]
    else:
        model_types = [cfg["model"]["type"]]

    for model_type in model_types:
        logger.info(f"\n{'='*50}\nTraining: {model_type}\n{'='*50}")
        try:
            metrics, history = train_dl_model(
                model_type, cfg,
                X_train, y_train, X_val, y_val, X_test, y_test, device
            )
            all_results[model_type] = metrics

            # Plot training curves
            from plant_stress.visualization import plot_training_curves, plot_confusion_matrix
            import numpy as np
            plot_training_curves(history, model_type)
            cm = np.array(metrics["confusion_matrix"])
            plot_confusion_matrix(cm, cfg["target"]["class_names"], model_type)

        except Exception as exc:
            logger.error(f"Training {model_type} failed: {exc}")
            import traceback; traceback.print_exc()

    # ── Save comparison ───────────────────────────────────────────────────
    if all_results:
        from plant_stress.evaluation import build_comparison_table, save_comparison_table
        from plant_stress.visualization import plot_model_comparison
        table = build_comparison_table(all_results)
        metrics_dir = Path("artifacts/metrics")
        save_comparison_table(table, metrics_dir / "model_comparison.csv")
        plot_model_comparison(table)
        logger.info(f"\nModel Comparison:\n{table.to_string()}")

    logger.info("Training complete.")


if __name__ == "__main__":
    main()
