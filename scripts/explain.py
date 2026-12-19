"""
scripts/explain.py — Generate SHAP and temporal attention explanations.

Usage:
    python scripts/explain.py --config configs/full.yaml
    python scripts/explain.py --config configs/lite.yaml --bg-samples 50 --exp-samples 100
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import torch

from plant_stress.utils import load_config, set_seed, get_device, get_logger, ensure_dirs
from plant_stress.models import build_model
from plant_stress.training import load_best_checkpoint
from plant_stress.explainability import (
    compute_shap_values, extract_attention_weights,
    aggregate_shap_mean_abs, save_shap_results,
    shap_per_class_importance,
)
from plant_stress.visualization import (
    plot_shap_summary, plot_shap_bar_global,
    plot_attention_weights, plot_attention_by_class,
)
from plant_stress.sequence_generation import DroughtSequenceDataset
from torch.utils.data import DataLoader

logger = get_logger("explain")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/full.yaml")
    parser.add_argument("--model", default=None)
    parser.add_argument("--bg-samples", type=int, default=None)
    parser.add_argument("--exp-samples", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["experiment"]["seed"])
    device = get_device()

    xcfg = cfg["explainability"]
    n_bg  = args.bg_samples  or xcfg["shap_background_samples"]
    n_exp = args.exp_samples or xcfg["shap_explain_samples"]
    model_type = args.model or cfg["model"]["type"]

    proc_dir = Path(cfg["dataset"]["processed_dir"])
    fig_dir  = Path(xcfg["shap_output_dir"])
    ensure_dirs(fig_dir)

    # Load data
    X_train = np.load(proc_dir / "X_train.npy")
    X_test  = np.load(proc_dir / "X_test.npy")
    y_test  = np.load(proc_dir / "y_test.npy")

    import json
    with open(proc_dir / "feature_cols.json") as f:
        feature_names = json.load(f)

    # Load model
    import copy; model_cfg = copy.deepcopy(cfg)
    model_cfg["model"]["type"] = model_type
    model = build_model(model_cfg, input_size=X_train.shape[2])
    model = load_best_checkpoint(model, cfg["training"]["checkpoint_dir"], model_type, device)
    model = model.to(device)

    # Subsample for SHAP
    rng = np.random.default_rng(cfg["experiment"]["seed"])
    bg_idx  = rng.choice(len(X_train), size=min(n_bg,  len(X_train)),  replace=False)
    exp_idx = rng.choice(len(X_test),  size=min(n_exp, len(X_test)),   replace=False)

    X_bg  = X_train[bg_idx].astype(np.float32)
    X_exp = X_test[exp_idx].astype(np.float32)
    y_exp = y_test[exp_idx]

    # ── SHAP ─────────────────────────────────────────────────────────────
    logger.info("Computing SHAP values ...")
    shap_values = compute_shap_values(model, X_bg, X_exp, device)

    if shap_values is not None:
        save_shap_results(
            shap_values, feature_names,
            cfg["target"]["class_names"], fig_dir, prefix="shap"
        )
        plot_shap_bar_global(shap_values, feature_names,
                             cfg["target"]["class_names"], save_dir=fig_dir)
        plot_shap_summary(shap_values, X_exp, feature_names,
                          cfg["target"]["class_names"], save_dir=fig_dir)

        # Per-class importance JSON
        per_cls = shap_per_class_importance(shap_values, feature_names,
                                            cfg["target"]["class_names"])
        import json
        with open(fig_dir / "shap_per_class_importance.json", "w") as f:
            json.dump(per_cls, f, indent=2)
        logger.info("SHAP per-class importance saved.")
    else:
        logger.warning("SHAP computation failed. Skipping SHAP plots.")

    # ── Temporal Attention ────────────────────────────────────────────────
    logger.info("Extracting temporal attention weights ...")
    attn_weights = extract_attention_weights(model, X_exp, device)

    if attn_weights is not None:
        np.save(fig_dir / "attention_weights.npy", attn_weights)

        # Get predictions for exp samples
        test_ds = DroughtSequenceDataset(X_exp, y_exp)
        test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)
        from plant_stress.evaluation import predict as dl_predict
        preds_exp, _, _ = dl_predict(model, test_loader, device)

        plot_attention_weights(
            attn_weights, y_exp, preds_exp,
            feature_names=feature_names,
            n_samples=xcfg.get("attention_plot_samples", 5),
            class_names=cfg["target"]["class_names"],
            save_dir=fig_dir,
        )
        plot_attention_by_class(attn_weights, y_exp,
                                cfg["target"]["class_names"], save_dir=fig_dir)
        logger.info("Attention plots saved.")
    else:
        logger.warning("No attention weights available. Skipping attention plots.")

    logger.info("Explainability analysis complete.")


if __name__ == "__main__":
    main()
