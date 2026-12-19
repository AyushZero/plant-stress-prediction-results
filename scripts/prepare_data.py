"""
scripts/prepare_data.py — Download and preprocess the dataset.

Usage:
    python scripts/prepare_data.py --config configs/full.yaml
    python scripts/prepare_data.py --config configs/lite.yaml --download
"""

import argparse
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from plant_stress.utils import load_config, set_seed, get_logger
from plant_stress.data_download import download_dataset, expected_files_present
from plant_stress.data_inspection import load_all_splits, full_inspection_report
from plant_stress.preprocessing import PreprocessingPipeline
from plant_stress.sequence_generation import build_sequences_for_split
from plant_stress.utils import ensure_dirs

import numpy as np

logger = get_logger("prepare_data")


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare plant stress prediction data")
    parser.add_argument("--config", default="configs/full.yaml", help="Config file path")
    parser.add_argument("--download", action="store_true", help="Download dataset from Kaggle")
    parser.add_argument("--inspect-only", action="store_true", help="Only run inspection, skip preprocessing")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["experiment"]["seed"])

    raw_dir = Path(cfg["dataset"]["raw_dir"])
    proc_dir = Path(cfg["dataset"]["processed_dir"])
    ensure_dirs(raw_dir, proc_dir)

    # ── Download ──────────────────────────────────────────────────────────
    if args.download:
        download_dataset(raw_dir)
    elif not expected_files_present(raw_dir):
        logger.warning("Dataset files not found. Re-run with --download flag.")
        return

    # ── Inspection ────────────────────────────────────────────────────────
    n_counties = cfg["dataset"].get("train_counties")
    report = full_inspection_report(
        raw_dir,
        n_counties=n_counties,
        save_path=proc_dir / "inspection_report.json",
    )

    if args.inspect_only:
        logger.info("Inspection-only mode. Exiting.")
        return

    # ── Load splits ───────────────────────────────────────────────────────
    logger.info("Loading raw splits...")
    from plant_stress.data_inspection import load_all_splits
    train_df, val_df, test_df, soil_df = load_all_splits(raw_dir, n_counties)

    # ── Preprocessing ─────────────────────────────────────────────────────
    logger.info("Running preprocessing pipeline...")
    pipeline = PreprocessingPipeline(cfg)
    train_proc = pipeline.fit_transform(train_df, soil_df)
    val_proc   = pipeline.transform(val_df, soil_df)
    test_proc  = pipeline.transform(test_df, soil_df)

    # Save pipeline
    pipeline.save(proc_dir / "pipeline.pkl")

    feat_cols = pipeline.all_feature_cols
    logger.info(f"Feature columns ({len(feat_cols)}): {feat_cols}")

    # Save feature column names
    import json
    with open(proc_dir / "feature_cols.json", "w") as f:
        json.dump(feat_cols, f, indent=2)

    # ── Sequence generation ───────────────────────────────────────────────
    logger.info("Generating sequences...")
    X_train, y_train, fips_train = build_sequences_for_split(train_proc, feat_cols, cfg)
    X_val,   y_val,   fips_val   = build_sequences_for_split(val_proc,   feat_cols, cfg)
    X_test,  y_test,  fips_test  = build_sequences_for_split(test_proc,  feat_cols, cfg)

    # ── Save ──────────────────────────────────────────────────────────────
    logger.info("Saving processed sequences...")
    np.save(proc_dir / "X_train.npy", X_train)
    np.save(proc_dir / "y_train.npy", y_train)
    np.save(proc_dir / "X_val.npy",   X_val)
    np.save(proc_dir / "y_val.npy",   y_val)
    np.save(proc_dir / "X_test.npy",  X_test)
    np.save(proc_dir / "y_test.npy",  y_test)

    logger.info(
        f"\nData preparation complete.\n"
        f"  Train : {X_train.shape}  labels={np.unique(y_train).tolist()}\n"
        f"  Val   : {X_val.shape}\n"
        f"  Test  : {X_test.shape}\n"
        f"Saved to: {proc_dir}"
    )


if __name__ == "__main__":
    main()
