"""
utils.py — Shared utilities: seeding, logging, config loading, directory setup.
"""

from __future__ import annotations

import logging
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def get_logger(name: str = "plant_stress", level: int = logging.INFO) -> logging.Logger:
    """Return a logger that writes to stdout with a standard format."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        fmt = logging.Formatter(
            "[%(asctime)s] %(levelname)s  %(name)s — %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


logger = get_logger()


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int = 42) -> None:
    """Fix random seeds for Python, NumPy, and PyTorch (CPU + CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    # Deterministic cuDNN (may slightly reduce speed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info(f"Global seed set to {seed}")


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(config_path: str | Path) -> Dict[str, Any]:
    """Load a YAML configuration file and return it as a nested dict."""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    logger.info(f"Config loaded from {config_path}")
    return cfg


# ---------------------------------------------------------------------------
# Directory helpers
# ---------------------------------------------------------------------------

def ensure_dirs(*dirs: str | Path) -> None:
    """Create directories if they do not already exist."""
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


def project_root() -> Path:
    """Return the project root directory (two levels above src/)."""
    return Path(__file__).resolve().parent.parent.parent


# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------

def get_device(prefer_gpu: bool = True) -> torch.device:
    """Return the best available device."""
    if prefer_gpu and torch.cuda.is_available():
        dev = torch.device("cuda")
        logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        dev = torch.device("cpu")
        logger.info("Using CPU")
    return dev


# ---------------------------------------------------------------------------
# Label helpers
# ---------------------------------------------------------------------------

DROUGHT_CLASS_NAMES = [
    "No Stress (None)",
    "Abnormally Dry (D0)",
    "Moderate Drought (D1)",
    "Severe Drought (D2)",
    "Extreme Drought (D3)",
    "Exceptional Drought (D4)",
]

DROUGHT_SHORT_NAMES = ["None", "D0", "D1", "D2", "D3", "D4"]


def class_label_to_name(label: int, short: bool = False) -> str:
    names = DROUGHT_SHORT_NAMES if short else DROUGHT_CLASS_NAMES
    return names[int(label)] if 0 <= int(label) < len(names) else f"Class {label}"
