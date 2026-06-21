"""
training/common/utils.py — Shared utilities for LLM training and evaluation.
"""

import logging
import sys
from pathlib import Path
from typing import Any, Dict
from __future__ import annotations

import random


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    try:
        import numpy as np
    except ImportError:
        return
    np.random.seed(seed)

def load_yaml_config(path: str) -> Dict[str, Any]:
    """Load a YAML config file and return as a nested dict."""
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("pyyaml is required: pip install pyyaml") from exc

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with p.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        raise ValueError(f"Config file is empty: {path}")
    return cfg


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logger with a timestamped format to stdout."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
        force=True,
    )


def log_gpu_memory() -> None:
    """Log per-device GPU memory allocation when CUDA is available."""
    logger = logging.getLogger(__name__)
    try:
        import torch

        if not torch.cuda.is_available():
            logger.info("CUDA not available — running on CPU")
            return
        for i in range(torch.cuda.device_count()):
            alloc = torch.cuda.memory_allocated(i) / 1024 ** 3
            reserved = torch.cuda.memory_reserved(i) / 1024 ** 3
            total = torch.cuda.get_device_properties(i).total_memory / 1024 ** 3
            logger.info(
                "GPU %d (%s) — allocated %.2f GB / reserved %.2f GB / total %.2f GB",
                i,
                torch.cuda.get_device_name(i),
                alloc,
                reserved,
                total,
            )
    except ImportError:
        logger.warning("torch not installed — cannot report GPU memory")


def resolve_path(path: str, base: str = ".") -> Path:
    """Resolve a path relative to a base directory."""
    p = Path(path)
    if p.is_absolute():
        return p
    return (Path(base) / p).resolve()
