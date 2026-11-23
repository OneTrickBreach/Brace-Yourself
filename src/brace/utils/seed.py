"""Seeding. 6180 is the project-wide default (see configs/README.md)."""

from __future__ import annotations

import random

import numpy as np

DEFAULT_SEED = 6180


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Seed Python, NumPy and (if installed) PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
