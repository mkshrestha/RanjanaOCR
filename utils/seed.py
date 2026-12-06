"""Shared deterministic random-seeding utilities."""

from __future__ import annotations

import random

import numpy as np


def set_seed(seed: int, deterministic_torch: bool = False) -> None:
    """Seed Python, NumPy, and (when installed) PyTorch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except (AttributeError, TypeError):
            pass
