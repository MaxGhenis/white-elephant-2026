"""Lightweight statistical helpers with zero external API dependencies (numpy only)."""

from __future__ import annotations

import numpy as np


def paired_bootstrap_ci(
    diffs: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Paired bootstrap mean and 95% percentile CI."""
    arr = np.asarray(diffs, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(arr.mean()), float(lo), float(hi)
