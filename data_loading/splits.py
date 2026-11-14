"""Grouped splits: a sequence_id never appears on both sides of a split."""

from typing import List, Sequence, Tuple

import numpy as np


def _shuffled_unique(sequence_ids: Sequence, seed: int) -> np.ndarray:
    unique = np.unique(np.asarray(sequence_ids))
    return np.random.default_rng(seed).permutation(unique)


def holdout_split(
    sequence_ids: Sequence, fraction: float, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (train_ids, val_ids) with ~`fraction` of sequences held out."""
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"holdout fraction must be in (0, 1), got {fraction}")
    ids = _shuffled_unique(sequence_ids, seed)
    n_val = max(1, int(round(len(ids) * fraction)))
    return np.sort(ids[n_val:]), np.sort(ids[:n_val])


def kfold_splits(
    sequence_ids: Sequence, n_folds: int, seed: int
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """K grouped folds; each sequence is validated exactly once."""
    ids = _shuffled_unique(sequence_ids, seed)
    if n_folds < 2 or n_folds > len(ids):
        raise ValueError(f"n_folds must be in [2, {len(ids)}], got {n_folds}")
    folds = np.array_split(ids, n_folds)
    return [
        (np.sort(np.concatenate([f for j, f in enumerate(folds) if j != i])), np.sort(val))
        for i, val in enumerate(folds)
    ]
