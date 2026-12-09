"""Plug-in information measures (in nats) on integer-coded columns.

`mi_report` answers one question used all over the detailed EDA: once the
current event is known, how much could one more column lower the log loss of
the next event at best? That is the conditional mutual information
I(next; column | current) = H(next | current) - H(next | current, column).

Counting estimates of it are biased upwards (a column of pure noise still gets
a small positive value), so every estimate is reported next to the same
quantity computed after shuffling the column, and `net` is their difference.
The column is shuffled only among rows that share the conditioning value: that
keeps its link to the conditioning variable (and with it the number of occupied
cells, which drives the bias) and removes only what it says about the target.
"""

from typing import Dict

import numpy as np
import pandas as pd


def entropy(counts: np.ndarray) -> float:
    """Entropy of a count vector."""
    counts = np.asarray(counts, dtype=np.float64)
    total = counts.sum()
    if total <= 0:
        return 0.0
    p = counts[counts > 0] / total
    return float(max(-(p * np.log(p)).sum(), 0.0))


def conditional_entropy(y: np.ndarray, x: np.ndarray, n_y: int) -> float:
    """H(Y | X) for integer codes y in [0, n_y) and x >= 0."""
    n_x = int(x.max()) + 1
    table = np.bincount(x * n_y + y, minlength=n_x * n_y).reshape(n_x, n_y).astype(np.float64)
    weights = table.sum(axis=1)
    total = weights.sum()
    return float(sum(w / total * entropy(row) for row, w in zip(table, weights) if w > 0))


def conditional_mi(y: np.ndarray, x: np.ndarray, z: np.ndarray, n_y: int) -> float:
    """I(Y; X | Z) = H(Y | Z) - H(Y | Z, X)."""
    n_x = int(x.max()) + 1
    return conditional_entropy(y, z, n_y) - conditional_entropy(y, z * n_x + x, n_y)


def permute_within(x: np.ndarray, groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A copy of x shuffled among the rows that share the same `groups` value."""
    in_place = np.argsort(groups, kind="stable")  # rows of each group, original order
    scrambled = np.lexsort((rng.random(len(x)), groups))  # rows of each group, random order
    out = np.empty_like(x)
    out[in_place] = x[scrambled]
    return out


def mi_report(y: np.ndarray, x: np.ndarray, z: np.ndarray, n_y: int, seed: int, reps: int = 3) -> Dict[str, float]:
    """Estimate, within-stratum shuffled baseline and their difference for I(Y; X | Z)."""
    rng = np.random.default_rng(seed)
    estimate = conditional_mi(y, x, z, n_y)
    shuffled = float(np.mean([conditional_mi(y, permute_within(x, z, rng), z, n_y) for _ in range(reps)]))
    return {"estimate": round(estimate, 5), "shuffled": round(shuffled, 5), "net": round(estimate - shuffled, 5)}


def codes(values) -> np.ndarray:
    """Integer codes 0..K-1 for any column; missing values get their own code."""
    raw = pd.Categorical(values).codes.astype(np.int64)
    return np.where(raw < 0, raw.max() + 1, raw)


def quantile_bins(values: np.ndarray, n_bins: int) -> np.ndarray:
    """Equal-count bin of each value (0..n_bins-1); missing values land in bin n_bins."""
    values = np.asarray(values, dtype=np.float64)
    out = np.full(len(values), n_bins, dtype=np.int64)
    known = ~np.isnan(values)
    if known.any():
        edges = np.quantile(values[known], np.linspace(0, 1, n_bins + 1)[1:-1])
        out[known] = np.searchsorted(edges, values[known], side="right")
    return out


def discretise(values: np.ndarray, n_bins: int) -> np.ndarray:
    """Codes for a numeric column: its own values if there are few, quantile bins otherwise."""
    values = np.asarray(values, dtype=np.float64)
    known = values[~np.isnan(values)]
    if len(np.unique(known)) <= n_bins:
        return codes(values)
    return quantile_bins(values, n_bins)
