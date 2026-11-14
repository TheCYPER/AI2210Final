"""Evaluation metrics. The primary metric is multiclass log loss (lower is better)."""

from typing import Any, Dict

import numpy as np

EPS = 1e-15


def normalize_proba(proba: np.ndarray) -> np.ndarray:
    """Clip to [EPS, 1] and renormalize each row to sum to 1."""
    arr = np.asarray(proba, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"proba must be 2-D (n_samples, n_classes), got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("proba contains NaN or inf")
    clipped = np.clip(arr, EPS, 1.0)
    return clipped / clipped.sum(axis=1, keepdims=True)


def log_loss(y_true: np.ndarray, proba: np.ndarray) -> float:
    """Multiclass log loss with integer class ids in [0, n_classes)."""
    y = np.asarray(y_true, dtype=np.int64)
    p = normalize_proba(proba)
    if len(y) != len(p):
        raise ValueError(f"length mismatch: {len(y)} labels vs {len(p)} rows")
    if y.min(initial=0) < 0 or y.max(initial=0) >= p.shape[1]:
        raise ValueError("labels out of range for the probability matrix")
    return float(-np.mean(np.log(p[np.arange(len(y)), y])))


def top_k_accuracy(y_true: np.ndarray, proba: np.ndarray, k: int = 3) -> float:
    top = np.argsort(-np.asarray(proba), axis=1)[:, :k]
    return float(np.mean(np.any(top == np.asarray(y_true)[:, None], axis=1)))


def per_class_nll(y_true: np.ndarray, proba: np.ndarray, n_classes: int) -> np.ndarray:
    """Mean NLL of samples whose true class is c (NaN when the class is absent)."""
    y = np.asarray(y_true, dtype=np.int64)
    nll = -np.log(normalize_proba(proba)[np.arange(len(y)), y])
    out = np.full(n_classes, np.nan)
    for c in range(n_classes):
        mask = y == c
        if mask.any():
            out[c] = float(nll[mask].mean())
    return out


def compute_metrics(y_true: np.ndarray, proba: np.ndarray) -> Dict[str, Any]:
    """Headline metrics reported for every evaluation split."""
    pred = np.argmax(proba, axis=1)
    return {
        "log_loss": log_loss(y_true, proba),
        "accuracy": float(np.mean(pred == np.asarray(y_true))),
        "top3_accuracy": top_k_accuracy(y_true, proba, k=3),
        "n_samples": int(len(y_true)),
    }
