"""Mixture weights for blending probability forecasts.

A blend is a weighted average of the members' class probabilities:
p(c | x) = sum_k w_k * p_k(c | x), with w_k >= 0 and sum_k w_k = 1.
Its log loss is convex in w, so the best weights on a labelled set are found
by EM for a mixture with fixed components: no learning rate and no grid, and
every optimum has the same log loss (the weights themselves are only unique
when no two members predict identically).
"""

import logging
from typing import Sequence, Tuple

import numpy as np

from data_loading import kfold_splits
from utils.metrics import normalize_proba

logger = logging.getLogger("ensembling.weights")


def _stack(probas: Sequence[np.ndarray]) -> np.ndarray:
    """Members as one (n_members, n_samples, n_classes) array of normalised probabilities."""
    members = [normalize_proba(p) for p in probas]
    if not members:
        raise ValueError("A blend needs at least one member")
    for p in members[1:]:
        if p.shape != members[0].shape:
            raise ValueError(f"Members disagree on shape: {members[0].shape} vs {p.shape}")
    return np.stack(members)


def _labels(y: np.ndarray, stack: np.ndarray) -> np.ndarray:
    labels = np.asarray(y, dtype=np.int64)
    if labels.shape != (stack.shape[1],):
        raise ValueError(f"Expected {stack.shape[1]} labels, got shape {labels.shape}")
    if len(labels) == 0 or labels.min() < 0 or labels.max() >= stack.shape[2]:
        raise ValueError("Labels are empty or outside the members' class range")
    return labels


def fit_mixture_weights(
    probas: Sequence[np.ndarray], y: np.ndarray, max_iter: int = 2000, tol: float = 1e-10
) -> np.ndarray:
    """Weights that minimise the blend's log loss on (probas, y); shape (n_members,).

    Only the probability each member gave the true class matters. Each EM step
    reassigns every sample to the members in proportion to how well they
    predicted it, then sets each weight to the member's average share.
    """
    stack = _stack(probas)
    labels = _labels(y, stack)
    true_p = stack[:, np.arange(len(labels)), labels].T  # (n_samples, n_members)
    weights = np.full(stack.shape[0], 1.0 / stack.shape[0])
    for _ in range(max_iter):
        share = weights * true_p / (true_p @ weights)[:, None]
        updated = share.mean(axis=0)
        step = float(np.abs(updated - weights).max())
        weights = updated
        if step < tol:
            break
    else:
        logger.warning("Mixture weights did not converge in %d iterations (last step %.1e)", max_iter, step)
    return weights / weights.sum()


def blend(probas: Sequence[np.ndarray], weights: Sequence[float]) -> np.ndarray:
    """Weighted average of member probabilities; shape (n_samples, n_classes)."""
    stack = _stack(probas)
    w = np.asarray(weights, dtype=np.float64)
    if w.shape != (stack.shape[0],) or np.any(w < 0) or not np.isclose(w.sum(), 1.0, atol=1e-6):
        raise ValueError(
            f"Blend weights must be non-negative, sum to 1 and give one entry per member ({stack.shape[0]}); "
            f"got {w.tolist()}"
        )
    return np.tensordot(w / w.sum(), stack, axes=1)


def crossfit_blend(
    probas: Sequence[np.ndarray], y: np.ndarray, groups: np.ndarray, n_folds: int, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Blend every sample with weights fitted on the other groups (sequences).

    Returns the blended probabilities, shape (n_samples, n_classes), and the
    weights of each fold, shape (n_folds, n_members). Scoring the first gives a
    blend score that was not picked on the samples it is measured on.
    """
    stack = _stack(probas)
    labels = _labels(y, stack)
    group_ids = np.asarray(groups)
    if group_ids.shape != labels.shape:
        raise ValueError(f"Expected one group per sample, got shape {group_ids.shape}")
    positions, pieces, fold_weights = [], [], []
    for _, held_out in kfold_splits(group_ids, n_folds, seed):
        mask = np.isin(group_ids, held_out)
        weights = fit_mixture_weights(stack[:, ~mask], labels[~mask])
        positions.append(np.flatnonzero(mask))
        pieces.append(blend(stack[:, mask], weights))
        fold_weights.append(weights)
    order = np.argsort(np.concatenate(positions))
    return np.concatenate(pieces)[order], np.stack(fold_weights)
