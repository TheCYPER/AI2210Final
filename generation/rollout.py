"""Autoregressive event rollouts from real prefixes (sampling, not greedy)."""

from typing import Optional

import numpy as np

from modeling.base_model import BaseModel


def _adjust(proba: np.ndarray, temperature: float, top_k: Optional[int]) -> np.ndarray:
    """Apply temperature and optional top-k truncation, then renormalise."""
    if temperature <= 0:
        raise ValueError("temperature must be > 0 (greedy decoding is not allowed here)")
    logp = np.log(np.clip(proba, 1e-12, 1.0)) / temperature
    if top_k is not None and top_k < proba.shape[1]:
        cutoff = np.sort(logp, axis=1)[:, -top_k][:, None]
        logp = np.where(logp >= cutoff, logp, -np.inf)
    logp -= logp.max(axis=1, keepdims=True)
    p = np.exp(logp)
    return p / p.sum(axis=1, keepdims=True)


def _sample_rows(p: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    cumulative = np.cumsum(p, axis=1)
    draws = rng.random((len(p), 1)) * cumulative[:, -1:]
    return np.minimum((cumulative < draws).sum(axis=1), p.shape[1] - 1)


def sample_continuations(
    model: BaseModel,
    prefixes: np.ndarray,
    samples_per_prefix: int,
    horizon: int,
    rng: np.random.Generator,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
) -> np.ndarray:
    """Return generated events of shape (n_prefixes, samples_per_prefix, horizon).

    `prefixes` is an (n, P) int array of vocab ids (equal-length real prefixes).
    """
    if not model.can_generate(model.params):
        raise ValueError(f"{type(model).__name__} does not support event-only generation")
    histories = np.repeat(np.asarray(prefixes, dtype=np.int64), samples_per_prefix, axis=0)
    generated = np.empty((len(histories), horizon), dtype=np.int64)
    for step in range(horizon):
        proba = _adjust(model.next_event_proba(histories), temperature, top_k)
        nxt = _sample_rows(proba, rng)
        generated[:, step] = nxt
        histories = np.concatenate([histories, nxt[:, None]], axis=1)
    return generated.reshape(len(prefixes), samples_per_prefix, horizon)
