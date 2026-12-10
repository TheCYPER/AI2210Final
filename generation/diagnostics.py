"""
Quantitative diagnostics comparing generated and real event continuations.

Covers the three required aspects of the project brief:
  marginal behaviour  -> event-frequency Jensen–Shannon divergence
  sequential structure -> bigram / trigram JSD (sensitive to ordering)
  diversity/memorization -> distinct-n, duplicate rate, nearest-neighbour
                            n-gram Jaccard similarity to training windows
"""

from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import sparse


def jensen_shannon(p: np.ndarray, q: np.ndarray) -> float:
    """JSD in bits (0 = identical, 1 = disjoint support)."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    if p.sum() <= 0 or q.sum() <= 0:
        raise ValueError("JSD needs two non-empty distributions")
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)

    def _kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)


def ngram_counts(seqs: Iterable[Sequence[int]], n: int) -> Counter:
    counts: Counter = Counter()
    for s in seqs:
        s = tuple(int(x) for x in s)
        counts.update(s[i : i + n] for i in range(len(s) - n + 1))
    return counts


def ngram_jsd(real: Iterable[Sequence[int]], generated: Iterable[Sequence[int]], n: int) -> float:
    a, b = ngram_counts(real, n), ngram_counts(generated, n)
    keys = sorted(set(a) | set(b))
    return jensen_shannon(np.array([a[k] for k in keys]), np.array([b[k] for k in keys]))


def marginal_jsd(real: np.ndarray, generated: np.ndarray, n_classes: int) -> float:
    return jensen_shannon(
        np.bincount(np.ravel(real), minlength=n_classes), np.bincount(np.ravel(generated), minlength=n_classes)
    )


def distinct_n(seqs: Iterable[Sequence[int]], n: int) -> float:
    """Unique n-grams / total n-grams across all sequences."""
    counts = ngram_counts(seqs, n)
    total = sum(counts.values())
    return len(counts) / total if total else 0.0


def duplicate_rate(continuations: np.ndarray) -> float:
    """Share of samples that repeat another sample from the same prefix.

    `continuations` has shape (n_prefixes, samples_per_prefix, horizon).
    """
    n_prefix, n_samples, _ = continuations.shape
    dups = [n_samples - len({tuple(s) for s in group}) for group in continuations]
    return float(np.sum(dups) / (n_prefix * n_samples))


def _ngram_matrix(seqs: Sequence[Sequence[int]], n: int, vocab: Dict[tuple, int]) -> Tuple[List[int], List[int]]:
    """(row, column) coordinates of a binary sequence x n-gram matrix."""
    rows: List[int] = []
    cols: List[int] = []
    for i, s in enumerate(seqs):
        grams = {tuple(int(x) for x in s[j : j + n]) for j in range(len(s) - n + 1)}
        for g in grams:
            cols.append(vocab.setdefault(g, len(vocab)))
            rows.append(i)
    return rows, cols


def nearest_neighbour_jaccard(
    generated: Sequence[Sequence[int]], reference: Sequence[Sequence[int]], n: int
) -> float:
    """Mean over generated sequences of the max n-gram-set Jaccard to any reference.

    High values (close to 1) indicate copying of training patterns.
    """
    vocab: Dict[tuple, int] = {}
    g_rows, g_cols = _ngram_matrix(generated, n, vocab)
    r_rows, r_cols = _ngram_matrix(reference, n, vocab)
    shape_g, shape_r = (len(generated), len(vocab)), (len(reference), len(vocab))
    G = sparse.csr_matrix((np.ones(len(g_rows)), (g_rows, g_cols)), shape=shape_g)
    R = sparse.csr_matrix((np.ones(len(r_rows)), (r_rows, r_cols)), shape=shape_r)
    inter = (G @ R.T).toarray()
    size_g = np.asarray(G.sum(axis=1))
    size_r = np.asarray(R.sum(axis=1)).T
    union = size_g + size_r - inter
    jac = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    return float(jac.max(axis=1).mean())


def blockwise_marginal_jsd(
    real: np.ndarray, generated: np.ndarray, n_classes: int, n_blocks: int = 3
) -> Dict[str, float]:
    """Marginal JSD on consecutive blocks of the horizon (early / middle / late steps).

    A generator that drifts away from real behaviour as it conditions on its own
    samples shows a JSD that grows with the block index: a longer-range check.
    """
    real, generated = np.asarray(real), np.asarray(generated)
    horizon = real.shape[1]
    edges = np.linspace(0, horizon, n_blocks + 1).astype(int)
    out: Dict[str, float] = {}
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        if hi > lo:
            out[f"marginal_jsd_steps_{lo + 1}_{hi}"] = marginal_jsd(real[:, lo:hi], generated[:, lo:hi], n_classes)
    return out


def summarize(
    real: np.ndarray,
    generated: np.ndarray,
    reference: np.ndarray,
    n_classes: int,
    ngram_orders: Sequence[int] = (2, 3),
    nn_ngram: int = 4,
    jsd_rows: Optional[int] = None,
    seed: int = 0,
) -> Dict[str, float]:
    """All diagnostics for one set of continuations against real ones.

    real: (n, H) held-out continuations; generated: (n, S, H) samples;
    reference: (m, H) training windows used for the memorization check.
    jsd_rows: JSD is biased upward for small samples, so when two summaries
    are compared, score both on the same number of generated rows.
    """
    flat = generated.reshape(-1, generated.shape[-1])
    jsd_set = flat
    if jsd_rows is not None and jsd_rows < len(flat):
        jsd_set = flat[np.random.default_rng(seed).choice(len(flat), size=jsd_rows, replace=False)]
    # distinct-n shrinks as the corpus grows, so compare equal-size sets:
    # one continuation per prefix, as many prefixes as there are real rows.
    size_matched = generated[: len(real), 0, :]
    out: Dict[str, float] = {"marginal_jsd": marginal_jsd(real, jsd_set, n_classes)}
    for n in ngram_orders:
        out[f"{n}gram_jsd"] = ngram_jsd(real, jsd_set, n)
        out[f"distinct_{n}"] = distinct_n(size_matched, n)
    out.update(blockwise_marginal_jsd(real, jsd_set, n_classes))
    out["duplicate_rate"] = duplicate_rate(generated)
    out[f"nn_{nn_ngram}gram_jaccard"] = nearest_neighbour_jaccard(flat, reference, nn_ngram)
    return out


# --- longer-range structure (scripts/generation_structure.py) ----------------


def lag_pair_jsd(real: np.ndarray, generated: np.ndarray, lag: int) -> float:
    """JSD between the distributions of (event at t, event at t + lag) pairs.

    Lag 1 is the bigram JSD; larger lags ask whether the generator keeps the
    real co-occurrence of events several steps apart, which an order-1 chain
    cannot do beyond what its transitions imply.
    """
    real, generated = np.asarray(real), np.asarray(generated)
    if lag < 1 or lag >= real.shape[1] or lag >= generated.shape[1]:
        raise ValueError(f"lag must be in [1, horizon), got {lag}")

    def pairs(x: np.ndarray) -> Counter:
        return Counter(zip(x[:, :-lag].ravel().tolist(), x[:, lag:].ravel().tolist()))

    a, b = pairs(real), pairs(generated)
    keys = sorted(set(a) | set(b))
    return jensen_shannon(np.array([a[k] for k in keys]), np.array([b[k] for k in keys]))


def run_lengths(seqs: np.ndarray) -> np.ndarray:
    """Lengths of maximal runs of one repeated event, pooled over sequences.

    Runs cut by the end of a sequence are counted as they are (both the real and
    the generated continuations have the same horizon, so the cut is the same).
    """
    out: List[int] = []
    for s in np.asarray(seqs):
        change = np.flatnonzero(np.diff(s) != 0)
        bounds = np.concatenate([[-1], change, [len(s) - 1]])
        out.extend(np.diff(bounds).tolist())
    return np.asarray(out, dtype=int)


def run_length_jsd(real: np.ndarray, generated: np.ndarray, max_len: int = 10) -> float:
    """JSD between run-length distributions (lengths above max_len pooled)."""
    def hist(x: np.ndarray) -> np.ndarray:
        return np.bincount(np.minimum(run_lengths(x), max_len), minlength=max_len + 1)[1:]

    return jensen_shannon(hist(real), hist(generated))


def prefix_affinity_gain(
    prefixes: np.ndarray, continuations: np.ndarray, n_classes: int, window: int = 64, n_blocks: int = 3
) -> Dict[str, float]:
    """How much more a continuation resembles its own prefix than other prefixes.

    Affinity is 1 − total-variation distance between the event shares of a
    prefix's last `window` rows and of one block of a continuation. The gain is
    the affinity to the continuation's own prefix minus its mean affinity to
    every other prefix. Subtracting the same continuation's affinity to other
    prefixes cancels properties of the generator as a whole (how bursty or how
    typical its samples are), so the gain measures conditioning only: 0 means
    the block has forgotten which system it continues. Real continuations of
    the same prefixes give the target; a generator that forgets its prefix
    falls below it in later blocks. Returns the mean gain per block and, under
    "<key>_se", its standard error over prefixes.

    prefixes: (n, L); continuations: (n, H) or (n, S, H), row i belongs to prefix i.
    """
    prefixes = np.asarray(prefixes)
    cont = np.asarray(continuations)
    if cont.ndim == 2:
        cont = cont[:, None, :]
    n = prefixes.shape[0]
    if cont.shape[0] != n or n < 2:
        raise ValueError("one prefix per continuation row (and at least 2) is required")

    def shares(x: np.ndarray) -> np.ndarray:  # (..., T) -> (..., C)
        counts = np.stack([(x == c).sum(axis=-1) for c in range(n_classes)], axis=-1)
        return counts / np.maximum(counts.sum(axis=-1, keepdims=True), 1)

    p = shares(prefixes[:, -window:])  # (n, C)
    edges = np.linspace(0, cont.shape[-1], n_blocks + 1).astype(int)
    out: Dict[str, float] = {}
    for lo, hi in zip(edges[:-1], edges[1:]):
        q = shares(cont[..., lo:hi])  # (n, S, C)
        # affinity[i, s, j]: block of continuation (i, s) against prefix j
        aff = 1.0 - 0.5 * np.abs(q[:, :, None, :] - p[None, None, :, :]).sum(axis=-1)
        own = aff[np.arange(n), :, np.arange(n)]  # (n, S)
        others = (aff.sum(axis=-1) - own) / (n - 1)
        gain = (own - others).mean(axis=1)  # per prefix
        key = f"affinity_gain_steps_{lo + 1}_{hi}"
        out[key] = float(gain.mean())
        out[key + "_se"] = float(gain.std(ddof=1) / np.sqrt(n))
    return out
