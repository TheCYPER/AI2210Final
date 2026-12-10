import numpy as np
import pytest

from generation.diagnostics import (
    lag_pair_jsd,
    prefix_affinity_gain,
    run_length_jsd,
    run_lengths,
    distinct_n,
    duplicate_rate,
    jensen_shannon,
    marginal_jsd,
    nearest_neighbour_jaccard,
    ngram_jsd,
    summarize,
)
from generation.rollout import sample_continuations
from modeling.logreg_model import LogRegModel
from modeling.prior_model import UniformModel


def test_jsd_bounds():
    assert jensen_shannon([1, 2, 3], [1, 2, 3]) == pytest.approx(0.0)
    assert jensen_shannon([1, 0], [0, 1]) == pytest.approx(1.0)


def test_ngram_jsd_is_order_sensitive_while_marginal_is_not():
    real = np.array([[0, 1, 0, 1, 0, 1]])
    shuffled = np.array([[0, 0, 0, 1, 1, 1]])
    assert marginal_jsd(real, shuffled, 2) == pytest.approx(0.0)
    assert ngram_jsd(real, shuffled, 2) > 0.1


def test_diversity_measures():
    assert distinct_n([[1, 1, 1, 1]], 2) == pytest.approx(1 / 3)
    gen = np.array([[[1, 2], [1, 2], [2, 1]]])
    assert duplicate_rate(gen) == pytest.approx(1 / 3)
    assert nearest_neighbour_jaccard([[1, 2, 3]], [[1, 2, 3], [4, 5, 6]], 2) == pytest.approx(1.0)


def test_rollout_shapes_and_values():
    model = UniformModel({}, n_classes=4).fit(None)
    rng = np.random.default_rng(0)
    out = sample_continuations(model, np.zeros((3, 5), dtype=int), 6, 7, rng)
    assert out.shape == (3, 6, 7)
    assert out.min() >= 0 and out.max() < 4
    summary = summarize(np.zeros((3, 7), dtype=int), out, np.zeros((4, 7), dtype=int), n_classes=4)
    assert {"marginal_jsd", "2gram_jsd", "duplicate_rate"} <= set(summary)


def test_rollout_rejects_greedy_and_non_generative_models():
    model = UniformModel({}, n_classes=3).fit(None)
    with pytest.raises(ValueError):
        sample_continuations(model, np.zeros((1, 2), dtype=int), 1, 1, np.random.default_rng(0), temperature=0)
    with pytest.raises(ValueError):
        sample_continuations(LogRegModel({}, 3), np.zeros((1, 2), dtype=int), 1, 1, np.random.default_rng(0))


def test_top_k_restricts_support():
    class _Fixed(UniformModel):
        def next_event_proba(self, history):
            return np.tile([0.5, 0.3, 0.2], (len(history), 1))

    model = _Fixed({}, n_classes=3).fit(None)
    out = sample_continuations(model, np.zeros((2, 1), dtype=int), 50, 3, np.random.default_rng(0), top_k=1)
    assert np.all(out == 0)


def test_blockwise_marginal_jsd_detects_late_drift():
    from generation.diagnostics import blockwise_marginal_jsd

    real = np.zeros((4, 9), dtype=int)
    drifting = real.copy()
    drifting[:, 6:] = 1  # only the last third differs
    out = blockwise_marginal_jsd(real, drifting, n_classes=2, n_blocks=3)
    assert list(out) == ["marginal_jsd_steps_1_3", "marginal_jsd_steps_4_6", "marginal_jsd_steps_7_9"]
    assert out["marginal_jsd_steps_1_3"] == pytest.approx(0.0)
    assert out["marginal_jsd_steps_7_9"] > 0.5


def test_lag_pair_jsd_sees_structure_beyond_bigrams():
    # Period-2 alternation vs. a sequence with the same bigrams at lag 1 but not at lag 2:
    # "0101..." vs "0110 0110 ..." have different lag-2 pairs.
    real = np.tile([0, 1], (20, 15))
    same = np.tile([0, 1], (20, 15))
    other = np.tile([0, 1, 1, 0], (20, 8))[:, :30]
    assert lag_pair_jsd(real, same, 2) == pytest.approx(0.0, abs=1e-12)
    assert lag_pair_jsd(real, other, 2) > 0.1
    with pytest.raises(ValueError):
        lag_pair_jsd(real, same, 30)


def test_run_lengths_and_run_length_jsd():
    assert run_lengths(np.array([[3, 3, 1, 1, 1, 2]])).tolist() == [2, 3, 1]
    bursty = np.repeat(np.arange(6) % 2, 5)[None, :].repeat(10, axis=0)  # runs of 5
    flicker = np.tile([0, 1], (10, 15))  # runs of 1
    assert run_length_jsd(bursty, bursty) == pytest.approx(0.0, abs=1e-12)
    assert run_length_jsd(bursty, flicker) > 0.9


def test_prefix_affinity_gain_rewards_conditioning_only():
    rng = np.random.default_rng(0)
    n, classes = 40, 6
    own = rng.integers(0, classes, size=n)  # each system has one dominant event
    prefixes = np.where(rng.random((n, 64)) < 0.8, own[:, None], rng.integers(0, classes, (n, 64)))
    keeps = np.where(rng.random((n, 3, 30)) < 0.8, own[:, None, None], rng.integers(0, classes, (n, 3, 30)))
    forgets = rng.integers(0, classes, (n, 3, 30))
    g_keep = prefix_affinity_gain(prefixes, keeps, classes)
    g_forget = prefix_affinity_gain(prefixes, forgets, classes)
    assert g_keep["affinity_gain_steps_1_10"] > 0.3
    assert abs(g_forget["affinity_gain_steps_21_30"]) < 3 * g_forget["affinity_gain_steps_21_30_se"] + 0.02
    # A (n, H) array is one continuation per prefix.
    assert set(prefix_affinity_gain(prefixes, keeps[:, 0], classes)) == set(g_keep)
