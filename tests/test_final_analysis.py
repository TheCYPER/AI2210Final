"""Helpers of analysis/final_analysis.py: temperature, context, intervals."""

import numpy as np
import pandas as pd
import pytest

from analysis import final_analysis as fa
from configs.config import ColumnConfig
from data_loading import annotate_positions


def _overconfident(n=4000, k=5, seed=0):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(n, k)) * 2.0
    true_p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = np.array([rng.choice(k, p=p) for p in true_p])
    sharp = fa.apply_temperature(true_p, 0.6)  # the "model" is too sure of itself
    return y, true_p, sharp


def test_temperature_one_is_identity():
    _, p, _ = _overconfident(200)
    assert np.allclose(fa.apply_temperature(p, 1.0), p)


def test_fitted_temperature_undoes_overconfidence():
    y, true_p, sharp = _overconfident()
    t = fa.fit_temperature(y, sharp)
    assert t == pytest.approx(1 / 0.6, rel=0.1)
    assert fa.nll(y, fa.apply_temperature(sharp, t)).mean() < fa.nll(y, sharp).mean()


def test_temperature_study_adopts_only_a_real_gain():
    y, true_p, sharp = _overconfident()
    groups = np.arange(len(y)) // 10
    assert fa.temperature_study(y, sharp, groups, 5, 0)["adopt"]
    assert not fa.temperature_study(y, true_p, groups, 5, 0)["adopt"]


def test_run_lengths_restart_at_sequence_boundaries():
    events = np.array(["A", "A", "B", "B", "B", "B", "B"])
    starts = np.array([1, 1, 1, 1, 1, 2, 2])
    assert fa.run_lengths(events, starts).tolist() == [1, 2, 1, 2, 3, 1, 2]


def test_cutoff_context_reads_the_cutoff_row():
    cols = ColumnConfig()
    frame = pd.DataFrame(
        {
            cols.sequence_id: ["s1"] * 4 + ["s2"] * 2,
            cols.event_index: [0, 1, 2, 3, 0, 1],
            cols.timestamp: [0.0, 1.0, 3.0, 3.5, 0.0, 2.0],
            cols.event: ["A", "B", "B", "C", "A", "A"],
        }
    )
    ctx = fa.cutoff_context(annotate_positions(frame, cols), np.array([2, 5]), cols)
    assert ctx["current_event"].tolist() == ["B", "A"]
    assert ctx["prefix_len"].tolist() == [3, 2]
    assert ctx["run_length"].tolist() == [2, 2]
    assert ctx["gap"].tolist() == [2.0, 2.0]


def test_bootstrap_interval_covers_the_mean():
    values = np.random.default_rng(1).normal(1.5, 0.5, size=900)
    lo, hi = fa.bootstrap_ci(values)
    assert lo < values.mean() < hi
    assert hi - lo == pytest.approx(2 * 1.96 * 0.5 / 30, rel=0.2)
