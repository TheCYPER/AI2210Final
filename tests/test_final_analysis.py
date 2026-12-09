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


def test_subset_average_scores_cover_every_subset_and_find_the_best():
    y, true_p, sharp = _overconfident(600)
    uniform = np.full_like(true_p, 1.0 / true_p.shape[1])
    probas = {"good": true_p, "sharp": sharp, "flat": uniform}
    rows = fa.subset_average_scores(y, probas)
    assert [r["k"] for r in rows] == [1, 2, 3] and [r["n_subsets"] for r in rows] == [3, 3, 1]
    assert rows[0]["best_members"] == ["good"] and rows[0]["best"] == pytest.approx(fa.nll(y, true_p).mean())
    assert rows[-1]["spread"] == 0.0
    assert all(r["best"] <= r["mean"] for r in rows)


def test_nested_blend_scores_use_the_first_k_members():
    y, true_p, sharp = _overconfident(600)
    uniform = np.full_like(true_p, 1.0 / true_p.shape[1])
    groups = np.arange(len(y)) // 6
    rows = fa.nested_blend_scores(y, {"good": true_p, "flat": uniform, "sharp": sharp}, groups, [1, 3], n_folds=3, seed=0)
    assert rows[0]["members"] == ["good"] and rows[1]["members"] == ["good", "flat", "sharp"]
    assert rows[0]["crossfit_weighted"] == pytest.approx(rows[0]["equal_average"])
    assert rows[1]["crossfit_weighted"] < rows[1]["equal_average"]  # weights learn to ignore the flat member
