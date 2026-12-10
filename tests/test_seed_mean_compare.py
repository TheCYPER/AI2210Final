"""scripts/seed_mean_compare.py: per-sample losses, sequence-grouped bootstrap."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "seed_mean_compare.py"


def load_script():
    spec = importlib.util.spec_from_file_location("seed_mean_compare", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_nll_reads_the_true_class_probability():
    script = load_script()
    proba = np.array([[0.5, 0.5], [0.25, 0.75]])
    assert script.nll(np.array([0, 1]), proba) == pytest.approx([np.log(2), -np.log(0.75)])


def test_grouped_bootstrap_of_a_constant_difference_is_that_constant():
    script = load_script()
    low, high = script.grouped_bootstrap_ci(np.full(10, 0.3), np.repeat([1, 2, 3, 4, 5], 2), n_boot=200, seed=0)
    assert low == pytest.approx(0.3) and high == pytest.approx(0.3)


def test_grouped_bootstrap_resamples_whole_sequences():
    script = load_script()
    # two sequences: one of 9 samples at 0, one of 1 sample at 1 -> the resampled means can only be 0, 0.1 or 1
    diff = np.array([0.0] * 9 + [1.0])
    groups = np.array([7] * 9 + [8])
    low, high = script.grouped_bootstrap_ci(diff, groups, n_boot=500, seed=0)
    assert low == pytest.approx(0.0) and high == pytest.approx(1.0)
