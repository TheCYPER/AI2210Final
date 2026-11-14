import numpy as np
import pytest

from utils.metrics import compute_metrics, log_loss, normalize_proba, per_class_nll, top_k_accuracy


def test_uniform_log_loss_is_log_c():
    y = np.array([0, 1, 2, 3])
    assert log_loss(y, np.full((4, 14), 1 / 14)) == pytest.approx(np.log(14))


def test_perfect_prediction_is_near_zero():
    y = np.array([0, 2])
    p = np.eye(3)[y]
    assert log_loss(y, p) < 1e-10


def test_normalize_rows_sum_to_one():
    p = normalize_proba(np.array([[2.0, 2.0], [0.0, 1.0]]))
    assert np.allclose(p.sum(axis=1), 1.0)
    assert p.min() > 0


@pytest.mark.parametrize("bad", [np.array([[np.nan, 1.0]]), np.array([1.0, 2.0])])
def test_normalize_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        normalize_proba(bad)


def test_log_loss_rejects_out_of_range_labels():
    with pytest.raises(ValueError):
        log_loss(np.array([3]), np.full((1, 3), 1 / 3))


def test_topk_and_per_class():
    y = np.array([0, 1])
    p = np.array([[0.6, 0.3, 0.1], [0.5, 0.2, 0.3]])
    assert top_k_accuracy(y, p, k=1) == 0.5
    assert top_k_accuracy(y, p, k=3) == 1.0
    nll = per_class_nll(y, p, 3)
    assert np.isnan(nll[2]) and nll[0] == pytest.approx(-np.log(0.6))
    assert set(compute_metrics(y, p)) == {"log_loss", "accuracy", "top3_accuracy", "n_samples"}
