"""LightGBM on causal tabular features.

All LightGBM training happens in one spawned child (see tests/isolation.py);
the parent only checks the returned numbers, so it never loads LightGBM's
OpenMP runtime next to PyTorch's.
"""

import importlib.util

import numpy as np
import pytest

from isolation import run_isolated

pytestmark = pytest.mark.skipif(importlib.util.find_spec("lightgbm") is None, reason="lightgbm not installed")

FAST = {"learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 5, "n_estimators": 200, "early_stopping_rounds": 10}


def _lgbm_scenarios(events):
    """Runs in the child process; returns plain data for the parent to assert on."""
    import os
    import tempfile

    import joblib

    from configs.config import ColumnConfig, Config, FeatureConfig, SequenceConfig
    from data_loading import EventVocab, annotate_positions, holdout_split, make_next_event_samples
    from feature_engineering import FeatureContext, build_row_features
    from modeling import model_factory
    from modeling.lgbm_model import LGBMModel, _safe_names
    from representations import RepresentationContext, build_representation
    from utils.metrics import log_loss

    cols = ColumnConfig()
    vocab = EventVocab.from_events(events["event_type"])
    ctx = FeatureContext(cols, FeatureConfig(groups=("current", "lags")), vocab)
    frame, spec = build_row_features(annotate_positions(events, cols), ctx)
    train_ids, val_ids = holdout_split(frame["sequence_id"].unique(), 0.25, seed=0)
    train_s = make_next_event_samples(frame, vocab, cols, sequence_ids=train_ids)
    val_s = make_next_event_samples(frame, vocab, cols, sequence_ids=val_ids)
    rep = build_representation("tabular", RepresentationContext(spec, cols, vocab, SequenceConfig())).fit(train_s)
    train, val = rep.transform(train_s), rep.transform(val_s)

    stopped = LGBMModel(FAST, vocab.size).fit(train, val)
    proba = stopped.predict_proba(val)
    no_stop = LGBMModel({**FAST, "n_estimators": 15}, vocab.size).fit(train)
    try:
        LGBMModel(FAST, vocab.size).fit(type(train)(X=train.X, y=None))
        unlabelled_error = None
    except ValueError as exc:
        unlabelled_error = str(exc)
    default = model_factory(Config(), 14, model_type="lgbm")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "lgbm.joblib")
        joblib.dump(stopped, path)
        restored_proba = joblib.load(path).predict_proba(val)
    return {
        "restored_max_diff": float(abs(restored_proba - proba).max()),
        "safe_names": _safe_names(("x A-B", "x A_B", "ok"), 3),
        "n_classes": vocab.size,
        "proba_shape": proba.shape,
        "n_val": len(val),
        "row_sums": proba.sum(axis=1),
        "log_loss": log_loss(val.y, proba),
        "best_iteration": stopped.best_iteration_,
        "no_stop_iteration": no_stop.best_iteration_,
        "report": stopped.report(),
        "unlabelled_error": unlabelled_error,
        "default_flags": (type(default).__name__, default.uses_validation, default.input_kind),
    }


@pytest.fixture(scope="module")
def results():
    from conftest import make_events

    return run_isolated(_lgbm_scenarios, make_events())


def test_lgbm_learns_chain_and_early_stops(results):
    assert results["proba_shape"] == (results["n_val"], results["n_classes"])
    assert np.allclose(results["row_sums"], 1.0)
    assert results["log_loss"] < np.log(results["n_classes"]) - 0.5
    assert 1 <= results["best_iteration"] < FAST["n_estimators"]


def test_lgbm_without_stopping_set_uses_all_rounds(results):
    assert results["no_stop_iteration"] == 15


def test_lgbm_report_names_features(results):
    report = results["report"]
    assert report["best_iteration"] >= 1
    top = list(report["top_gain_features"])
    assert top and all(isinstance(name, str) for name in top)
    # Lagged / current events carry the chain's signal, so one should rank near the top.
    assert any("event_lag_1" in name or "event_type" in name for name in top[:3])


def test_lgbm_survives_joblib_round_trip(results):
    assert results["restored_max_diff"] < 1e-9


def test_lgbm_feature_names_stay_unique_after_sanitising(results):
    names = results["safe_names"]
    assert len(set(names)) == 3 and names[2] == "ok"


def test_lgbm_is_registered_with_defaults(results):
    assert results["default_flags"] == ("LGBMModel", True, "tabular")


def test_lgbm_rejects_unlabelled_training(results):
    assert results["unlabelled_error"] and "labelled" in results["unlabelled_error"]
