"""Probes of analysis/why.py on tiny models trained on the synthetic chain."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from analysis import why  # noqa: E402
from configs.config import ColumnConfig, FeatureConfig, SequenceConfig, TrainingConfig  # noqa: E402
from data_loading import EventVocab, annotate_positions, holdout_split, make_next_event_samples  # noqa: E402
from feature_engineering import FeatureContext, build_row_features  # noqa: E402
from modeling.gru_model import GRUModel  # noqa: E402
from modeling.transformer_model import TransformerModel  # noqa: E402
from representations import RepresentationContext, build_representation  # noqa: E402
from utils.metrics import log_loss  # noqa: E402

COLS = ColumnConfig()
TRAINING = TrainingConfig(device="cpu", batch_size=64, max_epochs=6, patience=3, lr=3e-3)
SMALL = {"window": 8, "d_model": 32, "event_dim": 16, "cat_dim": 4, "dropout": 0.0}
GRU = (GRUModel, {**SMALL, "hidden": 32, "num_layers": 1, "position": "learned"})
TF = (TransformerModel, {**SMALL, "n_heads": 4, "n_layers": 2, "position": "learned"})


@pytest.fixture
def seq_data(events):
    vocab = EventVocab.from_events(events["event_type"])
    frame, spec = build_row_features(annotate_positions(events, COLS), FeatureContext(COLS, FeatureConfig(), vocab))
    train_ids, val_ids = holdout_split(frame["sequence_id"].unique(), 0.25, seed=0)
    train = make_next_event_samples(frame, vocab, COLS, sequence_ids=train_ids)
    val = make_next_event_samples(frame, vocab, COLS, prefix_len_range=(10, None), sequence_ids=val_ids)
    rep = build_representation("sequence", RepresentationContext(spec, COLS, vocab, SequenceConfig())).fit(train)
    return vocab, rep.transform(train), rep.transform(val)


def _fit(seq_data, cls_params):
    vocab, train, val = seq_data
    cls, params = cls_params
    return cls(params, vocab.size, TRAINING).fit(train, val), val


def test_truncated_batch_keeps_only_the_last_rows(seq_data):
    _, _, val = seq_data
    idx = np.arange(5)
    full = val.batch(idx, 8)
    cut = why.truncated_batch(val, idx, 8, 3)
    assert not cut["mask"][:, :5].any() and (cut["events"][:, :5] == 0).all()
    for key in ("events", "cats", "nums", "log_dt", "mask"):
        assert np.array_equal(cut[key][:, 5:], full[key][:, 5:])


@pytest.mark.parametrize("cls_params", [GRU, TF])
def test_context_curve_full_window_equals_predict_proba(seq_data, cls_params):
    model, val = _fit(seq_data, cls_params)
    idx = np.arange(len(val))
    rows = why.context_curve(model, val, idx, lags=(1, 2, 4))
    assert [r["rows_visible"] for r in rows] == [1, 2, 4, 8]
    assert rows[-1]["log_loss"] == pytest.approx(log_loss(val.y, model.predict_proba(val)), abs=1e-6)
    # The synthetic chain is first-order, so the cutoff row alone is nearly as good as the window.
    assert rows[0]["log_loss"] < np.log(5) - 0.5


@pytest.mark.parametrize("cls_params", [GRU, TF])
def test_resampled_batch_keeps_recent_rows_and_borrows_older_ones(seq_data, cls_params):
    _, val = _fit(seq_data, cls_params)
    idx = np.arange(min(len(val), 16))
    donor = idx[::-1].copy()
    own, other = val.batch(idx, 8), val.batch(donor, 8)
    mixed = why.resampled_batch(val, idx, 8, 3, donor)
    for key in ("events", "mask", "log_dt"):
        np.testing.assert_array_equal(mixed[key][:, -3:], own[key][:, -3:])
        np.testing.assert_array_equal(mixed[key][:, :-3], other[key][:, :-3])
    np.testing.assert_array_equal(mixed["y"], own["y"])


@pytest.mark.parametrize("cls_params", [GRU, TF])
def test_resampled_context_curve_full_window_equals_predict_proba(seq_data, cls_params):
    model, val = _fit(seq_data, cls_params)
    rows = why.context_curve(model, val, np.arange(len(val)), lags=(1, 4), mode="resample")
    assert rows[-1]["log_loss"] == pytest.approx(log_loss(val.y, model.predict_proba(val)), abs=1e-6)
    assert rows[0]["log_loss"] < np.log(5) - 0.5


@pytest.mark.parametrize("cls_params", [GRU, TF])
def test_saliency_shares_sum_to_one_and_favour_the_cutoff_row(seq_data, cls_params):
    model, val = _fit(seq_data, cls_params)
    out = why.saliency_by_lag(model, val, np.arange(min(len(val), 200)), batch_size=64)
    share = np.array(out["share"])
    assert share.shape == (8,) and share.sum() == pytest.approx(1.0, abs=1e-4)
    assert share[0] == share.max()  # next event depends on the current one only


def test_attention_rows_are_distributions(seq_data):
    model, val = _fit(seq_data, TF)
    out = why.attention_by_lag(model, val, np.arange(min(len(val), 100)), batch_size=50)
    for layer in out["per_head"]:
        w = np.array(layer)
        assert w.shape == (4, 8)
        assert np.allclose(w.sum(-1), 1.0, atol=1e-4)


def test_feature_group_names():
    assert why.feature_group("event_lag_2") == "lags"
    assert why.feature_group("dt_mean_w20") == "time_gaps"
    assert why.feature_group("frac_w20_RECOVERY") == "window_counts"
    assert why.feature_group("frac_w40_RECOVERY") == "multi_window_counts"
    assert why.feature_group("since_COOLING_FAULT") == "time_since"
    assert why.feature_group("temperature_roll_mean") == "sensor_rolling"
    assert why.feature_group("severity") == "current"
    # names as the fitted preprocessing pipeline reports them
    assert why.feature_group("categorical__event_lag_1_RECOVERY") == "lags"
    assert why.feature_group("numeric__frac_w5_RECOVERY") == "multi_window_counts"
    assert why.feature_group("numeric__since_RECOVERY") == "time_since"
    assert why.feature_group("categorical__event_type_RECOVERY") == "current"


def test_rows_since_last_counts_back_from_each_cutoff():
    import pandas as pd

    # one sequence: A B A C C; cutoffs with prefix length 3..4 are rows 2 and 3
    frame = pd.DataFrame({"s": ["x"] * 5, "e": list("ABACC")})
    out = why.rows_since_last(frame, "s", "e", (3, 4), windows=(1, 2))
    assert out["A"]["median"] in (0.0, 1.0) and out["A"]["within_1"] == 0.5  # distances 0 and 1
    assert out["B"]["within_1"] == 0.0 and out["B"]["within_2"] == 0.5  # distances 1 and 2
    assert out["C"]["never"] == 0.5 and out["C"]["p90"] is None  # unseen at row 2, current at row 3


def test_lagged_mutual_information_finds_a_copy_at_its_lag():
    import pandas as pd

    rng = np.random.default_rng(0)
    seqs = []
    for i in range(300):
        e = list(rng.integers(0, 4, size=40))
        for t in range(3, 40):
            e[t] = e[t - 3]  # each event repeats the one three rows earlier
        seqs.append(pd.DataFrame({"s": i, "e": e}))
    frame = pd.concat(seqs, ignore_index=True)
    mi = {r["lag"]: r["mutual_information"] for r in why.lagged_mutual_information(frame, "s", "e", (10, 30), max_lag=4)}
    assert mi[3] == pytest.approx(np.log(4), abs=0.02)
    assert mi[1] < 0.01 and mi[2] < 0.01
