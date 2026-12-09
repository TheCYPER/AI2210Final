"""Every feature group must be causal: no information from rows after t."""

import numpy as np
import pandas as pd
import pytest

from configs.config import ColumnConfig, FeatureConfig
from data_loading import EventVocab, annotate_positions
from feature_engineering import FEATURE_GROUPS, FeatureContext, build_row_features

COLS = ColumnConfig()


def _features(frame: pd.DataFrame, groups, vocab) -> tuple:
    ctx = FeatureContext(COLS, FeatureConfig(groups=tuple(groups), lag_k=3, window=5), vocab)
    return build_row_features(annotate_positions(frame, COLS), ctx)


@pytest.mark.parametrize("group", sorted(FEATURE_GROUPS))
def test_truncated_prefix_matches_full_sequence(events, group):
    vocab = EventVocab.from_events(events["event_type"])
    full, spec = _features(events, [group], vocab)
    names = list(spec.numeric) + list(spec.categorical)
    seq_ids = events["sequence_id"].unique()[:4]
    for cut in (1, 2, 7, 15):
        truncated = events[events["sequence_id"].isin(seq_ids)].groupby("sequence_id").head(cut).reset_index(drop=True)
        trunc_feat, _ = _features(truncated, [group], vocab)
        last_trunc = trunc_feat.groupby("sequence_id").tail(1).set_index("sequence_id")[names]
        same_rows = full[(full["sequence_id"].isin(seq_ids)) & (full["_pos"] == cut - 1)].set_index("sequence_id")[names]
        pd.testing.assert_frame_equal(last_trunc.sort_index(), same_rows.sort_index(), check_dtype=False)


def test_unknown_group_raises(events):
    vocab = EventVocab.from_events(events["event_type"])
    with pytest.raises(ValueError, match="Unknown feature groups"):
        _features(events, ["does_not_exist"], vocab)


def test_drop_removes_columns_from_spec(events):
    vocab = EventVocab.from_events(events["event_type"])
    ctx = FeatureContext(ColumnConfig(drop=("subsystem",)), FeatureConfig(groups=("current",)), vocab)
    _, spec = build_row_features(annotate_positions(events, COLS), ctx)
    assert "subsystem" not in spec.categorical


def test_window_fractions_sum_to_one(events):
    vocab = EventVocab.from_events(events["event_type"])
    frame, spec = _features(events, ["window_counts"], vocab)
    assert np.allclose(frame[list(spec.numeric)].sum(axis=1), 1.0)


def test_multi_window_counts_are_the_single_window_fractions_at_every_window(events):
    vocab = EventVocab.from_events(events["event_type"])
    positioned = annotate_positions(events, COLS)
    multi = FeatureContext(COLS, FeatureConfig(groups=("multi_window_counts",), count_windows=(2, 6)), vocab)
    frame, spec = build_row_features(positioned, multi)
    assert len(spec.numeric) == 2 * vocab.size
    for window in (2, 6):
        single = FeatureContext(COLS, FeatureConfig(groups=("window_counts",), window=window), vocab)
        single_frame, single_spec = build_row_features(positioned, single)
        cols = [f"frac_w{window}_{e}" for e in vocab.classes]
        assert list(single_spec.numeric) == cols
        assert np.allclose(frame[cols].to_numpy(), single_frame[cols].to_numpy())
        assert np.allclose(frame[cols].sum(axis=1), 1.0)
    assert not np.allclose(frame[[f"frac_w2_{e}" for e in vocab.classes]], frame[[f"frac_w6_{e}" for e in vocab.classes]])


@pytest.mark.parametrize("windows", [(), (0, 4), (4, 4)])
def test_multi_window_counts_need_distinct_positive_windows(events, windows):
    vocab = EventVocab.from_events(events["event_type"])
    ctx = FeatureContext(COLS, FeatureConfig(groups=("multi_window_counts",), count_windows=windows), vocab)
    with pytest.raises(ValueError, match="count_windows"):
        build_row_features(annotate_positions(events, COLS), ctx)


def test_dropped_sensor_gets_no_rolling_features(events):
    vocab = EventVocab.from_events(events["event_type"])
    sensors = [c for c in COLS.numeric if c != "severity" and c in events.columns]
    dropped = sensors[0]
    ctx = FeatureContext(ColumnConfig(drop=(dropped,)), FeatureConfig(groups=("current", "sensor_rolling"), window=5), vocab)
    _, spec = build_row_features(annotate_positions(events, COLS), ctx)
    assert dropped not in spec.numeric
    assert not any(name.startswith(f"{dropped}_") for name in spec.numeric)
    assert f"{sensors[1]}_roll_mean" in spec.numeric
