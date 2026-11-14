import numpy as np
import pandas as pd
import pytest

from configs.config import ColumnConfig
from data_loading import (
    EventVocab,
    annotate_positions,
    holdout_split,
    kfold_splits,
    make_last_row_samples,
    make_next_event_samples,
)

COLS = ColumnConfig()


@pytest.fixture
def prepared(events):
    frame = annotate_positions(events, COLS)
    return frame, EventVocab.from_events(frame["event_type"])


def test_targets_are_the_next_event_of_the_same_sequence(prepared):
    frame, vocab = prepared
    s = make_next_event_samples(frame, vocab, COLS)
    nxt = frame["event_type"].to_numpy()[s.rows + 1]
    assert np.array_equal(vocab.decode(s.y), nxt)
    assert np.all(frame["sequence_id"].to_numpy()[s.rows + 1] == s.sequence_ids)


def test_last_row_of_each_sequence_is_never_a_training_cutoff(prepared):
    frame, vocab = prepared
    s = make_next_event_samples(frame, vocab, COLS)
    last_rows = frame.groupby("sequence_id").tail(1).index.to_numpy()
    assert not set(last_rows) & set(s.rows)
    assert len(s) == len(frame) - frame["sequence_id"].nunique()


def test_prefix_length_range_and_cap(prepared):
    frame, vocab = prepared
    s = make_next_event_samples(frame, vocab, COLS, prefix_len_range=(10, 20), max_per_sequence=3, seed=1)
    assert s.prefix_lengths.min() >= 10 and s.prefix_lengths.max() <= 20
    assert pd.Series(s.sequence_ids).value_counts().max() <= 3


def test_sequence_filter(prepared):
    frame, vocab = prepared
    keep = frame["sequence_id"].unique()[:3]
    s = make_next_event_samples(frame, vocab, COLS, sequence_ids=keep)
    assert set(s.sequence_ids) == set(keep)


def test_last_row_samples_follow_label_order(prepared):
    frame, vocab = prepared
    seqs = frame["sequence_id"].unique()[::-1][:5]
    labels = pd.DataFrame({"sequence_id": seqs, "next_event": ["ALPHA"] * 5})
    s = make_last_row_samples(frame, vocab, COLS, labels)
    assert list(s.sequence_ids) == list(seqs)
    assert np.all(frame["_pos"].to_numpy()[s.rows] == frame.groupby("sequence_id").size().loc[seqs].to_numpy() - 1)


def test_vocab_rejects_unknown_events():
    vocab = EventVocab.from_events(["A", "B"])
    with pytest.raises(ValueError):
        vocab.encode(["C"])


def test_holdout_split_is_disjoint_and_complete():
    ids = [f"S{i}" for i in range(50)]
    train, val = holdout_split(ids, 0.2, seed=0)
    assert not set(train) & set(val)
    assert set(train) | set(val) == set(ids)
    assert len(val) == 10


def test_kfold_validates_each_sequence_once():
    ids = [f"S{i}" for i in range(23)]
    folds = kfold_splits(ids, 5, seed=0)
    val_all = np.concatenate([v for _, v in folds])
    assert sorted(val_all) == sorted(ids)
    for train, val in folds:
        assert not set(train) & set(val)


@pytest.mark.parametrize("fraction", [0.0, 1.0, -0.1])
def test_holdout_rejects_bad_fraction(fraction):
    with pytest.raises(ValueError):
        holdout_split(["a", "b"], fraction, seed=0)
