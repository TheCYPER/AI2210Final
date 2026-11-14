"""
Turn event histories into supervised (history, next event) samples.

A sample is a *cutoff row* t inside one sequence: rows 0..t are observed and
the target is the event on row t+1. Samples never copy data — they point at
row positions of a shared, sorted frame. Representations later decide how
much of the history before row t each model sees.
"""

from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd

from configs.config import ColumnConfig
from data_loading.vocab import EventVocab

POS_COL = "_pos"  # 0-based position inside the sequence (prefix_len = _pos + 1)
START_COL = "_seq_start"  # row position of the sequence's first row


@dataclass(frozen=True)
class SampleSet:
    frame: pd.DataFrame  # sorted rows (RangeIndex) incl. row features
    rows: np.ndarray  # cutoff row positions, shape (n,)
    starts: np.ndarray  # first row position of each sample's sequence, shape (n,)
    y: Optional[np.ndarray]  # next-event class ids, shape (n,), None if unknown

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def sequence_ids(self) -> np.ndarray:
        return self.frame["sequence_id"].to_numpy()[self.rows]

    @property
    def prefix_lengths(self) -> np.ndarray:
        return self.rows - self.starts + 1


def annotate_positions(frame: pd.DataFrame, columns: ColumnConfig) -> pd.DataFrame:
    """Return a copy with position-in-sequence and sequence-start columns."""
    pos = frame.groupby(columns.sequence_id, sort=False).cumcount().to_numpy()
    return frame.assign(**{POS_COL: pos, START_COL: np.arange(len(frame)) - pos})


def _next_events(frame: pd.DataFrame, columns: ColumnConfig) -> pd.Series:
    return frame.groupby(columns.sequence_id, sort=False)[columns.event].shift(-1)


def _cap_per_sequence(
    frame: pd.DataFrame, rows: np.ndarray, cap: Optional[int], seed: int
) -> np.ndarray:
    """Keep at most `cap` randomly chosen cutoffs per sequence (sorted output)."""
    if cap is None:
        return rows
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows))
    shuffled = rows[order]
    seq = frame[START_COL].to_numpy()[shuffled]
    rank = pd.Series(seq).groupby(seq).cumcount().to_numpy()
    return np.sort(shuffled[rank < cap])


def _restrict(
    frame: pd.DataFrame, mask: np.ndarray, sequence_ids: Optional[Iterable], seq_col: str
) -> np.ndarray:
    if sequence_ids is not None:
        keep = frame[seq_col].isin(set(sequence_ids)).to_numpy()
        mask = mask & keep
    return np.flatnonzero(mask)


def make_next_event_samples(
    frame: pd.DataFrame,
    vocab: EventVocab,
    columns: ColumnConfig,
    prefix_len_range: Tuple[int, Optional[int]] = (1, None),
    max_per_sequence: Optional[int] = None,
    sequence_ids: Optional[Iterable] = None,
    seed: int = 0,
) -> SampleSet:
    """Every row with an observed next event, filtered by prefix length.

    Used for both training samples (all positions) and validation samples
    (test-like prefix lengths, e.g. 90–220).
    """
    nxt = _next_events(frame, columns)
    prefix_len = frame[POS_COL].to_numpy() + 1
    lo, hi = prefix_len_range
    mask = nxt.notna().to_numpy() & (prefix_len >= lo)
    if hi is not None:
        mask &= prefix_len <= hi
    rows = _cap_per_sequence(frame, _restrict(frame, mask, sequence_ids, columns.sequence_id), max_per_sequence, seed)
    return SampleSet(
        frame=frame,
        rows=rows,
        starts=frame[START_COL].to_numpy()[rows],
        y=vocab.encode(nxt.to_numpy()[rows]),
    )


def make_last_row_samples(
    frame: pd.DataFrame,
    vocab: EventVocab,
    columns: ColumnConfig,
    labels: Optional[pd.DataFrame] = None,
) -> SampleSet:
    """One sample per sequence at its last observed row (the test setting).

    When `labels` is given, samples follow the label file's order and carry
    the true next event.
    """
    last_rows = frame.groupby(columns.sequence_id, sort=False).tail(1)
    by_seq = pd.Series(last_rows.index.to_numpy(), index=last_rows[columns.sequence_id].to_numpy())
    y = None
    if labels is not None:
        missing = set(labels[columns.sequence_id]) - set(by_seq.index)
        if missing:
            raise ValueError(f"{len(missing)} labelled sequences are absent from the event file")
        by_seq = by_seq.loc[labels[columns.sequence_id].to_numpy()]
        y = vocab.encode(labels[columns.test_label].to_numpy())
    rows = by_seq.to_numpy()
    return SampleSet(frame=frame, rows=rows, starts=frame[START_COL].to_numpy()[rows], y=y)
