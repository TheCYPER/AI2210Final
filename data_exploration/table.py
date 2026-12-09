"""EventTable: the sorted training rows as aligned arrays, shared by every EDA analysis.

Built once per run. All arrays have one entry per row of `frame`, and anything
that looks at a neighbouring row stays inside the same sequence.
"""

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd

from configs.config import Config
from data_loading import EventVocab


@dataclass(frozen=True)
class EventTable:
    frame: pd.DataFrame  # sorted by (sequence, position), RangeIndex
    classes: Tuple[str, ...]
    event: np.ndarray  # class id of the row
    next_event: np.ndarray  # class id of the following row; -1 on a sequence's last row
    position: np.ndarray  # 0-based row number inside the sequence
    sequence: np.ndarray  # integer code of the sequence
    length: np.ndarray  # number of rows of the row's sequence
    gap: np.ndarray  # time since the previous row; NaN on a sequence's first row
    eval_mask: np.ndarray  # test-like cutoffs: observed prefix length in the evaluation range

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    @property
    def n_sequences(self) -> int:
        return int(self.sequence.max()) + 1 if len(self.sequence) else 0

    @property
    def has_next(self) -> np.ndarray:
        return self.next_event >= 0

    @property
    def sequence_start(self) -> np.ndarray:
        """Row index of the first row of each row's sequence."""
        first = np.flatnonzero(self.position == 0)
        return first[np.cumsum(self.position == 0) - 1]

    def class_id(self, name: str) -> int:
        return self.classes.index(name)


def build_event_table(frame: pd.DataFrame, vocab: EventVocab, config: Config) -> EventTable:
    """`frame` must be sorted by sequence and event index (as the loaders return it)."""
    cols = config.columns
    grouped = frame.groupby(cols.sequence_id, sort=False)
    position = grouped.cumcount().to_numpy()
    sequence = pd.factorize(frame[cols.sequence_id])[0].astype(np.int64)
    if len(sequence) and (np.diff(sequence) < 0).any():
        raise ValueError("EventTable needs the rows of each sequence to be contiguous (sort by sequence and event index)")
    index = frame[cols.event_index].to_numpy()
    if len(index) > 1 and ((np.diff(index) <= 0) & (np.diff(sequence) == 0)).any():
        raise ValueError("EventTable needs rows sorted by event index inside each sequence")
    length = np.bincount(sequence)[sequence]
    event = vocab.encode(frame[cols.event].to_numpy())
    next_event = np.where(position < length - 1, np.roll(event, -1), -1)
    gap = grouped[cols.timestamp].diff().to_numpy()
    lo, hi = config.samples.eval_prefix_len_range
    prefix_len = position + 1
    eval_mask = (next_event >= 0) & (prefix_len >= lo) & (prefix_len <= hi)
    return EventTable(
        frame=frame, classes=vocab.classes, event=event, next_event=next_event, position=position,
        sequence=sequence, length=length, gap=gap, eval_mask=eval_mask,
    )
