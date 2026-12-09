"""Do the test prefixes look like the training sequences? Inputs only: no test label is read here."""

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from configs.config import ColumnConfig
from data_exploration.table import EventTable
from data_loading import EventVocab


def _first_value_share(frame: pd.DataFrame, cols: ColumnConfig, column: str) -> Dict[str, float]:
    per_sequence = frame.groupby(cols.sequence_id, sort=False)[column].first()
    return {str(v): round(float(s), 4) for v, s in per_sequence.value_counts(normalize=True).sort_index().items()}


def _position_matched_share(table: EventTable, rows_per_position: np.ndarray) -> np.ndarray:
    """Training class shares with every row position weighted as often as it occurs in the test prefixes.

    The event mix changes along a log, and a prefix table holds many more early
    rows than late ones; comparing raw shares would report that as a shift.
    """
    k, n_pos = table.n_classes, len(rows_per_position)
    covered = table.position < n_pos
    counts = np.bincount(table.position[covered] * k + table.event[covered], minlength=n_pos * k).reshape(n_pos, k).astype(float)
    alive = counts.sum(axis=1)
    usable = alive > 0
    per_position = counts[usable] / alive[usable, None]
    weights = rows_per_position[usable].astype(float)
    return (per_position * weights[:, None]).sum(axis=0) / max(weights.sum(), 1.0)


def _level_shift(train: pd.Series, test: pd.Series) -> Optional[float]:
    """|difference of means| in training standard deviations; None when it cannot be computed."""
    spread = train.std()
    if not np.isfinite(spread) or spread == 0 or test.notna().sum() == 0:
        return None
    return round(float(abs(test.mean() - train.mean()) / spread), 4)


def train_vs_test(table: EventTable, test: pd.DataFrame, vocab: EventVocab, cols: ColumnConfig) -> Dict[str, Any]:
    """Compare event mix, time gaps, missing readings, sensor levels and category values of both tables."""
    train, k = table.frame, table.n_classes
    test_grouped = test.groupby(cols.sequence_id, sort=False)
    test_position = test_grouped.cumcount().to_numpy()
    categorical = [c for c in cols.categorical if c in train.columns and c in test.columns]
    unseen = {c: sorted(set(test[c].dropna().astype(str)) - set(train[c].dropna().astype(str))) for c in categorical}
    known = test[cols.event].isin(vocab.classes).to_numpy()  # rows whose event the vocabulary can encode
    test_event = vocab.encode(test.loc[known, cols.event].to_numpy())
    train_share = _position_matched_share(table, np.bincount(test_position[known]))
    test_share = np.bincount(test_event, minlength=k) / max(len(test_event), 1)
    last_rows = test_grouped.tail(1)
    last_known = last_rows[cols.event].isin(vocab.classes).to_numpy()
    last_event = vocab.encode(last_rows.loc[last_known, cols.event].to_numpy())
    numeric = [c for c in cols.numeric if c in train.columns and c in test.columns]
    train_gap = table.gap[~np.isnan(table.gap)]
    test_gap = test_grouped[cols.timestamp].diff().dropna().to_numpy()
    constant = [c for c in categorical if c != cols.event and (train.groupby(cols.sequence_id, sort=False)[c].nunique() <= 1).all()]

    def centre(values: np.ndarray, how) -> Optional[float]:
        return round(float(how(values)), 4) if len(values) else None

    return {
        "longest_test_prefix": int(test_position.max()) + 1 if len(test_position) else 0,
        "unknown_event_rows_in_test": int((~known).sum()),
        "event_share_train_position_matched": train_share.round(4).tolist(),
        "event_share_test_prefix": test_share.round(4).tolist(),
        "max_event_share_diff": round(float(np.abs(train_share - test_share).max()), 4),
        "current_event_share_train_eval": (
            np.bincount(table.event[table.eval_mask], minlength=k) / max(table.eval_mask.sum(), 1)
        ).round(4).tolist(),
        "last_event_share_test": (np.bincount(last_event, minlength=k) / max(len(last_event), 1)).round(4).tolist(),
        "gap_mean": [centre(train_gap, np.mean), centre(test_gap, np.mean)],
        "gap_median": [centre(train_gap, np.median), centre(test_gap, np.median)],
        "rows_with_missing_numeric": [
            round(float(train[numeric].isna().any(axis=1).mean()), 4), round(float(test[numeric].isna().any(axis=1).mean()), 4)
        ],
        "numeric_mean_diff_in_std": {c: _level_shift(train[c], test[c]) for c in numeric},
        "sequence_level_share": {
            c: {"train": _first_value_share(train, cols, c), "test": _first_value_share(test, cols, c)} for c in constant
        },
        "unseen_categories_in_test": unseen,
    }
