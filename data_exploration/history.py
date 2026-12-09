"""How far back the history matters: single past events, recently seen classes, per-sequence tendencies.

Everything is measured on test-like cutoffs (`EventTable.eval_mask`), so the
numbers describe the positions the models are scored on.
"""

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from configs.config import EDAConfig
from data_exploration.info import mi_report
from data_exploration.table import EventTable


def lag_information(table: EventTable, cfg: EDAConfig, min_prefix_len: int) -> List[Dict[str, Any]]:
    """I(next ; event k rows back | current event) for each lag k.

    Only lags below `min_prefix_len` are used: at a cutoff with an observed
    prefix of at least that many rows, row t-k is then always in the same log.
    """
    mask, k = table.eval_mask, table.n_classes
    out = []
    for lag in cfg.lags:
        if lag >= min_prefix_len or not mask.any():
            continue
        past = np.roll(table.event, lag)
        report = mi_report(table.next_event[mask], past[mask], table.event[mask], k, cfg.seed + lag, cfg.shuffle_reps)
        out.append({"lag": int(lag), **report})
    return out


def _cumulative_class_counts(table: EventTable) -> np.ndarray:
    """Per row and class: occurrences from the top of the frame down to this row."""
    onehot = np.zeros((len(table.event), table.n_classes), dtype=np.int32)
    onehot[np.arange(len(table.event)), table.event] = 1
    return np.cumsum(onehot, axis=0)


def _counts_in_window(table: EventTable, cumulative: np.ndarray, rows: np.ndarray, window: int) -> np.ndarray:
    """For the given rows, per class: occurrences in the last `window` rows of the same log (current row included)."""
    lower = np.maximum(rows - window, table.sequence_start[rows] - 1)  # last row *before* the window
    before = np.where((lower >= 0)[:, None], cumulative[np.maximum(lower, 0)], 0)
    return cumulative[rows] - before


def seen_recently(table: EventTable, windows: Sequence[int]) -> List[Dict[str, Any]]:
    """Was the class that comes next already present in the last W rows? (test-like cutoffs)"""
    rows = np.flatnonzero(table.eval_mask)
    if len(rows) == 0:
        return []
    target = table.next_event[rows]
    cumulative = _cumulative_class_counts(table)
    out = []
    for window in windows:
        present = _counts_in_window(table, cumulative, rows, window) > 0
        per_class = []
        for c in range(table.n_classes):
            seen, hit = present[:, c], target == c
            per_class.append({
                "p_next_if_seen": round(float(hit[seen].mean()), 4) if seen.any() else None,
                "p_next_if_not_seen": round(float(hit[~seen].mean()), 4) if (~seen).any() else None,
                "share_seen": round(float(seen.mean()), 4),
            })
        out.append({
            "window": int(window),
            "p_next_class_in_window": round(float(present[np.arange(len(rows)), target].mean()), 4),
            "mean_distinct_classes": round(float(present.sum(axis=1).mean()), 3),
            "per_class": per_class,
        })
    return out


def _correlation(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 4)


def sequence_tendency(table: EventTable, cfg: EDAConfig) -> Dict[str, Any]:
    """Do sequences keep their own event mix? Class share early vs late in the same log, and its spread."""
    k, n_seq = table.n_classes, table.n_sequences
    start, split = cfg.half_split
    first = (table.position >= start) & (table.position < split)
    second = table.position >= split
    n_first = np.bincount(table.sequence[first], minlength=n_seq)
    n_second = np.bincount(table.sequence[second], minlength=n_seq)
    usable = (n_first >= cfg.half_min_rows) & (n_second >= cfg.half_min_rows)
    per_seq = np.bincount(table.sequence * k + table.event, minlength=n_seq * k).reshape(n_seq, k)
    share = per_seq / per_seq.sum(axis=1, keepdims=True)
    half_corr: Dict[str, Optional[float]] = {}
    spread: Dict[str, Dict[str, float]] = {}
    for c, name in enumerate(table.classes):
        early = np.bincount(table.sequence[first], weights=table.event[first] == c, minlength=n_seq)
        late = np.bincount(table.sequence[second], weights=table.event[second] == c, minlength=n_seq)
        half_corr[name] = _correlation(early[usable] / n_first[usable], late[usable] / n_second[usable]) if usable.any() else None
        spread[name] = {
            "mean": round(float(share[:, c].mean()), 4),
            "std": round(float(share[:, c].std()), 4),
            "p05": round(float(np.quantile(share[:, c], 0.05)), 4),
            "p95": round(float(np.quantile(share[:, c], 0.95)), 4),
            "share_of_sequences_without_it": round(float((per_seq[:, c] == 0).mean()), 4),
        }
    return {
        "rows_early": [int(start), int(split)],
        "sequences_used": int(usable.sum()),
        "half_corr": half_corr,
        "share": spread,
        "distinct_classes_hist": np.bincount((per_seq > 0).sum(axis=1), minlength=k + 1).tolist(),
    }
