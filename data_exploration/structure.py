"""What the event sequences look like: sizes, class balance, position effects, transitions, runs."""

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from configs.config import ColumnConfig, EDAConfig
from data_exploration.info import conditional_entropy, entropy
from data_exploration.table import EventTable


def _describe(values: pd.Series) -> Dict[str, float]:
    return {str(k): round(float(v), 4) for k, v in values.describe().items()}


def overview(train: pd.DataFrame, test: pd.DataFrame, table: EventTable, cols: ColumnConfig) -> Dict[str, Any]:
    """Sizes and basic integrity checks of the raw tables."""
    seq = cols.sequence_id
    index_ok = (train.groupby(seq, sort=False)[cols.event_index].max() + 1 == train.groupby(seq, sort=False).size()).all()
    categorical = [c for c in cols.categorical if c in train.columns]
    known_gaps = table.gap[~np.isnan(table.gap)]
    return {
        "train_rows": int(len(train)),
        "train_sequences": int(table.n_sequences),
        "n_columns": int(train.shape[1]),
        "test_rows": int(len(test)),
        "test_sequences": int(test[seq].nunique()),
        "duplicate_rows": int(train.duplicated().sum()),
        "duplicate_keys": int(train.duplicated([seq, cols.event_index]).sum()),
        "index_contiguous": bool(index_ok),
        "non_increasing_time": int((known_gaps <= 0).sum()),
        "shared_sequence_ids": int(len(set(train[seq]) & set(test[seq]))),
        "next_event_samples": int(table.has_next.sum()),
        "eval_samples": int(table.eval_mask.sum()),
        "missing_in_categorical": {c: int(train[c].isna().sum()) for c in categorical},
        "cardinality": {c: int(train[c].nunique()) for c in categorical},
    }


def lengths(train: pd.DataFrame, test: pd.DataFrame, cols: ColumnConfig, bucket: int = 10) -> Dict[str, Any]:
    """Histogram of full training lengths and of the observed test prefix lengths."""
    train_len = train.groupby(cols.sequence_id, sort=False).size()
    test_len = test.groupby(cols.sequence_id, sort=False).size()
    lo = int(min(train_len.min(), test_len.min()) // bucket * bucket)
    hi = int((max(train_len.max(), test_len.max()) // bucket + 1) * bucket)
    edges = np.arange(lo, hi + bucket, bucket)
    duration = train.groupby(cols.sequence_id, sort=False)[cols.timestamp].agg(lambda t: t.iloc[-1] - t.iloc[0])
    return {
        "edges": edges.tolist(),
        "train": np.histogram(train_len, bins=edges)[0].tolist(),
        "test_prefix": np.histogram(test_len, bins=edges)[0].tolist(),
        "train_stats": _describe(train_len),
        "test_stats": _describe(test_len),
        "duration_stats": _describe(duration),
    }


def class_shares(table: EventTable) -> Dict[str, Any]:
    k = table.n_classes
    counts = np.bincount(table.event, minlength=k)
    next_counts = np.bincount(table.next_event[table.eval_mask], minlength=k)
    return {
        "counts": counts.tolist(),
        "all_rows": (counts / counts.sum()).round(4).tolist(),
        "next_at_eval": (next_counts / max(next_counts.sum(), 1)).round(4).tolist(),
        "entropy_all": round(entropy(counts), 4),
        "entropy_next_eval": round(entropy(next_counts), 4),
        "ln_k": round(float(np.log(k)), 4),
    }


def position_profile(table: EventTable, cfg: EDAConfig) -> Dict[str, Any]:
    """Class shares by row number: per bucket, on the first row, and row by row while every log is alive."""
    k = table.n_classes
    bucket = table.position // cfg.position_bucket
    n_buckets = int(bucket.max()) + 1
    counts = np.bincount(bucket * k + table.event, minlength=n_buckets * k).reshape(n_buckets, k).astype(float)
    first = np.bincount(table.event[table.position == 0], minlength=k)
    alive = int(table.length.min())  # every sequence has at least this many rows
    early = table.position < alive
    by_row = np.bincount(table.position[early] * k + table.event[early], minlength=alive * k).reshape(alive, k).astype(float)
    return {
        "bucket_width": cfg.position_bucket,
        "rows": counts.sum(axis=1).astype(int).tolist(),
        "share": (counts / counts.sum(axis=1, keepdims=True)).round(4).tolist(),
        "first_event_share": (first / first.sum()).round(4).tolist(),
        "share_by_row": (by_row / by_row.sum(axis=1, keepdims=True)).round(4).tolist(),
    }


def _transition_counts(table: EventTable, mask: np.ndarray) -> np.ndarray:
    k = table.n_classes
    return np.bincount(table.event[mask] * k + table.next_event[mask], minlength=k * k).reshape(k, k).astype(float)


def _row_normalise(counts: np.ndarray) -> np.ndarray:
    return counts / np.maximum(counts.sum(axis=1, keepdims=True), 1.0)


def _start_vs_eval(table: EventTable, start: np.ndarray, at_eval: np.ndarray, top: int = 5) -> List[Dict[str, Any]]:
    """Largest gaps between P(next | current) at the start of a log and at the evaluated cutoffs."""
    seen = (start.sum(axis=1) > 0) & (at_eval.sum(axis=1) > 0)  # compare only rows observed in both
    diff = np.abs(_row_normalise(start) - _row_normalise(at_eval)) * seen[:, None]
    out = []
    for flat in np.argsort(-diff, axis=None)[:top]:
        i, j = np.unravel_index(flat, diff.shape)
        if diff[i, j] > 0:
            out.append({"current": table.classes[i], "next": table.classes[j],
                        "at_start": round(float(_row_normalise(start)[i, j]), 4),
                        "at_eval": round(float(_row_normalise(at_eval)[i, j]), 4)})
    return out


def transitions(table: EventTable, cfg: EDAConfig) -> Dict[str, Any]:
    """P(next | current), how predictable each row of it is, and whether it differs at the start of a log.

    The `*_eval` fields describe test-like cutoffs only; a class that never is the
    current event there gets None instead of a made-up row.
    """
    k, has_next, at_eval = table.n_classes, table.has_next, table.eval_mask
    matrix = _row_normalise(_transition_counts(table, has_next))
    eval_counts = _transition_counts(table, at_eval)
    eval_matrix, observed = _row_normalise(eval_counts), eval_counts.sum(axis=1) > 0
    start_counts = _transition_counts(table, has_next & (table.position < cfg.early_rows))
    return {
        "matrix": matrix.round(4).tolist(),
        "self": np.diag(matrix).round(4).tolist(),
        "row_entropy_eval": [round(entropy(row), 4) if ok else None for row, ok in zip(eval_counts, observed)],
        "top_next_eval": [table.classes[int(row.argmax())] if ok else None for row, ok in zip(eval_matrix, observed)],
        "top_next_p_eval": [round(float(row.max()), 4) if ok else None for row, ok in zip(eval_matrix, observed)],
        "h_next": round(entropy(np.bincount(table.next_event[has_next], minlength=k)), 4),
        "h_next_given_cur": round(conditional_entropy(table.next_event[has_next], table.event[has_next], k), 4) if has_next.any() else None,
        "h_next_eval": round(entropy(np.bincount(table.next_event[at_eval], minlength=k)), 4) if at_eval.any() else None,
        "h_next_given_cur_eval": (
            round(conditional_entropy(table.next_event[at_eval], table.event[at_eval], k), 4) if at_eval.any() else None
        ),
        "start_rows": cfg.early_rows,
        "start_vs_eval_top": _start_vs_eval(table, start_counts, eval_counts),
    }


def runs(table: EventTable) -> Dict[str, Dict[str, float]]:
    """Lengths of runs of one repeated event (a run never continues into the next sequence)."""
    event, sequence = table.event, table.sequence
    new_run = np.ones(len(event), dtype=bool)
    new_run[1:] = (event[1:] != event[:-1]) | (sequence[1:] != sequence[:-1])
    run_len = np.bincount(np.cumsum(new_run) - 1)
    run_class = event[new_run]
    out: Dict[str, Dict[str, float]] = {}
    for c, name in enumerate(table.classes):
        lens = run_len[run_class == c]
        if len(lens) == 0:
            continue
        out[name] = {
            "n_runs": int(len(lens)),
            "mean": round(float(lens.mean()), 3),
            "p90": float(np.quantile(lens, 0.9)),
            "max": int(lens.max()),
            "share_single": round(float((lens == 1).mean()), 4),
            "rows_in_runs_of_3_plus": round(float(lens[lens >= 3].sum() / lens.sum()), 4),
        }
    return out
