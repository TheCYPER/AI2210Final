"""What each side column adds once the current event is known: time gaps, categorical and numeric columns."""

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from configs.config import ColumnConfig, EDAConfig
from data_exploration.info import codes, discretise, mi_report, quantile_bins
from data_exploration.table import EventTable

NO_INFO = {"estimate": 0.0, "shuffled": 0.0, "net": 0.0}


def _info(
    table: EventTable, column_codes: np.ndarray, cfg: EDAConfig, salt: int, given_current: bool = True, about_current: bool = False
) -> Dict[str, float]:
    """Information a coded column carries at test-like cutoffs.

    Default: about the next event, given the current one. `given_current=False`
    drops the conditioning; `about_current=True` measures what the column says
    about the event of its own row instead.
    """
    mask = table.eval_mask
    if not mask.any():
        return dict(NO_INFO)
    target = table.event[mask] if about_current else table.next_event[mask]
    unconditional = about_current or not given_current
    given = np.zeros(int(mask.sum()), dtype=np.int64) if unconditional else table.event[mask]
    return mi_report(target, column_codes[mask], given, table.n_classes, cfg.seed + salt, cfg.shuffle_reps)


def time_gaps(table: EventTable, cfg: EDAConfig) -> Dict[str, Any]:
    """Distribution of the time between consecutive rows and what the latest gap says about the next event."""
    gap, known = table.gap, ~np.isnan(table.gap)
    values = gap[known]
    if len(values) == 0:  # every sequence has a single row
        return {"edges": [], "hist": [], "stats": {}, "by_quintile": [], "info_next_given_current": dict(NO_INFO)}
    start = min(0.0, float(values.min()))  # a negative gap would be a data error, but it must not vanish from the histogram
    edges = np.arange(start, float(values.max()) + cfg.gap_bin_width, cfg.gap_bin_width)
    previous = np.where(table.position > 0, np.roll(table.event, 1), -1)
    top = int(np.bincount(table.next_event[table.has_next], minlength=table.n_classes).argmax())
    quintile = quantile_bins(gap, 5)
    by_quintile: List[Dict[str, Any]] = []
    for q in range(5):
        rows = table.eval_mask & (quintile == q)
        if rows.any():
            by_quintile.append({
                "gap_range": [round(float(gap[rows].min()), 3), round(float(gap[rows].max()), 3)],
                "p_next_same": round(float((table.next_event[rows] == table.event[rows]).mean()), 4),
                "p_next_top_class": round(float((table.next_event[rows] == top).mean()), 4),
            })
    return {
        "edges": edges.round(4).tolist(),
        "hist": np.histogram(values, bins=edges)[0].tolist(),
        "stats": {str(k): round(float(v), 4) for k, v in pd.Series(values).describe().items()},
        "quantiles": {str(q): round(float(np.quantile(values, q)), 4) for q in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)},
        "count_at_min": int((values <= values.min() + 1e-9).sum()),
        "count_at_max": int((values >= values.max() - 1e-9).sum()),
        "mean_after_event": {
            name: round(float(gap[known & (previous == c)].mean()), 4)
            for c, name in enumerate(table.classes) if (known & (previous == c)).any()
        },
        "top_class": table.classes[top],
        "by_quintile": by_quintile,
        "info_next_given_current": _info(table, quantile_bins(gap, cfg.n_bins), cfg, salt=101),
    }


def categorical_columns(table: EventTable, cols: ColumnConfig, cfg: EDAConfig) -> Dict[str, Any]:
    """Per categorical column: how it varies, whether the event determines it, and what it adds."""
    frame, k = table.frame, table.n_classes
    names = [c for c in cols.categorical if c != cols.event and c in frame.columns]
    same_seq = table.sequence[1:] == table.sequence[:-1]
    overall = np.bincount(table.event, minlength=k) / len(table.event)
    by_event = frame.groupby(cols.event, sort=True)
    columns: Dict[str, Any] = {}
    changes: Dict[str, np.ndarray] = {}
    for i, name in enumerate(names):
        column_codes = codes(frame[name])
        per_sequence = frame.groupby(cols.sequence_id, sort=False)[name].nunique()
        changes[name] = (column_codes[1:] != column_codes[:-1]) & same_seq
        determined = bool((by_event[name].nunique() <= 1).all())
        share = pd.crosstab(frame[name], frame[cols.event], normalize="index").reindex(columns=list(table.classes), fill_value=0.0)
        common = frame[name].value_counts(normalize=True).head(cfg.max_levels)
        columns[name] = {
            "n_values": int(frame[name].nunique()),
            "value_share": {str(v): round(float(s), 4) for v, s in common.items()},
            "constant_within_sequence": round(float((per_sequence <= 1).mean()), 4),
            "change_rate_between_rows": round(float(changes[name].sum() / max(same_seq.sum(), 1)), 4),
            "determined_by_event": determined,
            "value_by_event": {str(e): str(v) for e, v in by_event[name].first().items()} if determined else None,
            "max_event_share_diff_from_overall": round(float(np.abs(share.to_numpy() - overall).max()), 4),
            "info_next": _info(table, column_codes, cfg, salt=200 + i, given_current=False),
            "info_next_given_current": _info(table, column_codes, cfg, salt=300 + i),
        }
    co_change = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if changes[a].any() and changes[b].any():
                either = (changes[a] | changes[b]).sum()
                co_change.append({"a": a, "b": b, "jaccard": round(float((changes[a] & changes[b]).sum() / either), 4)})
    return {"columns": columns, "co_change": co_change}


def _class_means(values: np.ndarray, event: np.ndarray, k: int) -> np.ndarray:
    """Mean of every column per class, ignoring missing values; NaN where a class has no reading at all."""
    known = ~np.isnan(values)
    filled = np.where(known, values, 0.0)
    sums = np.vstack([filled[event == c].sum(axis=0) for c in range(k)])
    counts = np.vstack([known[event == c].sum(axis=0) for c in range(k)])
    return np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)


def _lagged_correlation(values: np.ndarray, sequence: np.ndarray, lag: int) -> Optional[float]:
    a, b = values[lag:], values[:-lag]
    keep = (sequence[lag:] == sequence[:-lag]) & ~np.isnan(a) & ~np.isnan(b)
    if keep.sum() < 3 or a[keep].std() == 0 or b[keep].std() == 0:
        return None
    return round(float(np.corrcoef(a[keep], b[keep])[0, 1]), 4)


def _numeric_column(table: EventTable, cols: ColumnConfig, cfg: EDAConfig, name: str, col: np.ndarray,
                    event_mean: np.ndarray, spike_share: float, salt: int) -> Dict[str, Any]:
    known = ~np.isnan(col)
    if not known.any():  # nothing to describe; say so instead of emitting NaN statistics
        return {"missing": 1.0, "all_missing": True}
    residual = col - event_mean[table.event]
    explained = ~np.isnan(residual)
    variance = float(col[explained].var()) if explained.any() else 0.0
    bins = discretise(col, cfg.n_bins)
    discrete = len(np.unique(col[known])) <= cfg.n_bins
    return {
        "mean": round(float(col[known].mean()), 4), "std": round(float(col[known].std()), 4),
        "min": round(float(col[known].min()), 3), "max": round(float(col[known].max()), 3),
        "quantiles_0.1_50_99.9": [round(float(q), 3) for q in np.quantile(col[known], [0.001, 0.5, 0.999])],
        "missing": round(float(1.0 - known.mean()), 5),
        "spike_share": round(spike_share, 5),
        "discrete": bool(discrete),
        "value_share_by_event": (
            pd.crosstab(table.frame[cols.event], table.frame[name], normalize="index").round(4)
            .rename(columns=lambda v: str(v)).to_dict(orient="index") if discrete else None
        ),
        "variance_explained_by_event": round(1.0 - float(residual[explained].var()) / variance, 4) if variance > 0 else 0.0,
        "residual_autocorr": {str(lag): _lagged_correlation(residual, table.sequence, lag) for lag in cfg.autocorr_lags},
        "info_current": _info(table, bins, cfg, salt=400 + salt, about_current=True),
        "info_next_given_current": _info(table, bins, cfg, salt=500 + salt),
    }


def numeric_columns(table: EventTable, cols: ColumnConfig, cfg: EDAConfig) -> Dict[str, Any]:
    """Per numeric column: scale, missing values, spikes, link to the current event, smoothness, added information."""
    frame, k, event = table.frame, table.n_classes, table.event
    names = [c for c in cols.numeric if c in frame.columns]
    values = frame[names].to_numpy(dtype=np.float64)
    missing = np.isnan(values)
    n_known = np.maximum((~missing).sum(axis=0), 1)
    mean = np.where(missing, 0.0, values).sum(axis=0) / n_known
    std = np.sqrt(np.where(missing, 0.0, (values - mean) ** 2).sum(axis=0) / n_known)
    z = (values - mean) / np.where(std > 0, std, 1.0)
    spike = np.nan_to_num(np.abs(z)) > cfg.spike_std
    event_mean = _class_means(values, event, k)
    columns = {
        name: _numeric_column(table, cols, cfg, name, values[:, i], event_mean[:, i], float(spike[:, i].mean()), salt=i)
        for i, name in enumerate(names)
    }
    corr = pd.DataFrame(values, columns=names).corr().to_numpy()
    pairs = [(names[i], names[j], round(float(corr[i, j]), 3)) for i in range(len(names)) for j in range(i + 1, len(names))
             if not np.isnan(corr[i, j])]
    pairs.sort(key=lambda t: -abs(t[2]))
    any_missing, any_spike = missing.any(axis=1), spike.any(axis=1)

    def rate_by_event(flag: np.ndarray, digits: int) -> List[Optional[float]]:
        return [round(float(flag[event == c].mean()), digits) if (event == c).any() else None for c in range(k)]

    return {
        "names": names,
        "columns": columns,
        "z_by_event": _class_means(z, event, k).round(3).tolist(),  # NaN (-> null) where a class has no reading
        "top_corr_pairs": [list(p) for p in pairs[: cfg.top_pairs]],
        "missing": {
            "rows_with_any": round(float(any_missing.mean()), 4),
            "per_row_hist": np.bincount(missing.sum(axis=1)).tolist(),
            "rate_by_event": rate_by_event(any_missing, 4),
            "info_next_given_current": _info(table, any_missing.astype(np.int64), cfg, salt=601),
        },
        "spikes": {
            "threshold_std": cfg.spike_std,
            "rows_with_any": round(float(any_spike.mean()), 5),
            "rate_by_event": rate_by_event(any_spike, 5),
        },
    }
