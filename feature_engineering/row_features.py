"""
Causal row-level feature groups.

Each group is a function `(frame, ctx) -> GroupOutput` registered in
FEATURE_GROUPS. A group may only use rows <= t of the same sequence to build
the features of row t (shift with positive lags, cumulative sums, forward
fills). That makes features computed on a test prefix identical to features
of the same row inside a full sequence — tests/test_row_features.py checks it.

To add a feature group: write a function below, register it in
FEATURE_GROUPS, and enable it via `FeatureConfig.groups` (or `--features`).
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, Tuple

import numpy as np
import pandas as pd

from configs.config import SENSOR_COLUMNS, ColumnConfig, FeatureConfig
from data_loading.vocab import EventVocab

START_TOKEN = "__START__"


@dataclass(frozen=True)
class FeatureContext:
    columns: ColumnConfig
    features: FeatureConfig
    vocab: EventVocab


@dataclass(frozen=True)
class FeatureSpec:
    """Names of the model-facing feature columns, split by type."""

    numeric: Tuple[str, ...] = ()
    categorical: Tuple[str, ...] = ()

    def merge(self, other: "FeatureSpec") -> "FeatureSpec":
        def _union(a, b):
            return tuple(dict.fromkeys(a + b))

        return FeatureSpec(_union(self.numeric, other.numeric), _union(self.categorical, other.categorical))

    def without(self, dropped) -> "FeatureSpec":
        drop = set(dropped)
        return FeatureSpec(
            tuple(c for c in self.numeric if c not in drop),
            tuple(c for c in self.categorical if c not in drop),
        )


@dataclass(frozen=True)
class GroupOutput:
    new_columns: Dict[str, np.ndarray] = field(default_factory=dict)
    spec: FeatureSpec = field(default_factory=FeatureSpec)


def _seq_keys(frame: pd.DataFrame, ctx: FeatureContext) -> np.ndarray:
    return frame[ctx.columns.sequence_id].to_numpy()


def _window_sum(values: pd.DataFrame, keys: np.ndarray, window: int) -> pd.DataFrame:
    """Sum over the last `window` rows (inclusive) within each sequence."""
    cumulative = values.groupby(keys, sort=False).cumsum()
    lagged = cumulative.groupby(keys, sort=False).shift(window).fillna(0.0)
    return cumulative - lagged


def current_row(frame: pd.DataFrame, ctx: FeatureContext) -> GroupOutput:
    """Raw columns of the current row (the course template baseline)."""
    return GroupOutput(spec=FeatureSpec(ctx.columns.numeric, ctx.columns.categorical))


def event_lags(frame: pd.DataFrame, ctx: FeatureContext) -> GroupOutput:
    """Event types of the previous k rows (k = FeatureConfig.lag_k)."""
    grouped = frame.groupby(ctx.columns.sequence_id, sort=False)[ctx.columns.event]
    cols = {
        f"event_lag_{i}": grouped.shift(i).fillna(START_TOKEN).to_numpy()
        for i in range(1, ctx.features.lag_k + 1)
    }
    return GroupOutput(cols, FeatureSpec(categorical=tuple(cols)))


def time_gaps(frame: pd.DataFrame, ctx: FeatureContext) -> GroupOutput:
    """Inter-arrival gaps and the recent event rate."""
    keys = _seq_keys(frame, ctx)
    ts = frame[ctx.columns.timestamp]
    dt = ts.groupby(keys, sort=False).diff()
    window = ctx.features.window
    span = ts - ts.groupby(keys, sort=False).shift(window)
    first_ts = ts.groupby(keys, sort=False).transform("first")
    pos = frame.groupby(ctx.columns.sequence_id, sort=False).cumcount()
    fallback = (ts - first_ts) / pos.where(pos > 0)
    cols = {"dt": dt.to_numpy(), f"dt_mean_w{window}": (span / window).fillna(fallback).to_numpy()}
    for i in range(1, ctx.features.lag_k):
        cols[f"dt_lag_{i}"] = dt.groupby(keys, sort=False).shift(i).to_numpy()
    return GroupOutput(cols, FeatureSpec(numeric=tuple(cols)))


def _class_fractions(frame: pd.DataFrame, ctx: FeatureContext, window: int) -> Dict[str, np.ndarray]:
    """Per event type: its share among the last `window` events (inclusive), as frac_w<window>_<type>."""
    keys = _seq_keys(frame, ctx)
    codes = ctx.vocab.encode(frame[ctx.columns.event].to_numpy())
    onehot = pd.DataFrame(np.eye(ctx.vocab.size, dtype=np.float32)[codes], columns=ctx.vocab.classes)
    counts = _window_sum(onehot, keys, window)
    seen = np.minimum(frame.groupby(ctx.columns.sequence_id, sort=False).cumcount().to_numpy() + 1, window)
    return {f"frac_w{window}_{e}": (counts[e].to_numpy() / seen) for e in ctx.vocab.classes}


def window_event_counts(frame: pd.DataFrame, ctx: FeatureContext) -> GroupOutput:
    """Fraction of each event type among the last W events (inclusive)."""
    cols = _class_fractions(frame, ctx, ctx.features.window)
    return GroupOutput(cols, FeatureSpec(numeric=tuple(cols)))


def multi_window_event_counts(frame: pd.DataFrame, ctx: FeatureContext) -> GroupOutput:
    """The same class shares over several windows (FeatureConfig.count_windows).

    One window gives a tree only one length of memory. Shares over a short and
    a long window as well let it tell what happened just now from what has been
    going on for a while.
    """
    windows = tuple(ctx.features.count_windows)
    if not windows or min(windows) < 1 or len(set(windows)) != len(windows):
        raise ValueError(f"count_windows must be distinct positive row counts, got {windows}")
    cols: Dict[str, np.ndarray] = {}
    for window in windows:
        cols.update(_class_fractions(frame, ctx, int(window)))
    return GroupOutput(cols, FeatureSpec(numeric=tuple(cols)))


def time_since_event(frame: pd.DataFrame, ctx: FeatureContext) -> GroupOutput:
    """Time since the latest occurrence of each event type (0 if current row)."""
    keys = _seq_keys(frame, ctx)
    ts = frame[ctx.columns.timestamp]
    events = frame[ctx.columns.event]
    since_start = ts - ts.groupby(keys, sort=False).transform("first")
    cols = {}
    for e in ctx.vocab.classes:
        last_seen = ts.where(events == e).groupby(keys, sort=False).ffill()
        # Never seen yet: use time since sequence start as a lower bound.
        cols[f"since_{e}"] = (ts - last_seen).fillna(since_start).to_numpy()
    return GroupOutput(cols, FeatureSpec(numeric=tuple(cols)))


def sensor_rolling(frame: pd.DataFrame, ctx: FeatureContext) -> GroupOutput:
    """Rolling mean of each sensor over W rows and the current deviation from it."""
    keys = _seq_keys(frame, ctx)
    window = ctx.features.window
    sensors = [c for c in SENSOR_COLUMNS if c in frame.columns and c not in ctx.columns.drop]
    values = frame[sensors]
    sums = _window_sum(values.fillna(0.0), keys, window)
    counts = _window_sum(values.notna().astype(np.float32), keys, window)
    means = sums / counts.where(counts > 0)
    cols = {}
    for c in sensors:
        cols[f"{c}_roll_mean"] = means[c].to_numpy()
        cols[f"{c}_dev"] = (values[c] - means[c]).to_numpy()
    return GroupOutput(cols, FeatureSpec(numeric=tuple(cols)))


FEATURE_GROUPS: Dict[str, Callable[[pd.DataFrame, FeatureContext], GroupOutput]] = {
    "current": current_row,
    "lags": event_lags,
    "time_gaps": time_gaps,
    "window_counts": window_event_counts,
    "multi_window_counts": multi_window_event_counts,
    "time_since": time_since_event,
    "sensor_rolling": sensor_rolling,
}


def build_row_features(frame: pd.DataFrame, ctx: FeatureContext) -> Tuple[pd.DataFrame, FeatureSpec]:
    """Apply the configured groups; return a new frame plus the feature spec."""
    unknown = [g for g in ctx.features.groups if g not in FEATURE_GROUPS]
    if unknown:
        raise ValueError(f"Unknown feature groups {unknown}. Available: {sorted(FEATURE_GROUPS)}")
    new_columns: Dict[str, np.ndarray] = {}
    spec = FeatureSpec()
    for name in ctx.features.groups:
        out = FEATURE_GROUPS[name](frame, ctx)
        new_columns.update(out.new_columns)
        spec = spec.merge(out.spec)
    enriched = frame.assign(**new_columns) if new_columns else frame.copy()
    return enriched, spec.without(ctx.columns.drop)
