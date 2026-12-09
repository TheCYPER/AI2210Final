"""Sequence view: the last W rows before each cutoff, gathered lazily.

Row-level arrays are built once for the whole frame; `SequenceInput.batch`
gathers left-padded windows for any subset of samples, so 1M+ samples never
have to be materialised as (n, W, F) tensors. Used by temporal models
(Markov, RNN/Transformer/TCN, ...).

Conventions: event ids are vocab id + 1, categorical ids are code + 2
(0 = padding, 1 = unseen category); numerics are standardised with
training statistics and NaN -> 0 (see `num_missing`).
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from data_loading.samples import START_COL, SampleSet
from representations.base import RepresentationContext

PAD = 0


@dataclass(frozen=True)
class SequenceMeta:
    n_events: int  # including the padding id 0
    cat_cardinalities: Tuple[int, ...]
    n_numeric: int


@dataclass(frozen=True)
class SequenceInput:
    events: np.ndarray  # (N_rows,) int64
    cats: np.ndarray  # (N_rows, n_cat) int64
    nums: np.ndarray  # (N_rows, n_num) float32
    num_missing: np.ndarray  # (N_rows, n_num) bool
    log_dt: np.ndarray  # (N_rows,) float32, log1p of the gap to the previous row
    rows: np.ndarray  # (n,) cutoff rows
    starts: np.ndarray  # (n,) sequence start rows
    y: Optional[np.ndarray]
    meta: SequenceMeta

    def __len__(self) -> int:
        return len(self.rows)

    def batch(self, sample_idx: np.ndarray, window: int) -> Dict[str, np.ndarray]:
        """Left-padded windows ending at each cutoff row (last column = cutoff)."""
        idx = np.asarray(sample_idx)
        positions = self.rows[idx][:, None] + np.arange(-window + 1, 1)[None, :]
        mask = positions >= self.starts[idx][:, None]
        safe = np.where(mask, positions, 0)
        out = {
            "events": np.where(mask, self.events[safe], PAD),
            "cats": np.where(mask[..., None], self.cats[safe], PAD),
            "nums": np.where(mask[..., None], self.nums[safe], 0.0).astype(np.float32),
            "num_missing": np.where(mask[..., None], self.num_missing[safe], False),
            "log_dt": np.where(mask, self.log_dt[safe], 0.0).astype(np.float32),
            # 1-based position of the row in its sequence: the cutoff row holds the prefix length.
            "pos": np.where(mask, positions - self.starts[idx][:, None] + 1, PAD),
            "mask": mask,
        }
        if self.y is not None:
            out["y"] = self.y[idx]
        return out


class SequenceRepresentation:
    kind = "sequence"

    def __init__(self, ctx: RepresentationContext):
        self.ctx = ctx
        self.categories_: Optional[Dict[str, pd.Index]] = None
        self.mean_: Optional[np.ndarray] = None
        self.std_: Optional[np.ndarray] = None

    @property
    def _cat_cols(self):
        return [c for c in self.ctx.spec.categorical if c != self.ctx.columns.event]

    @property
    def _num_cols(self):
        return list(self.ctx.spec.numeric) if self.ctx.sequence.include_numeric else []

    def fit(self, samples: SampleSet) -> "SequenceRepresentation":
        # Windows show every history row, so learn statistics from all rows of
        # the training sequences (not only cutoff rows) — still train-only.
        starts = samples.frame[START_COL].to_numpy()
        rows = samples.frame[np.isin(starts, np.unique(samples.starts))]
        self.categories_ = {c: pd.Index(rows[c].dropna().astype(str).unique()) for c in self._cat_cols}
        nums = rows[self._num_cols].to_numpy(dtype=np.float64)
        nums = np.where(np.isfinite(nums), nums, np.nan)
        self.mean_ = np.nan_to_num(np.nanmean(nums, axis=0)) if nums.size else np.zeros(0)
        std = np.nanstd(nums, axis=0) if nums.size else np.ones(0)
        self.std_ = np.where(np.isfinite(std) & (std > 0), std, 1.0)
        return self

    def _encode_cats(self, frame: pd.DataFrame) -> np.ndarray:
        if not self._cat_cols:
            return np.zeros((len(frame), 0), dtype=np.int64)
        codes = [
            pd.Categorical(frame[c].astype(str), categories=self.categories_[c]).codes.astype(np.int64) + 2
            for c in self._cat_cols
        ]
        return np.stack(codes, axis=1)

    def transform(self, samples: SampleSet) -> SequenceInput:
        if self.categories_ is None:
            raise RuntimeError("SequenceRepresentation.transform called before fit")
        frame, cols = samples.frame, self.ctx.columns
        raw = frame[self._num_cols].to_numpy(dtype=np.float64)
        raw = np.where(np.isfinite(raw), raw, np.nan)
        scaled = (raw - self.mean_) / self.std_
        gaps = frame.groupby(cols.sequence_id, sort=False)[cols.timestamp].diff().fillna(0.0)
        cat_cards = tuple(len(self.categories_[c]) + 2 for c in self._cat_cols)
        return SequenceInput(
            events=self.ctx.vocab.encode(frame[cols.event].to_numpy()) + 1,
            cats=self._encode_cats(frame),
            nums=np.nan_to_num(scaled).astype(np.float32),
            num_missing=np.isnan(scaled),
            log_dt=np.log1p(gaps.clip(lower=0).to_numpy()).astype(np.float32),
            rows=samples.rows,
            starts=samples.starts,
            y=samples.y,
            meta=SequenceMeta(self.ctx.vocab.size + 1, cat_cards, len(self._num_cols)),
        )
