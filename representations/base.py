"""Shared types for representations (how a model sees a sample)."""

from dataclasses import dataclass
from typing import Optional, Protocol, Tuple

import numpy as np

from configs.config import ColumnConfig, SequenceConfig
from data_loading.samples import SampleSet
from data_loading.vocab import EventVocab
from feature_engineering.row_features import FeatureSpec


@dataclass(frozen=True)
class RepresentationContext:
    spec: FeatureSpec
    columns: ColumnConfig
    vocab: EventVocab
    sequence: SequenceConfig


@dataclass(frozen=True)
class TabularInput:
    """One feature vector per sample."""

    X: np.ndarray  # (n, d) float32
    y: Optional[np.ndarray]  # (n,) int64
    feature_names: Tuple[str, ...] = ()  # one per column of X (e.g. for importances)

    def __len__(self) -> int:
        return len(self.X)


class Representation(Protocol):
    """Fit learned statistics on training samples only, then transform any split."""

    kind: str

    def fit(self, samples: SampleSet) -> "Representation": ...

    def transform(self, samples: SampleSet): ...
