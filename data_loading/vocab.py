"""Fixed mapping between event names and class ids 0..C-1."""

from dataclasses import dataclass
from typing import Iterable, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EventVocab:
    classes: Tuple[str, ...]

    @classmethod
    def from_events(cls, events: Iterable[str]) -> "EventVocab":
        unique = sorted({str(e) for e in events if pd.notna(e)})
        if not unique:
            raise ValueError("Cannot build an event vocabulary from an empty column")
        return cls(classes=tuple(unique))

    @property
    def size(self) -> int:
        return len(self.classes)

    def encode(self, events) -> np.ndarray:
        """Map event names to ids; raises on names outside the vocabulary."""
        lookup = {name: i for i, name in enumerate(self.classes)}
        values = pd.Series(events, dtype="object")
        ids = values.map(lookup)
        if ids.isna().any():
            unknown = sorted(set(values[ids.isna()].astype(str)))
            raise ValueError(f"Events not in vocabulary: {unknown[:10]}")
        return ids.to_numpy(dtype=np.int64)

    def decode(self, ids) -> np.ndarray:
        return np.asarray(self.classes, dtype=object)[np.asarray(ids, dtype=np.int64)]
