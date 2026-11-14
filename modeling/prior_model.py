"""History-free reference models: uniform and class-frequency prior."""

import numpy as np

from modeling.base_model import BaseModel


class UniformModel(BaseModel):
    """Equal probability for every class (reference log loss = log C)."""

    input_kind = "sequence"
    supports_generation = True

    def fit(self, train, val=None) -> "UniformModel":
        self.is_fitted_ = True
        return self

    def _uniform(self, n: int) -> np.ndarray:
        return np.full((n, self.n_classes), 1.0 / self.n_classes)

    def predict_proba(self, data) -> np.ndarray:
        self._check_fitted()
        return self._uniform(len(data))

    def next_event_proba(self, history: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return self._uniform(len(history))


class PriorModel(BaseModel):
    """Training-set frequency of the next event, ignoring the history."""

    input_kind = "sequence"
    supports_generation = True

    def fit(self, train, val=None) -> "PriorModel":
        if train.y is None:
            raise ValueError("PriorModel.fit needs labelled samples")
        smoothing = float(self.params.get("smoothing", 1.0))
        counts = np.bincount(train.y, minlength=self.n_classes) + smoothing
        self.prior_ = counts / counts.sum()
        self.is_fitted_ = True
        return self

    def predict_proba(self, data) -> np.ndarray:
        self._check_fitted()
        return np.tile(self.prior_, (len(data), 1))

    def next_event_proba(self, history: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return np.tile(self.prior_, (len(history), 1))
