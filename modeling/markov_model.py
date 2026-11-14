"""
Order-k Markov (n-gram) next-event model with hierarchical smoothing.

order=1 is the "previous-event transition table" reference baseline. Higher
orders back off smoothly to lower ones:

    p_k(c | h) = (count(h, c) + alpha * p_{k-1}(c | h')) / (count(h) + alpha)

where h' drops the oldest event of h, and p_0 is the Laplace-smoothed class
prior. The model only uses event identities, so it can also drive the
autoregressive rollouts in generation/.
"""

from typing import List

import numpy as np

from modeling.base_model import BaseModel

MAX_ORDER = 5
CHUNK = 200_000


class MarkovModel(BaseModel):
    input_kind = "sequence"
    supports_generation = True

    @property
    def order(self) -> int:
        order = int(self.params.get("order", 1))
        if not 1 <= order <= MAX_ORDER:
            raise ValueError(f"Markov order must be in [1, {MAX_ORDER}], got {order}")
        return order

    @property
    def alpha(self) -> float:
        alpha = float(self.params.get("alpha", 1.0))
        if alpha <= 0:
            raise ValueError(f"Markov alpha must be > 0, got {alpha}")
        return alpha

    def _codes(self, context: np.ndarray, order: int) -> np.ndarray:
        """Integer code of the last `order` events (ids+1, 0 = before start)."""
        base = self.n_classes + 1
        recent = context[:, -order:] if order else context[:, :0]
        weights = base ** np.arange(order - 1, -1, -1, dtype=np.int64)
        return recent.astype(np.int64) @ weights

    def fit(self, train, val=None) -> "MarkovModel":
        if train.y is None:
            raise ValueError("MarkovModel.fit needs labelled samples")
        order, n_classes = self.order, self.n_classes
        context = train.batch(np.arange(len(train)), order)["events"]
        counts: List[np.ndarray] = [np.bincount(train.y, minlength=n_classes).astype(np.float64)]
        for o in range(1, order + 1):
            n_ctx = (n_classes + 1) ** o
            flat = self._codes(context, o) * n_classes + train.y
            counts.append(np.bincount(flat, minlength=n_ctx * n_classes).reshape(n_ctx, n_classes).astype(np.float64))
        self.counts_ = counts
        self.is_fitted_ = True
        return self

    def _proba_from_context(self, context: np.ndarray) -> np.ndarray:
        prior = (self.counts_[0] + 1.0) / (self.counts_[0].sum() + self.n_classes)
        proba = np.tile(prior, (len(context), 1))
        for o in range(1, self.order + 1):
            cnt = self.counts_[o][self._codes(context, o)]
            proba = (cnt + self.alpha * proba) / (cnt.sum(axis=1, keepdims=True) + self.alpha)
        return proba

    def predict_proba(self, data) -> np.ndarray:
        self._check_fitted()
        parts = [
            self._proba_from_context(data.batch(np.arange(i, min(i + CHUNK, len(data))), self.order)["events"])
            for i in range(0, len(data), CHUNK)
        ]
        return np.concatenate(parts) if parts else np.zeros((0, self.n_classes))

    def next_event_proba(self, history: np.ndarray) -> np.ndarray:
        self._check_fitted()
        hist = np.asarray(history, dtype=np.int64) + 1  # to the ids+1 convention
        k = self.order
        if hist.shape[1] < k:
            hist = np.pad(hist, ((0, 0), (k - hist.shape[1], 0)))  # 0 = before start
        return self._proba_from_context(hist[:, -k:])
