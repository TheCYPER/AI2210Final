"""Multinomial logistic regression on tabular features (course template baseline)."""

import numpy as np
from sklearn.linear_model import LogisticRegression

from modeling.base_model import BaseModel, expand_proba


class LogRegModel(BaseModel):
    input_kind = "tabular"

    def fit(self, train, val=None) -> "LogRegModel":
        if train.y is None:
            raise ValueError("LogRegModel.fit needs labelled samples")
        self.model_ = LogisticRegression(**self.params).fit(train.X, train.y)
        self.is_fitted_ = True
        return self

    def predict_proba(self, data) -> np.ndarray:
        self._check_fitted()
        proba = self.model_.predict_proba(data.X)
        return expand_proba(proba, self.model_.classes_, self.n_classes)
