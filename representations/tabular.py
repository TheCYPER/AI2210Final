"""Tabular view: the features of the cutoff row -> one vector per sample.

Used by classical models (logistic regression, gradient boosting, MLP on
hand-crafted history features). History enters only through the causal
feature groups computed in feature_engineering/row_features.py.
"""

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data_loading.samples import SampleSet
from representations.base import RepresentationContext, TabularInput

MISSING = "__MISSING__"


class TabularRepresentation:
    kind = "tabular"

    def __init__(self, ctx: RepresentationContext):
        self.ctx = ctx
        self.transformer_: Optional[ColumnTransformer] = None

    def _select(self, samples: SampleSet) -> pd.DataFrame:
        spec = self.ctx.spec
        rows = samples.frame.iloc[samples.rows]
        cats = rows[list(spec.categorical)].fillna(MISSING).astype(str)
        nums = rows[list(spec.numeric)].astype(np.float64).replace([np.inf, -np.inf], np.nan)
        return pd.concat([cats, nums], axis=1)

    def _build(self) -> ColumnTransformer:
        spec = self.ctx.spec
        transformers = []
        if spec.categorical:
            transformers.append(
                ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(spec.categorical))
            )
        if spec.numeric:
            numeric = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
            transformers.append(("numeric", numeric, list(spec.numeric)))
        if not transformers:
            raise ValueError("Tabular representation needs at least one feature column")
        return ColumnTransformer(transformers, remainder="drop")

    def fit(self, samples: SampleSet) -> "TabularRepresentation":
        self.transformer_ = self._build().fit(self._select(samples))
        return self

    def transform(self, samples: SampleSet) -> TabularInput:
        if self.transformer_ is None:
            raise RuntimeError("TabularRepresentation.transform called before fit")
        X = self.transformer_.transform(self._select(samples)).astype(np.float32)
        names = tuple(str(n) for n in self.transformer_.get_feature_names_out())
        return TabularInput(X=X, y=samples.y, feature_names=names)
