"""Gradient-boosted trees (LightGBM) on causal tabular history features.

The classical model of the project: it sees one vector per cutoff, built by
the feature groups in feature_engineering/row_features.py (lags, gaps, window
counts, time since each event, rolling sensors). History therefore enters
only through hand-crafted features, which is the contrast with the deep
sequence models.

Params are LightGBM booster params plus three fit-loop keys:
  n_estimators            maximum boosting rounds
  early_stopping_rounds   stop when the stopping set's log loss stalls
  log_every               log the stopping-set loss every N rounds (0 = off)
"""

import logging
import re
from typing import Any, Dict, Tuple

import numpy as np

from modeling.base_model import BaseModel

logger = logging.getLogger("modeling.lgbm")

FIT_KEYS = ("n_estimators", "early_stopping_rounds", "log_every")
TOP_FEATURES = 30


def _safe_names(names: Tuple[str, ...], width: int) -> list:
    """LightGBM rejects some characters (and duplicates); keep names readable and unique."""
    if len(names) != width:
        return [f"f{i}" for i in range(width)]
    safe, seen = [], set()
    for i, name in enumerate(names):
        clean = re.sub(r"[^0-9A-Za-z_]+", "_", name)
        if clean in seen:
            clean = f"{clean}_{i}"
        seen.add(clean)
        safe.append(clean)
    return safe


class LGBMModel(BaseModel):
    input_kind = "tabular"
    uses_validation = True

    def _booster_params(self) -> Dict[str, Any]:
        params = {k: v for k, v in self.params.items() if k not in FIT_KEYS}
        return {
            "objective": "multiclass",
            "num_class": self.n_classes,
            "metric": "multi_logloss",
            "verbosity": -1,
            "seed": int(self.training.seed),
            **params,
        }

    def fit(self, train, val=None) -> "LGBMModel":
        import lightgbm as lgb

        if train.y is None:
            raise ValueError("LGBMModel.fit needs labelled samples")
        rounds = int(self.params.get("n_estimators", 1000))
        names = _safe_names(train.feature_names, train.X.shape[1])
        dtrain = lgb.Dataset(train.X, label=train.y, feature_name=names, free_raw_data=True)
        valid_sets, callbacks = [], []
        log_every = int(self.params.get("log_every", 50))
        if val is not None:
            valid_sets.append(lgb.Dataset(val.X, label=val.y, reference=dtrain))
            callbacks.append(lgb.early_stopping(int(self.params.get("early_stopping_rounds", 50)), verbose=False))
            if log_every > 0:  # log_evaluation reports the stopping set only
                lgb.register_logger(logger)
                callbacks.append(lgb.log_evaluation(log_every))
        else:
            logger.warning("No early-stopping set: boosting all %d rounds", rounds)
        self.booster_ = lgb.train(
            self._booster_params(), dtrain, num_boost_round=rounds, valid_sets=valid_sets, callbacks=callbacks
        )
        self.best_iteration_ = int(self.booster_.best_iteration or self.booster_.current_iteration())
        self.feature_names_ = list(train.feature_names) if len(train.feature_names) == len(names) else names
        self.is_fitted_ = True
        return self

    def predict_proba(self, data) -> np.ndarray:
        self._check_fitted()
        proba = self.booster_.predict(data.X, num_iteration=self.best_iteration_)
        return np.asarray(proba, dtype=np.float64).reshape(len(data.X), self.n_classes)

    def report(self) -> Dict[str, Any]:
        self._check_fitted()
        gain = self.booster_.feature_importance(importance_type="gain", iteration=self.best_iteration_)
        total = float(gain.sum()) or 1.0
        order = np.argsort(gain)[::-1][:TOP_FEATURES]
        return {
            "best_iteration": self.best_iteration_,
            "top_gain_features": {self.feature_names_[i]: round(float(gain[i]) / total, 4) for i in order},
        }
