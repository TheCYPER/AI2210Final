"""
Final evaluation on the provided test set.

Refit the chosen configuration on all training sequences (models that need
early stopping keep `final_fit_val_fraction` of sequences aside), then score
the last row of each test prefix. Test labels are only used for scoring —
never for training, tuning or model selection.
"""

import logging
from typing import Any, Dict

import joblib
import pandas as pd

from configs.config import Config
from data_loading import holdout_split
from modeling import model_class
from training.pipeline import eval_samples, fit_pipeline, prepare_test, prepare_train, train_samples
from training.reporting import run_header, save_run
from utils.metrics import compute_metrics

logger = logging.getLogger("training.evaluator")


class Evaluator:
    def __init__(self, config: Config):
        self.config = config

    def _fit_on_all_train(self, prepared):
        cfg = self.config
        all_ids = prepared.sequence_ids(cfg.columns.sequence_id)
        if model_class(cfg.models.model_type).uses_validation:
            fit_ids, stop_ids = holdout_split(all_ids, cfg.training.final_fit_val_fraction, cfg.validation.seed)
            return fit_pipeline(cfg, prepared, train_samples(prepared, cfg, fit_ids), eval_samples(prepared, cfg, stop_ids))
        return fit_pipeline(cfg, prepared, train_samples(prepared, cfg, all_ids))

    def run(self) -> Dict[str, Any]:
        cfg = self.config
        prepared = prepare_train(cfg)
        fitted = self._fit_on_all_train(prepared)
        test = prepare_test(cfg, prepared.vocab)
        proba = fitted.predict_proba(test)
        result = {**run_header(cfg, "test"), "test": compute_metrics(test.y, proba)}
        logger.info("Test log loss %.4f", result["test"]["log_loss"])
        save_run(cfg, result)

        model = cfg.models.model_type
        predictions = pd.DataFrame(proba, columns=list(prepared.vocab.classes))
        predictions.insert(0, cfg.columns.sequence_id, test.sequence_ids)
        predictions.insert(1, "predicted_next_event", prepared.vocab.decode(proba.argmax(axis=1)))
        pred_path = f"{cfg.paths.predictions_dir}/test_{model}.csv"
        predictions.to_csv(pred_path, index=False)
        joblib.dump(fitted, f"{cfg.paths.models_dir}/final_{model}.joblib")
        logger.info("Test predictions saved to %s", pred_path)
        return result
