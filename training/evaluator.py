"""
Final evaluation on the provided test set.

Refit the chosen configuration on all training sequences (models that need
early stopping keep `early_stopping_fraction` of them aside), predict the
last row of each *unlabelled* test prefix, and only then read the label file
to score. Test labels are never used for training, tuning or model selection.
"""

import logging
from typing import Any, Dict

import joblib
import pandas as pd

from analysis.error_analyzer import run_error_analysis
from configs.config import Config
from training.pipeline import fit_on_sequences, labels_for_test_prefixes, prepare_test, prepare_train
from training.reporting import run_header, save_run
from utils.metrics import compute_metrics

logger = logging.getLogger("training.evaluator")


class Evaluator:
    def __init__(self, config: Config):
        self.config = config

    def run(self) -> Dict[str, Any]:
        cfg = self.config
        prepared = prepare_train(cfg)
        fitted = fit_on_sequences(cfg, prepared, prepared.sequence_ids(cfg.columns.sequence_id))
        test = prepare_test(cfg, prepared.vocab)
        proba = fitted.predict_proba(test)

        y_true = labels_for_test_prefixes(cfg, prepared.vocab, test.sequence_ids)
        result = {
            **run_header(cfg, "test"),
            "test": compute_metrics(y_true, proba),
            "model_report": fitted.model.report(),
        }
        logger.info("Test log loss %.4f", result["test"]["log_loss"])
        save_run(cfg, result)

        model = cfg.models.model_type
        # Final-model error analysis on the test set (reporting only, never used for selection).
        run_error_analysis(
            y_true=y_true,
            y_proba=proba,
            class_names=prepared.vocab.classes,
            out_dir=f"{cfg.paths.analysis_dir}/test_{model}",
        )
        predictions = pd.DataFrame(proba, columns=list(prepared.vocab.classes))
        predictions.insert(0, cfg.columns.sequence_id, test.sequence_ids)
        predictions.insert(1, "predicted_next_event", prepared.vocab.decode(proba.argmax(axis=1)))
        pred_path = f"{cfg.paths.predictions_dir}/test_{model}.csv"
        predictions.to_csv(pred_path, index=False)
        joblib.dump(fitted, f"{cfg.paths.models_dir}/final_{model}.joblib")
        logger.info("Test predictions saved to %s", pred_path)
        return result
