"""Single grouped holdout run: fast loop for day-to-day model development."""

import logging
import time
from typing import Any, Dict

import joblib

from analysis.error_analyzer import run_error_analysis
from configs.config import Config
from data_loading import holdout_split
from training.pipeline import eval_samples, fit_on_sequences, prepare_train, train_samples
from training.predictions import predictions_path, run_fingerprint, save_holdout_predictions
from training.reporting import run_header, save_run
from utils.metrics import compute_metrics

logger = logging.getLogger("training.trainer")

TRAIN_EVAL_SAMPLES_PER_SEQ = 5  # in-range training cutoffs used to gauge overfitting


class Trainer:
    """load -> grouped 80/20 split -> fit -> validation log loss -> save."""

    def __init__(self, config: Config):
        self.config = config

    def run(self) -> Dict[str, Any]:
        cfg = self.config
        prepared = prepare_train(cfg)
        train_ids, val_ids = holdout_split(
            prepared.sequence_ids(cfg.columns.sequence_id), cfg.validation.holdout_fraction, cfg.validation.seed
        )
        train = train_samples(prepared, cfg, train_ids)
        val = eval_samples(prepared, cfg, val_ids)
        logger.info("Holdout: %d train seqs / %d val seqs, %d val samples", len(train_ids), len(val_ids), len(val))

        start = time.time()
        fitted = fit_on_sequences(cfg, prepared, train_ids)  # val stays untouched
        fit_seconds = time.time() - start

        train_check = eval_samples(prepared, cfg, train_ids, max_per_sequence=TRAIN_EVAL_SAMPLES_PER_SEQ)
        val_proba = fitted.predict_proba(val)
        result = {
            **run_header(cfg, "holdout"),
            "n_train_samples": len(train),
            "fit_seconds": round(fit_seconds, 1),
            "train": compute_metrics(train_check.y, fitted.predict_proba(train_check)),
            "val": compute_metrics(val.y, val_proba),
            "model_report": fitted.model.report(),
        }
        logger.info(
            "Val log loss %.4f | train log loss %.4f", result["val"]["log_loss"], result["train"]["log_loss"]
        )
        save_run(cfg, result)
        # Kept for blending (ensembling/): models are never loaded together.
        save_holdout_predictions(
            predictions_path(cfg, "holdout", cfg.prediction_name()),
            val.rows,
            val.sequence_ids,
            val.y,
            val_proba,
            prepared.vocab.classes,
            run_fingerprint(cfg),
        )
        run_error_analysis(
            y_true=val.y,
            y_proba=val_proba,
            class_names=prepared.vocab.classes,
            out_dir=f"{cfg.paths.analysis_dir}/holdout_{cfg.prediction_name()}",
        )
        model_path = f"{cfg.paths.models_dir}/holdout_{cfg.prediction_name()}.joblib"
        joblib.dump(fitted, model_path)
        logger.info("Pipeline saved to %s", model_path)
        return result
