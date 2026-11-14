"""Grouped K-fold cross-validation with out-of-fold predictions.

Every fold re-fits the representation (scalers, encoders, ...) and the model
on its own training sequences only, so no statistic leaks across folds.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from analysis.error_analyzer import run_error_analysis
from configs.config import Config
from data_loading import kfold_splits
from training.pipeline import eval_samples, fit_pipeline, prepare_train, train_samples
from training.reporting import run_header, save_run
from utils.metrics import compute_metrics

logger = logging.getLogger("training.cross_validator")


class CrossValidator:
    def __init__(self, config: Config):
        self.config = config

    def run(self) -> Dict[str, Any]:
        cfg = self.config
        prepared = prepare_train(cfg)
        folds = kfold_splits(
            prepared.sequence_ids(cfg.columns.sequence_id), cfg.validation.n_folds, cfg.validation.seed
        )
        fold_metrics: List[Dict[str, Any]] = []
        oof_rows, oof_y, oof_proba = [], [], []
        for i, (train_ids, val_ids) in enumerate(folds):
            train = train_samples(prepared, cfg, train_ids)
            val = eval_samples(prepared, cfg, val_ids)
            fitted = fit_pipeline(cfg, prepared, train, val)
            proba = fitted.predict_proba(val)
            metrics = compute_metrics(val.y, proba)
            fold_metrics.append(metrics)
            oof_rows.append(val.rows)
            oof_y.append(val.y)
            oof_proba.append(proba)
            logger.info("Fold %d/%d log loss %.4f", i + 1, len(folds), metrics["log_loss"])

        scores = np.array([m["log_loss"] for m in fold_metrics])
        result = {
            **run_header(cfg, "cv"),
            "n_folds": len(folds),
            "log_loss_mean": float(scores.mean()),
            "log_loss_std": float(scores.std()),
            "log_loss_per_fold": scores.tolist(),
            "accuracy_mean": float(np.mean([m["accuracy"] for m in fold_metrics])),
            "folds": fold_metrics,
        }
        logger.info("CV log loss %.4f +/- %.4f", result["log_loss_mean"], result["log_loss_std"])
        save_run(cfg, result)
        self._save_oof(prepared, np.concatenate(oof_rows), np.concatenate(oof_y), np.concatenate(oof_proba))
        return result

    def _save_oof(self, prepared, rows: np.ndarray, y: np.ndarray, proba: np.ndarray) -> None:
        cfg = self.config
        oof_dir = Path(cfg.paths.output_dir) / "oof"
        oof_dir.mkdir(parents=True, exist_ok=True)
        path = oof_dir / f"{cfg.models.model_type}.npz"
        np.savez_compressed(path, rows=rows, y_true=y, y_proba=proba)
        logger.info("OOF predictions saved to %s", path)
        run_error_analysis(
            y_true=y,
            y_proba=proba,
            class_names=prepared.vocab.classes,
            out_dir=f"{cfg.paths.analysis_dir}/{cfg.models.model_type}",
        )
