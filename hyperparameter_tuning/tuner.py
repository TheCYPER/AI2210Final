"""
Optuna tuner that minimises validation log loss for the active model.

Search spaces live in configs/config.py TuningConfig.search_spaces. Data is
prepared once; each trial derives a new Config via `with_model` and runs the
same grouped holdout (or grouped K-fold if `use_cv`) as the normal pipeline.
"""

import logging
from typing import Any, Dict, List, Tuple

import numpy as np

from configs.config import Config
from data_loading import holdout_split, kfold_splits
from training.pipeline import PreparedData, eval_samples, fit_pipeline, prepare_train, train_samples
from training.reporting import run_header
from utils.io import save_json
from utils.metrics import log_loss

logger = logging.getLogger("tuning")


def sample_params(trial, space: Dict[str, Tuple[Any, ...]]) -> Dict[str, Any]:
    params: Dict[str, Any] = {}
    for name, spec in space.items():
        kind = spec[0]
        if kind == "int":
            params[name] = trial.suggest_int(name, spec[1], spec[2])
        elif kind == "float":
            params[name] = trial.suggest_float(name, spec[1], spec[2])
        elif kind == "log_float":
            params[name] = trial.suggest_float(name, spec[1], spec[2], log=True)
        elif kind == "categorical":
            params[name] = trial.suggest_categorical(name, list(spec[1]))
        else:
            raise ValueError(f"Unknown search-space kind '{kind}' for '{name}'")
    return params


class OptunaTuner:
    def __init__(self, config: Config):
        self.config = config
        model = config.models.model_type
        if model not in config.tuning.search_spaces:
            raise ValueError(f"No search space for model '{model}' in TuningConfig.search_spaces")
        self.space = config.tuning.search_spaces[model]

    def _splits(self, prepared: PreparedData) -> List[Tuple[np.ndarray, np.ndarray]]:
        cfg = self.config
        ids = prepared.sequence_ids(cfg.columns.sequence_id)
        if cfg.tuning.use_cv:
            return kfold_splits(ids, cfg.validation.n_folds, cfg.validation.seed)
        return [holdout_split(ids, cfg.validation.holdout_fraction, cfg.validation.seed)]

    def _objective(self, trial, prepared: PreparedData, splits) -> float:
        params = sample_params(trial, self.space)
        trial_cfg = self.config.with_model(self.config.models.model_type, params)
        scores = []
        for step, (train_ids, val_ids) in enumerate(splits):
            val = eval_samples(prepared, trial_cfg, val_ids)
            fitted = fit_pipeline(trial_cfg, prepared, train_samples(prepared, trial_cfg, train_ids), val)
            scores.append(log_loss(val.y, fitted.predict_proba(val)))
            trial.report(float(np.mean(scores)), step=step)
            if trial.should_prune():
                import optuna

                raise optuna.TrialPruned()
        return float(np.mean(scores))

    def tune(self) -> Dict[str, Any]:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        cfg = self.config
        prepared = prepare_train(cfg)
        splits = self._splits(prepared)
        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=cfg.validation.seed),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5),
        )

        def _progress(study, trial):
            complete = any(t.state.name == "COMPLETE" for t in study.trials)
            best = study.best_value if complete else float("nan")
            logger.info("trial %d state=%s value=%s best=%.4f", trial.number + 1, trial.state.name, trial.value, best)

        study.optimize(
            lambda t: self._objective(t, prepared, splits),
            n_trials=cfg.tuning.n_trials,
            timeout=cfg.tuning.timeout,
            callbacks=[_progress],
        )
        result = {
            **run_header(cfg, "tune"),
            "best_params": study.best_params,
            "best_log_loss": study.best_value,
            "n_trials": len(study.trials),
            "trials": [{"params": t.params, "value": t.value, "state": t.state.name} for t in study.trials],
        }
        path = save_json(result, f"{cfg.paths.metrics_dir}/tune_{cfg.models.model_type}.json")
        logger.info("Best log loss %.4f with %s (saved to %s)", study.best_value, study.best_params, path)
        return result
