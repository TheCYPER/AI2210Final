"""
Optuna tuner that minimises validation log loss for the active model.

Search spaces live in configs/config.py TuningConfig.search_spaces. Data is
prepared once; each trial derives a new Config via `with_model` and runs the
same grouped holdout (or grouped K-fold if `use_cv`) as the normal pipeline.

The search method is two independent choices (TuningConfig.sampler / .pruner):
  sampler  which configuration to try next
           random  independent draws from the space
           tpe     Tree-structured Parzen Estimator: models good vs bad trials
           gp      Gaussian-process Bayesian optimisation
  pruner   whether to stop a trial that is clearly behind
           none       every trial trains to the end
           median     stop when worse than the median of earlier trials at this step
           hyperband  successive halving: most trials get few epochs, the best get all

Pruning needs intermediate values. On a single holdout split a deep model
reports the log loss of its early-stopping set after every epoch (the holdout
itself stays unseen until the trial's final score); with `use_cv` the running
fold mean is reported after every fold. A model without epochs is never pruned
on a single split.
"""

import gc
import logging
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from configs.config import TUNING_PRUNERS as PRUNERS
from configs.config import TUNING_SAMPLERS as SAMPLERS
from configs.config import Config
from data_loading import holdout_split, kfold_splits
from training.pipeline import PreparedData, eval_samples, fit_on_sequences, prepare_train
from training.reporting import run_header
from utils.io import save_json
from utils.metrics import log_loss

logger = logging.getLogger("tuning")

MEDIAN_STARTUP_TRIALS = 5
HYPERBAND_REDUCTION = 3
# A broken device fails every trial within seconds; stop instead of burning the whole budget.
MAX_CONSECUTIVE_FAILURES = 3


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


def make_sampler(name: str, seed: int):
    import optuna

    if name == "tpe":
        return optuna.samplers.TPESampler(seed=seed)
    if name == "random":
        return optuna.samplers.RandomSampler(seed=seed)
    if name == "gp":
        return optuna.samplers.GPSampler(seed=seed)
    raise ValueError(f"Unknown sampler '{name}'; choose one of {SAMPLERS}")


def make_pruner(name: str, min_steps: int, max_steps: int):
    """`min_steps` steps are always granted; `max_steps` is the longest a trial can run."""
    import optuna

    if name == "none":
        return optuna.pruners.NopPruner()
    if name == "median":
        return optuna.pruners.MedianPruner(n_startup_trials=MEDIAN_STARTUP_TRIALS, n_warmup_steps=min_steps)
    if name == "hyperband":
        return optuna.pruners.HyperbandPruner(
            min_resource=min_steps, max_resource=max(max_steps, min_steps + 1), reduction_factor=HYPERBAND_REDUCTION
        )
    raise ValueError(f"Unknown pruner '{name}'; choose one of {PRUNERS}")


def _release_memory() -> None:
    """Drop what the finished trial held (a failed trial's traceback can pin GPU tensors)."""
    gc.collect()
    torch = sys.modules.get("torch")  # never import torch here: a LightGBM study must stay torch-free
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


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

    @staticmethod
    def _epoch_reporter(trial) -> Callable[[int, float], None]:
        """Report the early-stopping-set loss of each epoch and stop the trial if the pruner says so."""
        import optuna

        def report(epoch: int, stop_loss: float) -> None:
            trial.report(float(stop_loss), step=epoch)
            trial.set_user_attr("epochs", epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return report

    def _objective(self, trial, prepared: PreparedData, splits) -> float:
        import optuna

        params = sample_params(trial, self.space)
        trial_cfg = self.config.with_model(self.config.models.model_type, params)
        per_epoch = len(splits) == 1  # one split: the only useful intermediate values are the epochs
        scores = []
        try:
            for step, (train_ids, val_ids) in enumerate(splits):
                val = eval_samples(prepared, trial_cfg, val_ids)
                callback = self._epoch_reporter(trial) if per_epoch else None
                fitted = fit_on_sequences(trial_cfg, prepared, train_ids, epoch_callback=callback)
                scores.append(log_loss(val.y, fitted.predict_proba(val)))
                del fitted
                if not per_epoch:
                    trial.report(float(np.mean(scores)), step=step)
                    if trial.should_prune():
                        raise optuna.TrialPruned()
        finally:
            _release_memory()
        return float(np.mean(scores))

    def _result(self, study, started: float) -> Dict[str, Any]:
        cfg = self.config
        trials = [
            {
                "params": t.params,
                # Only a finished trial has a validation score. Optuna stores the last reported
                # early-stopping-set loss as the value of a pruned trial; keep the two apart.
                "value": t.value if t.state.name == "COMPLETE" else None,
                "last_stop_loss": t.value if t.state.name == "PRUNED" else None,
                "state": t.state.name,
                "epochs": t.user_attrs.get("epochs"),
                "seconds": round(t.duration.total_seconds(), 1) if t.duration is not None else None,
            }
            for t in study.trials
        ]
        complete = [i for i, t in enumerate(trials) if t["state"] == "COMPLETE"]
        best = min(complete, key=lambda i: trials[i]["value"]) if complete else None
        return {
            **run_header(cfg, "tune"),
            "sampler": cfg.tuning.sampler,
            "pruner": cfg.tuning.pruner,
            "search_space": {name: list(spec) for name, spec in self.space.items()},
            "best_params": trials[best]["params"] if best is not None else {},
            "best_log_loss": trials[best]["value"] if best is not None else None,
            "best_trial": best,
            "n_trials": len(trials),
            "n_complete": len(complete),
            "total_epochs": sum(t["epochs"] or 0 for t in trials),
            "total_seconds": round(time.monotonic() - started, 1),
            "trials": trials,
        }

    def tune(self) -> Dict[str, Any]:
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        cfg = self.config
        model = cfg.models.model_type
        path = f"{cfg.paths.metrics_dir}/tune_{cfg.tuning.name or model}.json"
        prepared = prepare_train(cfg)
        splits = self._splits(prepared)
        max_steps = len(splits) if len(splits) > 1 else int(cfg.model_params(model).get("max_epochs", cfg.training.max_epochs))
        study = optuna.create_study(
            direction="minimize",
            sampler=make_sampler(cfg.tuning.sampler, cfg.validation.seed),
            pruner=make_pruner(cfg.tuning.pruner, cfg.tuning.pruner_min_steps, max_steps),
        )
        started = time.monotonic()

        def _progress(study, trial):
            result = self._result(study, started)
            save_json(result, path)  # after every trial, so an interrupted search keeps what it has
            best: Optional[float] = result["best_log_loss"]
            logger.info(
                "trial %d state=%s value=%s epochs=%s best=%s",
                trial.number + 1, trial.state.name, trial.value, trial.user_attrs.get("epochs"),
                "nan" if best is None else f"{best:.4f}",
            )
            recent = [t["state"] for t in result["trials"][-MAX_CONSECUTIVE_FAILURES:]]
            if recent == ["FAIL"] * MAX_CONSECUTIVE_FAILURES:
                logger.error("%d trials in a row failed; stopping the search", MAX_CONSECUTIVE_FAILURES)
                study.stop()

        study.optimize(
            lambda t: self._objective(t, prepared, splits),
            n_trials=cfg.tuning.n_trials,
            timeout=cfg.tuning.timeout,
            callbacks=[_progress],
            catch=(RuntimeError,),  # a diverged or out-of-memory trial is recorded as FAIL; the search goes on
        )
        result = self._result(study, started)
        save_json(result, path)
        if result["n_complete"] == 0:
            raise RuntimeError(f"No trial completed ({result['n_trials']} tried); see {path} and the log above")
        logger.info(
            "Best log loss %s with %s (%s sampler, %s pruner, %d epochs in total; saved to %s)",
            result["best_log_loss"], result["best_params"], cfg.tuning.sampler, cfg.tuning.pruner,
            result["total_epochs"], path,
        )
        return result
