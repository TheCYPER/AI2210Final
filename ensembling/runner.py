"""Blend run modes. Both only read prediction files (training/predictions.py).

blend       Fit mixture weights on the members' holdout predictions. The reported
            validation score is cross-fitted over validation sequences: every
            sample is blended with weights fitted on other sequences. The weights
            fitted on the whole holdout set are saved to models/blend.json.
blend_test  Apply the saved weights to the members' test predictions and score
            once. Nothing is fitted here, so the test set stays out of selection.
            Refuses a member whose test run used another configuration than the
            holdout run the weights were fitted on.

Cross-fitting removes the optimism from choosing the weights. It does not
remove the optimism from having chosen and tuned the members on this same
holdout split; only the test score is free of both.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from analysis.error_analyzer import run_error_analysis
from configs.config import Config
from data_loading import EventVocab
from ensembling.weights import blend, crossfit_blend, fit_mixture_weights
from training.pipeline import labels_for_test_prefixes
from training.predictions import (
    BLEND_NAME,
    HoldoutPredictions,
    is_member_name,
    load_holdout_predictions,
    load_test_meta,
    load_test_predictions,
    predictions_path,
    save_test_predictions,
)
from training.reporting import run_header, save_run
from utils.io import load_json, save_json
from utils.metrics import compute_metrics, log_loss

logger = logging.getLogger("ensembling.runner")

BLEND = BLEND_NAME  # the blend is reported like a model with this name


def blend_file(config: Config) -> Path:
    return Path(config.paths.models_dir) / f"{BLEND}.json"


def check_aligned(members: Sequence[HoldoutPredictions]) -> None:
    """Raise unless every member was scored on the same samples with the same class order."""
    first = members[0]
    for other in members[1:]:
        if other.classes != first.classes:
            raise ValueError(f"'{first.name}' and '{other.name}' use a different class order or class set")
        same = (
            np.array_equal(other.rows, first.rows)
            and np.array_equal(other.y_true, first.y_true)
            and np.array_equal(other.sequence_ids, first.sequence_ids)
        )
        if not same:
            raise ValueError(
                f"'{first.name}' and '{other.name}' were scored on different validation samples. "
                "Re-run --mode train for both with the same split and sample settings."
            )


def _member_names(names: Sequence[str]) -> Tuple[str, ...]:
    members = tuple(names)
    if len(members) < 2 or len(set(members)) != len(members):
        raise ValueError(f"A blend needs at least two distinct members, got {list(members)}")
    bad = [name for name in members if not is_member_name(name)]
    if bad:
        raise ValueError(f"Invalid member name(s) {bad}: use the model name or the --tag the run was saved under")
    return members


def _header(config: Config, mode: str, members: Sequence[str]) -> Dict[str, Any]:
    return {
        **run_header(config, mode),
        "model": BLEND,
        "params": {"members": list(members), "n_folds": config.ensemble.n_folds},
        "feature_groups": [],
    }


def run_blend(config: Config) -> Dict[str, Any]:
    names = _member_names(config.ensemble.models)
    members = [load_holdout_predictions(predictions_path(config, "holdout", n), n) for n in names]
    check_aligned(members)
    first = members[0]
    y, probas = first.y_true, [m.y_proba for m in members]

    crossfit, fold_weights = crossfit_blend(
        probas, y, first.sequence_ids, config.ensemble.n_folds, config.ensemble.seed
    )
    weights = fit_mixture_weights(probas, y)
    named = {name: float(w) for name, w in zip(names, weights)}
    result = {
        **_header(config, "holdout", names),
        "members": {m.name: log_loss(y, m.y_proba) for m in members},
        "equal_weights": compute_metrics(y, blend(probas, np.full(len(names), 1.0 / len(names)))),
        "val": compute_metrics(y, crossfit),  # cross-fitted: the score to report
        "in_sample_log_loss": log_loss(y, blend(probas, weights)),
        "weights": named,
        "weights_per_fold": [{name: float(w) for name, w in zip(names, fold)} for fold in fold_weights],
    }
    best = min(result["members"], key=result["members"].get)
    logger.info(
        "Blend val log loss %.4f (cross-fitted) | best member %s %.4f | weights %s",
        result["val"]["log_loss"], best, result["members"][best], {k: round(v, 3) for k, v in named.items()},
    )
    save_run(config, result)
    save_json(
        {
            "members": list(names),
            "weights": named,
            "classes": list(first.classes),
            "member_configs": {m.name: m.meta for m in members},
            "fitted_on": "holdout",
            "run_id": result["run_id"],
            "n_samples": int(len(y)),
        },
        str(blend_file(config)),
    )
    run_error_analysis(
        y_true=y, y_proba=crossfit, class_names=first.classes, out_dir=f"{config.paths.analysis_dir}/holdout_{BLEND}"
    )
    return result


def _load_fitted(config: Config) -> Tuple[Tuple[str, ...], List[float], Tuple[str, ...], Dict[str, Any]]:
    path = blend_file(config)
    if not path.exists():
        raise FileNotFoundError(
            f"No fitted blend at {path}. Run `python main.py --mode blend --models a,b,...` first."
        )
    fitted = load_json(str(path))
    try:
        names = _member_names(fitted["members"])
        weights = [float(fitted["weights"][name]) for name in names]
        classes = tuple(str(c) for c in fitted["classes"])
        configs = dict(fitted.get("member_configs") or {})
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path} is not a fitted blend (missing or malformed field: {exc})") from exc
    return names, weights, classes, configs


def _check_member_configs(config: Config, names: Sequence[str], fitted_configs: Dict[str, Any]) -> None:
    """The weights were fitted on one configuration per member; its test predictions must come from the same one."""
    for name in names:
        fitted, tested = fitted_configs.get(name), load_test_meta(predictions_path(config, "test", name))
        if fitted is None or tested is None:
            logger.warning(
                "The configuration of member '%s' cannot be checked (a prediction file was saved without it): "
                "make sure its holdout and test runs used the same settings",
                name,
            )
        elif fitted != tested:
            raise ValueError(
                f"Member '{name}' was scored on the test set with a different configuration than the one the "
                "blend weights were fitted on. Re-run --mode train or --mode evaluate for it so both use the "
                "same settings, then --mode blend again."
            )


def run_blend_test(config: Config) -> Dict[str, Any]:
    names, weights, classes, fitted_configs = _load_fitted(config)
    _check_member_configs(config, names, fitted_configs)
    id_col = config.columns.sequence_id
    frames = [load_test_predictions(predictions_path(config, "test", n), n, classes, id_col) for n in names]
    ids = frames[0].index
    for name, frame in zip(names[1:], frames[1:]):
        if len(frame) != len(ids) or set(frame.index) != set(ids):
            raise ValueError(f"'{names[0]}' and '{name}' predict different test sequences")
    probas = [frame.loc[ids].to_numpy() for frame in frames]
    proba = blend(probas, weights)

    y_true = labels_for_test_prefixes(config, EventVocab(classes=classes), ids.to_numpy())
    result = {
        **_header(config, "test", names),
        "weights": dict(zip(names, weights)),
        "members": {name: log_loss(y_true, p) for name, p in zip(names, probas)},
        "test": compute_metrics(y_true, proba),
    }
    logger.info("Blend test log loss %.4f (weights fixed on holdout)", result["test"]["log_loss"])
    save_run(config, result)
    save_test_predictions(predictions_path(config, "test", BLEND), ids.to_numpy(), proba, classes, id_col)
    run_error_analysis(
        y_true=y_true, y_proba=proba, class_names=classes, out_dir=f"{config.paths.analysis_dir}/test_{BLEND}"
    )
    return result
