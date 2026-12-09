#!/usr/bin/env python3
"""
EventFlow pipeline — CLI entry point.

Usage:
    python main.py --mode eda
    python main.py --mode train    --model logreg            # grouped holdout
    python main.py --mode cv       --model markov --params '{"order": 2}'
    python main.py --mode tune     --model logreg --trials 20
    python main.py --mode evaluate --model logreg            # refit on all train, score test
    python main.py --mode generate --model markov            # rollouts + diagnostics
    python main.py --mode generate --model transformer --params '{"event_only": true}' --generation '{"temperature": 0.8}'
    python main.py --mode train --model logreg --features current,lags,time_gaps
    python main.py --mode cv --model logreg --apply_tune_results outputs/metrics/tune_logreg.json
    python main.py --mode blend --models transformer,gru,lgbm  # weights from saved holdout predictions
    python main.py --mode blend_test                           # saved weights on saved test predictions
    python main.py --mode train --model gru --params '{"seed": 1}' --tag gru_seed1  # extra blend member
"""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from configs import Config
from configs.config import TUNING_PRUNERS as PRUNERS
from configs.config import TUNING_SAMPLERS as SAMPLERS
from utils.io import load_json
from utils.logger import setup_logger

MODES = ("eda", "train", "cv", "tune", "evaluate", "generate", "blend", "blend_test")


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="EventFlow next-event prediction pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--mode", required=True, choices=MODES)
    parser.add_argument("--model", default=None, help="Override ModelConfig.model_type (any MODEL_REGISTRY key)")
    parser.add_argument("--params", default=None, help="JSON dict merged into the model's params")
    parser.add_argument("--features", default=None, help="Comma-separated feature groups (overrides FeatureConfig.groups)")
    parser.add_argument(
        "--feature_params",
        default=None,
        help='JSON dict of FeatureConfig overrides, e.g. \'{"window": 16, "count_windows": [5, 10, 40]}\'',
    )
    parser.add_argument(
        "--drop_columns",
        default=None,
        help="Comma-separated raw columns removed from every representation (ColumnConfig.drop), e.g. telemetry_ch_1,ambient_index",
    )
    parser.add_argument("--apply_tune_results", default=None, help="Path to a tune_<model>.json; merges best_params")
    parser.add_argument("--generation", default=None, help='JSON dict of GenerationConfig overrides, e.g. \'{"temperature": 0.8}\'')
    parser.add_argument("--trials", type=int, default=None, help="Optuna trials for --mode tune")
    parser.add_argument("--sampler", default=None, choices=SAMPLERS, help="How --mode tune picks the next trial")
    parser.add_argument("--pruner", default=None, choices=PRUNERS, help="Whether --mode tune stops trials that fall behind")
    parser.add_argument("--pruner_min_steps", type=int, default=None, help="Epochs (or CV folds) every trial gets before it can be pruned")
    parser.add_argument("--models", default=None, help="Comma-separated prediction names to blend (--mode blend)")
    parser.add_argument(
        "--tag",
        default=None,
        help="Save this run's prediction files (or, with --mode tune, tune_<tag>.json) under this name instead of the model name",
    )
    return parser.parse_args(argv)


FEATURE_PARAMS = ("lag_k", "window", "count_windows")  # the groups themselves are chosen with --features


def _feature_overrides(text: str) -> dict:
    """--feature_params as FeatureConfig fields; lists become tuples so the config stays hashable."""
    try:
        overrides = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"--feature_params must be a JSON object: {exc}") from exc
    if not isinstance(overrides, dict):
        raise SystemExit("--feature_params must be a JSON object")
    unknown = sorted(set(overrides) - set(FEATURE_PARAMS))
    if unknown:
        raise SystemExit(f"--feature_params accepts {list(FEATURE_PARAMS)}, got {unknown}")
    return {k: tuple(v) if isinstance(v, list) else v for k, v in overrides.items()}


def _drop_columns(text: str, columns) -> tuple:
    """--drop_columns as a tuple of known side columns (the event column itself cannot be dropped)."""
    names = tuple(dict.fromkeys(c.strip() for c in text.split(",") if c.strip()))
    known = set(columns.numeric) | set(columns.categorical)
    unknown = [c for c in names if c not in known or c == columns.event]
    if unknown:
        raise SystemExit(f"--drop_columns accepts side columns {sorted(known - {columns.event})}, got {unknown}")
    return names


def build_config(args: argparse.Namespace) -> Config:
    """Derive the run config from defaults + CLI overrides (no mutation)."""
    config = Config()
    model = args.model or (config.generation.model_type if args.mode == "generate" else config.models.model_type)
    overrides = {}
    if args.apply_tune_results:
        overrides.update(load_json(args.apply_tune_results).get("best_params", {}))
    if args.params:
        try:
            overrides.update(json.loads(args.params))
        except json.JSONDecodeError as exc:
            raise SystemExit(f"--params must be a JSON object: {exc}") from exc
    config = config.with_model(model, overrides)
    if args.mode == "generate":
        gen_overrides = {}
        if args.generation:
            try:
                gen_overrides = json.loads(args.generation)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"--generation must be a JSON object: {exc}") from exc
        config = replace(config, generation=replace(config.generation, model_type=model, **gen_overrides))
    if args.features:
        config = config.with_feature_groups(tuple(g.strip() for g in args.features.split(",") if g.strip()))
    if args.feature_params:
        config = replace(config, features=replace(config.features, **_feature_overrides(args.feature_params)))
    if args.drop_columns:
        config = replace(config, columns=replace(config.columns, drop=_drop_columns(args.drop_columns, config.columns)))
    if args.trials is not None:
        config = replace(config, tuning=replace(config.tuning, n_trials=args.trials))
    if args.sampler is not None:
        config = replace(config, tuning=replace(config.tuning, sampler=args.sampler))
    if args.pruner is not None:
        config = replace(config, tuning=replace(config.tuning, pruner=args.pruner))
    if args.pruner_min_steps is not None:
        if args.pruner_min_steps < 1:
            raise SystemExit(f"--pruner_min_steps must be at least 1, got {args.pruner_min_steps}")
        config = replace(config, tuning=replace(config.tuning, pruner_min_steps=args.pruner_min_steps))
    if args.models:
        members = tuple(m.strip() for m in args.models.split(",") if m.strip())
        config = replace(config, ensemble=replace(config.ensemble, models=members))
    if args.tag is not None:
        from training.predictions import BLEND_NAME, is_member_name

        if not is_member_name(args.tag):
            raise SystemExit(
                f"--tag must use letters, digits, '_', '-' or '.' and cannot be '{BLEND_NAME}', got '{args.tag}'"
            )
        config = replace(config, ensemble=replace(config.ensemble, member_name=args.tag))
        if args.mode == "tune":
            config = replace(config, tuning=replace(config.tuning, name=args.tag))
    return config


def dispatch(mode: str, config: Config):
    if mode == "eda":
        from data_exploration import run_eda

        return run_eda(config)
    if mode == "train":
        from training import Trainer

        return Trainer(config).run()
    if mode == "cv":
        from training import CrossValidator

        return CrossValidator(config).run()
    if mode == "tune":
        from hyperparameter_tuning import OptunaTuner

        return OptunaTuner(config).tune()
    if mode == "evaluate":
        from training import Evaluator

        return Evaluator(config).run()
    if mode == "generate":
        from generation import run_generation

        return run_generation(config)
    if mode == "blend":
        from ensembling import run_blend

        return run_blend(config)
    if mode == "blend_test":
        from ensembling import run_blend_test

        return run_blend_test(config)
    raise ValueError(f"Unknown mode {mode}")


def main(argv=None) -> int:
    args = parse_args(argv)
    config = build_config(args)
    for directory in config.paths.all_output_dirs():
        Path(directory).mkdir(parents=True, exist_ok=True)
    logger = setup_logger("main", log_file=f"{config.paths.logs_dir}/main.log")
    if args.mode in ("blend", "blend_test"):
        logger.info("Mode: %s", args.mode)  # members are logged by the runner
    else:
        logger.info("Mode: %s | model: %s | features: %s", args.mode, config.models.model_type, config.features.groups)
    try:
        dispatch(args.mode, config)
    except Exception as exc:  # surface a clear message, keep the traceback in the log
        logger.error("Run failed: %s", exc, exc_info=True)
        return 1
    logger.info("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
