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
"""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from configs import Config
from utils.io import load_json
from utils.logger import setup_logger

MODES = ("eda", "train", "cv", "tune", "evaluate", "generate")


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
    parser.add_argument("--apply_tune_results", default=None, help="Path to a tune_<model>.json; merges best_params")
    parser.add_argument("--generation", default=None, help='JSON dict of GenerationConfig overrides, e.g. \'{"temperature": 0.8}\'')
    parser.add_argument("--trials", type=int, default=None, help="Optuna trials for --mode tune")
    return parser.parse_args(argv)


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
    if args.trials is not None:
        config = replace(config, tuning=replace(config.tuning, n_trials=args.trials))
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
    raise ValueError(f"Unknown mode {mode}")


def main(argv=None) -> int:
    args = parse_args(argv)
    config = build_config(args)
    for directory in config.paths.all_output_dirs():
        Path(directory).mkdir(parents=True, exist_ok=True)
    logger = setup_logger("main", log_file=f"{config.paths.logs_dir}/main.log")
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
