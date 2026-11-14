"""End-to-end runs of every CLI mode on a tiny synthetic dataset."""

import json
from pathlib import Path

import pandas as pd
import pytest

import main
from data_exploration import run_eda
from generation import run_generation
from hyperparameter_tuning import OptunaTuner
from training import CrossValidator, Evaluator, Trainer


@pytest.mark.parametrize("model", ["markov", "logreg"])
def test_holdout_cv_and_test_evaluation(config_on_disk, model):
    cfg = config_on_disk.with_model(model)
    holdout = Trainer(cfg).run()
    assert holdout["val"]["log_loss"] < 1.4  # structured chain: well below log(5)=1.61
    cv = CrossValidator(cfg).run()
    assert len(cv["log_loss_per_fold"]) == 3
    test = Evaluator(cfg).run()
    preds = pd.read_csv(Path(cfg.paths.predictions_dir) / f"test_{model}.csv")
    assert len(preds) == test["test"]["n_samples"] == 20
    latest = json.loads((Path(cfg.paths.metrics_dir) / "latest.json").read_text())
    assert latest["mode"] == "test" and latest["model"] == model


def test_feature_groups_flow_into_logreg(config_on_disk):
    cfg = config_on_disk.with_model("logreg").with_feature_groups(
        ("current", "lags", "time_gaps", "window_counts", "time_since", "sensor_rolling")
    )
    assert Trainer(cfg).run()["val"]["log_loss"] < 1.4


def test_tuning_and_generation_and_eda(config_on_disk):
    tuned = OptunaTuner(config_on_disk.with_model("markov")).tune()
    assert {"order", "alpha"} <= set(tuned["best_params"])
    gen = run_generation(config_on_disk)
    assert gen["generated_vs_real"]["2gram_jsd"] >= 0
    assert (Path(config_on_disk.paths.generation_dir) / "markov" / "examples.md").exists()
    summary = run_eda(config_on_disk)
    assert "subsystem" in summary["columns_determined_by_event"]


def test_cli_builds_config_without_mutation():
    args = main.parse_args(["--mode", "cv", "--model", "markov", "--params", '{"order": 3}', "--features", "current,lags"])
    cfg = main.build_config(args)
    assert cfg.models.model_type == "markov"
    assert cfg.model_params()["order"] == 3
    assert cfg.features.groups == ("current", "lags")
    assert main.build_config(main.parse_args(["--mode", "cv"])).model_params("markov")["order"] == 1
