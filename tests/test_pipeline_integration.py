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


def test_cli_sets_feature_parameters():
    args = ["--mode", "train", "--model", "lgbm", "--features", "current,multi_window_counts"]
    cfg = main.build_config(main.parse_args([*args, "--feature_params", '{"window": 16, "count_windows": [4, 8]}']))
    assert cfg.features.groups == ("current", "multi_window_counts")
    assert cfg.features.window == 16 and cfg.features.count_windows == (4, 8)
    assert main.build_config(main.parse_args(args)).features.window == 20  # untouched without the option
    for bad in ('{"windows": 3}', "[16]", "not json", '{"groups": ["current"]}'):
        with pytest.raises(SystemExit, match="feature_params"):
            main.build_config(main.parse_args([*args, "--feature_params", bad]))


def test_run_fingerprint_records_feature_parameters_only_when_they_differ_from_the_defaults():
    """Prediction files saved before the option existed must still compare equal to a default run."""
    from training.predictions import run_fingerprint

    default = main.build_config(main.parse_args(["--mode", "train", "--model", "lgbm"]))
    assert "feature_params" not in run_fingerprint(default)
    changed = main.build_config(
        main.parse_args(["--mode", "train", "--model", "lgbm", "--feature_params", '{"window": 16}'])
    )
    assert run_fingerprint(changed)["feature_params"] == {"window": 16}
    assert run_fingerprint(changed) != run_fingerprint(default)


def test_cli_drops_side_columns_and_records_them_only_when_set():
    from training.predictions import run_fingerprint

    args = ["--mode", "train", "--model", "lgbm"]
    cfg = main.build_config(main.parse_args([*args, "--drop_columns", "telemetry_ch_1, ambient_index,telemetry_ch_1"]))
    assert cfg.columns.drop == ("telemetry_ch_1", "ambient_index")
    assert run_fingerprint(cfg)["dropped_columns"] == ["telemetry_ch_1", "ambient_index"]
    assert "dropped_columns" not in run_fingerprint(main.build_config(main.parse_args(args)))
    for bad in ("no_such_column", "event_type"):
        with pytest.raises(SystemExit, match="drop_columns"):
            main.build_config(main.parse_args([*args, "--drop_columns", bad]))


def test_run_files_record_changed_feature_parameters(config_on_disk):
    from dataclasses import replace

    cfg = config_on_disk.with_model("markov")
    assert "feature_params" not in Trainer(cfg).run()  # default runs keep the file shape they always had
    changed = replace(cfg, features=replace(cfg.features, window=7))
    assert Trainer(changed).run()["feature_params"] == {"window": 7}
