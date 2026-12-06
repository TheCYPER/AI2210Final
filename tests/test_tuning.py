"""Tuner: interchangeable search methods, per-epoch pruning, and the records it saves."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

optuna = pytest.importorskip("optuna")
torch = pytest.importorskip("torch")

import main  # noqa: E402
from hyperparameter_tuning import OptunaTuner, make_pruner, make_sampler  # noqa: E402
from hyperparameter_tuning import tuner as tuner_module  # noqa: E402

SMALL_GRU = {"window": 8, "d_model": 16, "hidden": 16, "num_layers": 1, "event_dim": 8, "cat_dim": 4, "dropout": 0.0}
SPACE = {"hidden": ("categorical", [8, 16]), "lr": ("log_float", 1e-3, 1e-2)}
EPOCHS = 3


def _gru_config(config, **tuning):
    cfg = config.with_model("gru", SMALL_GRU)
    return replace(
        cfg,
        training=replace(cfg.training, device="cpu", batch_size=64, max_epochs=EPOCHS, patience=EPOCHS),
        tuning=replace(cfg.tuning, n_trials=3, search_spaces={**cfg.tuning.search_spaces, "gru": SPACE}, **tuning),
    )


@pytest.mark.parametrize("name,cls", [("tpe", "TPESampler"), ("random", "RandomSampler"), ("gp", "GPSampler")])
def test_sampler_is_chosen_by_name(name, cls):
    assert type(make_sampler(name, seed=0)).__name__ == cls


@pytest.mark.parametrize("name,cls", [("none", "NopPruner"), ("median", "MedianPruner"), ("hyperband", "HyperbandPruner")])
def test_pruner_is_chosen_by_name(name, cls):
    assert type(make_pruner(name, min_steps=1, max_steps=9)).__name__ == cls


def test_unknown_method_names_are_rejected():
    with pytest.raises(ValueError, match="sampler"):
        make_sampler("grid", seed=0)
    with pytest.raises(ValueError, match="pruner"):
        make_pruner("asha", min_steps=1, max_steps=9)


def test_deep_trials_are_recorded_epoch_by_epoch_under_the_run_name(config_on_disk):
    cfg = _gru_config(config_on_disk, sampler="random", pruner="none", name="gru_random")
    result = OptunaTuner(cfg).tune()
    assert (result["sampler"], result["pruner"]) == ("random", "none")
    assert [t["state"] for t in result["trials"]] == ["COMPLETE"] * 3
    assert [t["epochs"] for t in result["trials"]] == [EPOCHS] * 3 and result["total_epochs"] == 3 * EPOCHS
    assert all(t["seconds"] >= 0 for t in result["trials"])
    assert result["best_log_loss"] == min(t["value"] for t in result["trials"])
    assert result["trials"][result["best_trial"]]["params"] == result["best_params"]
    saved = json.loads((Path(cfg.paths.metrics_dir) / "tune_gru_random.json").read_text())
    assert saved["best_params"] == result["best_params"] and saved["n_trials"] == 3


def test_pruner_stops_a_deep_trial_between_epochs(config_on_disk, monkeypatch):
    class PruneFromSecondTrial(optuna.pruners.BasePruner):
        def prune(self, study, trial):
            return trial.number >= 1

    monkeypatch.setattr(tuner_module, "make_pruner", lambda *args, **kwargs: PruneFromSecondTrial())
    result = OptunaTuner(_gru_config(config_on_disk, sampler="random", pruner="median")).tune()
    assert [t["state"] for t in result["trials"]] == ["COMPLETE", "PRUNED", "PRUNED"]
    assert [t["epochs"] for t in result["trials"]] == [EPOCHS, 1, 1]  # stopped after the first epoch's report
    assert result["best_trial"] == 0 and result["total_epochs"] == EPOCHS + 2
    # A pruned trial has no validation score; what it last reported is kept apart.
    assert [t["value"] is None for t in result["trials"]] == [False, True, True]
    assert [t["last_stop_loss"] is None for t in result["trials"]] == [True, False, False]


def test_hyperband_runs_end_to_end_with_epochs_counted_from_one(config_on_disk):
    cfg = _gru_config(config_on_disk, sampler="tpe", pruner="hyperband", pruner_min_steps=1)
    result = OptunaTuner(replace(cfg, tuning=replace(cfg.tuning, n_trials=8))).tune()
    states = [t["state"] for t in result["trials"]]
    assert set(states) <= {"COMPLETE", "PRUNED"} and "COMPLETE" in states
    for t in result["trials"]:
        assert 1 <= t["epochs"] <= EPOCHS
        assert (t["value"] is not None) == (t["state"] == "COMPLETE")
        assert t["state"] == "PRUNED" or t["epochs"] == EPOCHS  # only a pruned trial stops early here
    assert result["best_log_loss"] == min(t["value"] for t in result["trials"] if t["value"] is not None)


def test_a_failed_trial_does_not_end_the_search(config_on_disk, monkeypatch):
    real_fit, calls = tuner_module.fit_on_sequences, []

    def diverge_once(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("Training diverged at epoch 1 (loss=nan); lower lr")
        return real_fit(*args, **kwargs)

    monkeypatch.setattr(tuner_module, "fit_on_sequences", diverge_once)
    result = OptunaTuner(_gru_config(config_on_disk, sampler="random", pruner="none")).tune()
    assert [t["state"] for t in result["trials"]] == ["FAIL", "COMPLETE", "COMPLETE"]
    assert result["best_trial"] in (1, 2) and result["trials"][0]["value"] is None


def test_a_search_whose_trials_all_fail_stops_early_and_says_so(config_on_disk, monkeypatch):
    def always_fail(*args, **kwargs):
        raise RuntimeError("CUDA error: device-side assert triggered")

    monkeypatch.setattr(tuner_module, "fit_on_sequences", always_fail)
    cfg = _gru_config(config_on_disk, sampler="random", pruner="none", name="gru_broken")
    with pytest.raises(RuntimeError, match="No trial completed"):
        OptunaTuner(replace(cfg, tuning=replace(cfg.tuning, n_trials=10))).tune()
    saved = json.loads((Path(cfg.paths.metrics_dir) / "tune_gru_broken.json").read_text())
    assert saved["n_trials"] == tuner_module.MAX_CONSECUTIVE_FAILURES  # not all ten
    assert saved["best_params"] == {} and saved["best_log_loss"] is None


def test_models_without_epochs_are_never_pruned_on_a_single_split(config_on_disk):
    cfg = config_on_disk.with_model("markov")
    result = OptunaTuner(replace(cfg, tuning=replace(cfg.tuning, n_trials=8, pruner="median"))).tune()
    assert [t["state"] for t in result["trials"]] == ["COMPLETE"] * 8  # a finished fit is a result, not a pruned trial
    assert all(t["epochs"] is None for t in result["trials"])


def test_cli_selects_search_method_and_run_name():
    args = main.parse_args(
        ["--mode", "tune", "--model", "gru", "--sampler", "random", "--pruner", "hyperband", "--pruner_min_steps", "8",
         "--tag", "gru_random_hb"]
    )
    cfg = main.build_config(args)
    assert (cfg.tuning.sampler, cfg.tuning.pruner, cfg.tuning.name) == ("random", "hyperband", "gru_random_hb")
    assert cfg.tuning.pruner_min_steps == 8
    with pytest.raises(SystemExit):
        main.build_config(main.parse_args(["--mode", "tune", "--pruner_min_steps", "0"]))
    default = main.build_config(main.parse_args(["--mode", "tune", "--model", "gru"]))
    assert (default.tuning.sampler, default.tuning.pruner, default.tuning.name) == ("tpe", "median", None)
