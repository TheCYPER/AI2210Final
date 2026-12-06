"""Blending saved prediction files: mixture weights, alignment checks and the two run modes."""

import json
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import main
from ensembling import blend, check_aligned, crossfit_blend, fit_mixture_weights, run_blend, run_blend_test
from training import Evaluator, Trainer
from training.predictions import load_holdout_predictions, save_holdout_predictions
from utils.metrics import log_loss


def _proba(y: np.ndarray, p_true, n_classes: int) -> np.ndarray:
    """Probability `p_true[i]` on the true class, the rest spread evenly."""
    p_true = np.broadcast_to(np.asarray(p_true, dtype=float), y.shape).copy()
    out = np.repeat(((1 - p_true) / (n_classes - 1))[:, None], n_classes, axis=1)
    out[np.arange(len(y)), y] = p_true
    return out


def _with_members(config, *names):
    return replace(config, ensemble=replace(config.ensemble, models=tuple(names)))


def _predictions(config, name: str) -> Path:
    return Path(config.paths.predictions_dir) / name


# --- mixture weights -------------------------------------------------------------------


def test_weights_ignore_a_model_that_adds_nothing():
    y = np.random.default_rng(0).integers(0, 4, size=200)
    weights = fit_mixture_weights([_proba(y, 0.9, 4), _proba(y, 0.25, 4)], y)
    assert weights[0] > 0.99 and weights.sum() == pytest.approx(1.0)


def test_weights_share_mass_between_complementary_models():
    y = np.random.default_rng(1).integers(0, 3, size=400)
    first_half = np.arange(400) < 200
    a = _proba(y, np.where(first_half, 0.9, 0.2), 3)
    b = _proba(y, np.where(first_half, 0.2, 0.9), 3)
    weights = fit_mixture_weights([a, b], y)
    assert weights[0] == pytest.approx(0.5, abs=0.05)
    assert log_loss(y, blend([a, b], weights)) < min(log_loss(y, a), log_loss(y, b)) - 0.1


def test_weights_match_the_best_point_of_a_fine_grid():
    rng = np.random.default_rng(2)
    a, b = rng.dirichlet(np.ones(5), size=600), rng.dirichlet(np.ones(5) * 3, size=600)
    y = np.array([rng.choice(5, p=0.7 * pa + 0.3 * pb) for pa, pb in zip(a, b)])
    fitted = log_loss(y, blend([a, b], fit_mixture_weights([a, b], y)))
    grid = min(log_loss(y, blend([a, b], [w, 1 - w])) for w in np.linspace(0, 1, 201))
    assert fitted <= grid + 1e-6


def test_weights_warn_when_the_iteration_budget_runs_out(caplog):
    y = np.random.default_rng(1).integers(0, 3, size=400)
    first_half = np.arange(400) < 200
    members = [_proba(y, np.where(first_half, 0.9, 0.3), 3), _proba(y, np.where(first_half, 0.2, 0.9), 3)]
    with caplog.at_level(logging.WARNING, logger="ensembling.weights"):
        fit_mixture_weights(members, y, max_iter=1)
    assert "did not converge" in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="ensembling.weights"):
        fit_mixture_weights(members, y)
    assert "did not converge" not in caplog.text


def test_blend_is_the_weighted_average_of_probabilities():
    y = np.array([0, 1, 2, 1])
    a, b = _proba(y, 0.7, 3), _proba(y, 0.4, 3)
    mixed = blend([a, b], [0.25, 0.75])
    assert np.allclose(mixed, 0.25 * a + 0.75 * b) and np.allclose(mixed.sum(axis=1), 1.0)


@pytest.mark.parametrize("weights", [[0.5, 0.6], [1.2, -0.2], [1.0]])
def test_blend_rejects_weights_that_are_not_a_distribution_over_members(weights):
    y = np.array([0, 1, 2])
    with pytest.raises(ValueError, match="weights"):
        blend([_proba(y, 0.7, 3), _proba(y, 0.4, 3)], weights)


def test_crossfit_scores_each_sequence_with_weights_fitted_on_the_others():
    """One odd sequence where model B is right: its own fold must not see that.

    The odd sequence is a quarter of the data, enough to pull weights fitted on
    everything towards B (true-class probability 0.27 there instead of 0.2).
    """
    rng = np.random.default_rng(3)
    groups = np.repeat([f"S{i}" for i in range(4)], 60)
    y = rng.integers(0, 3, size=len(groups))
    odd = groups == "S0"
    a = _proba(y, np.where(odd, 0.2, 0.9), 3)
    b = _proba(y, np.where(odd, 0.9, 0.2), 3)
    blended, fold_weights = crossfit_blend([a, b], y, groups, n_folds=4, seed=0)
    assert fold_weights.shape == (4, 2)
    # Weights for S0 come from the three sequences where A is right, so S0 keeps A's poor 0.2.
    assert np.allclose(blended[odd, y[odd]], 0.2, atol=0.01)
    assert blended[~odd, y[~odd]].min() > 0.6


# --- prediction files ------------------------------------------------------------------

ROWS, LABELS, SEQS = np.array([4, 7, 9]), np.array([0, 2, 1]), np.array(["S2", "S3", "S4"])


def _save(tmp_path, name, rows=ROWS, y=LABELS, seqs=SEQS, classes=("A", "B", "C"), meta=None):
    path = tmp_path / f"holdout_{name}.npz"
    save_holdout_predictions(path, rows, seqs, y, _proba(y, 0.6, 3), classes, meta)
    return load_holdout_predictions(path, name)


def test_holdout_predictions_round_trip(tmp_path):
    meta = {"model": "gru", "params": {"window": 64, "rope": True}, "feature_groups": ["current"]}
    loaded = _save(tmp_path, "m", meta=meta)
    assert loaded.name == "m" and loaded.classes == ("A", "B", "C") and loaded.meta == meta
    assert np.array_equal(loaded.rows, ROWS) and np.array_equal(loaded.y_true, LABELS)
    assert np.allclose(loaded.y_proba, _proba(LABELS, 0.6, 3))
    assert list(loaded.sequence_ids) == ["S2", "S3", "S4"]


def test_missing_prediction_file_says_which_run_creates_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="--mode train"):
        load_holdout_predictions(tmp_path / "holdout_gru.npz", "gru")


@pytest.mark.parametrize(
    "other",
    [{"rows": np.array([4, 7, 10])}, {"y": np.array([0, 2, 2])}, {"seqs": np.array(["S2", "S3", "S9"])}],
    ids=["rows", "labels", "sequence_ids"],
)
def test_alignment_rejects_members_scored_on_different_samples(tmp_path, other):
    first, second = _save(tmp_path, "first"), _save(tmp_path, "second", **other)
    with pytest.raises(ValueError, match="first.*second|second.*first"):
        check_aligned([first, second])


def test_alignment_rejects_a_different_class_order(tmp_path):
    first, second = _save(tmp_path, "first"), _save(tmp_path, "second", classes=("B", "A", "C"))
    with pytest.raises(ValueError, match="class"):
        check_aligned([first, second])


# --- run modes on the synthetic dataset --------------------------------------------------


def _fit_blend(cfg, members=("markov", "logreg")):
    """Holdout + test runs for every member, then the blend; returns (test scores, blend result)."""
    tests = {}
    for model in members:
        Trainer(cfg.with_model(model)).run()
        tests[model] = Evaluator(cfg.with_model(model)).run()["test"]["log_loss"]
    return tests, run_blend(cfg)


def test_holdout_run_saves_the_predictions_it_was_scored_on(config_on_disk):
    cfg = config_on_disk.with_model("markov")
    result = Trainer(cfg).run()
    saved = load_holdout_predictions(_predictions(cfg, "holdout_markov.npz"), "markov")
    assert log_loss(saved.y_true, saved.y_proba) == pytest.approx(result["val"]["log_loss"])
    assert len(saved.sequence_ids) == result["val"]["n_samples"]
    assert saved.meta["model"] == "markov" and saved.meta["params"]["order"] == 1
    assert saved.meta["feature_groups"] == ["current"]


def test_blend_fits_weights_on_holdout_and_reports_a_crossfitted_score(config_on_disk):
    names = ("markov", "logreg", "prior")
    singles = {m: Trainer(config_on_disk.with_model(m)).run()["val"]["log_loss"] for m in names}
    cfg = _with_members(config_on_disk, *names)
    result = run_blend(cfg)
    assert (result["mode"], result["model"]) == ("holdout", "blend")
    assert result["members"] == pytest.approx(singles)
    assert sum(result["weights"].values()) == pytest.approx(1.0)
    assert result["weights"]["prior"] < 0.2  # the class prior knows nothing the others do not
    assert result["in_sample_log_loss"] <= min(singles.values()) + 1e-6
    assert len(result["weights_per_fold"]) == cfg.ensemble.n_folds

    # The reported score is the cross-fitted one, not the (better) in-sample fit.
    files = [load_holdout_predictions(_predictions(cfg, f"holdout_{m}.npz"), m) for m in names]
    crossfit, _ = crossfit_blend(
        [f.y_proba for f in files], files[0].y_true, files[0].sequence_ids, cfg.ensemble.n_folds, cfg.ensemble.seed
    )
    assert result["val"]["log_loss"] == pytest.approx(log_loss(files[0].y_true, crossfit))
    assert result["val"]["log_loss"] != pytest.approx(result["in_sample_log_loss"], abs=1e-6)

    fitted = json.loads((Path(cfg.paths.models_dir) / "blend.json").read_text())
    assert fitted["weights"] == result["weights"] and fitted["members"] == list(names)
    latest = json.loads((Path(cfg.paths.metrics_dir) / "latest.json").read_text())
    assert latest["model"] == "blend" and latest["val"]["log_loss"] == result["val"]["log_loss"]


def test_blend_test_applies_the_saved_weights_and_never_refits(config_on_disk):
    cfg = _with_members(config_on_disk, "markov", "logreg")
    tests, fitted_result = _fit_blend(cfg)
    weights = fitted_result["weights"]

    result = run_blend_test(cfg)
    assert (result["mode"], result["model"]) == ("test", "blend")
    assert result["weights"] == weights and result["members"] == pytest.approx(tests)
    saved = pd.read_csv(_predictions(cfg, "test_blend.csv"))
    assert len(saved) == result["test"]["n_samples"] == 20
    parts = [pd.read_csv(_predictions(cfg, f"test_{m}.csv")) for m in ("markov", "logreg")]
    classes = [c for c in saved.columns if c not in ("sequence_id", "predicted_next_event")]
    expected = sum(weights[m] * p[classes].to_numpy() for m, p in zip(("markov", "logreg"), parts))
    assert np.allclose(saved[classes].to_numpy(), expected)

    # Members are matched by sequence id, not by row position.
    parts[1].sample(frac=1.0, random_state=0).to_csv(_predictions(cfg, "test_logreg.csv"), index=False)
    assert run_blend_test(cfg)["test"]["log_loss"] == pytest.approx(result["test"]["log_loss"], abs=1e-12)

    # Hand the whole weight to one member: the test score must become exactly that member's.
    blend_file = Path(cfg.paths.models_dir) / "blend.json"
    fitted = json.loads(blend_file.read_text())
    blend_file.write_text(json.dumps({**fitted, "weights": {"markov": 1.0, "logreg": 0.0}}))
    assert run_blend_test(cfg)["test"]["log_loss"] == pytest.approx(tests["markov"], abs=1e-9)


def test_blend_test_refuses_a_member_whose_test_run_used_another_configuration(config_on_disk):
    cfg = _with_members(config_on_disk, "markov", "logreg")
    _fit_blend(cfg)
    Evaluator(cfg.with_model("markov", {"order": 2})).run()  # overwrites test_markov.csv with another model
    with pytest.raises(ValueError, match="markov.*configuration"):
        run_blend_test(cfg)


def test_blend_test_warns_when_a_member_configuration_cannot_be_checked(config_on_disk, caplog):
    cfg = _with_members(config_on_disk, "markov", "logreg")
    _fit_blend(cfg)
    _predictions(cfg, "test_markov.meta.json").unlink()  # e.g. a prediction file from an older checkout
    with caplog.at_level(logging.WARNING, logger="ensembling.runner"):
        result = run_blend_test(cfg)
    assert "markov" in caplog.text and "cannot be checked" in caplog.text
    assert result["test"]["n_samples"] == 20


def _without_a_class(frame):
    return frame.drop(columns=frame.columns[-1])


def _without_a_sequence(frame):
    return frame.iloc[1:]


def _with_a_repeated_sequence(frame):
    return pd.concat([frame, frame.iloc[:1]])


def _with_a_missing_probability(frame):
    return frame.assign(**{frame.columns[-1]: [np.nan] + list(frame[frame.columns[-1]][1:])})


@pytest.mark.parametrize(
    "corrupt,message",
    [
        (_without_a_class, "missing columns"),
        (_without_a_sequence, "different test sequences"),
        (_with_a_repeated_sequence, "more than once"),
        (_with_a_missing_probability, "NaN"),
    ],
)
def test_blend_test_rejects_a_member_file_that_does_not_match(config_on_disk, corrupt, message):
    cfg = _with_members(config_on_disk, "markov", "logreg")
    _fit_blend(cfg)
    path = _predictions(cfg, "test_logreg.csv")
    corrupt(pd.read_csv(path)).to_csv(path, index=False)
    with pytest.raises(ValueError, match=message):
        run_blend_test(cfg)


def test_blend_test_needs_a_fitted_blend(config_on_disk):
    with pytest.raises(FileNotFoundError, match="--mode blend"):
        run_blend_test(config_on_disk)


def test_blend_needs_at_least_two_distinct_members(config_on_disk):
    for names in (("markov",), ("markov", "markov")):
        with pytest.raises(ValueError, match="two"):
            run_blend(_with_members(config_on_disk, *names))


def test_member_names_cannot_point_outside_the_predictions_folder(config_on_disk):
    with pytest.raises(ValueError, match="name"):
        run_blend(_with_members(config_on_disk, "markov", "../markov"))
    with pytest.raises(SystemExit, match="--tag"):
        main.build_config(main.parse_args(["--mode", "train", "--model", "markov", "--tag", "../x"]))


def test_a_run_cannot_take_the_name_reserved_for_the_blend():
    with pytest.raises(SystemExit, match="--tag"):
        main.build_config(main.parse_args(["--mode", "train", "--model", "markov", "--tag", "blend"]))


def test_tagged_runs_of_one_model_type_can_be_blended(config_on_disk):
    Trainer(config_on_disk.with_model("markov")).run()
    reference = _predictions(config_on_disk, "holdout_markov.npz").read_bytes()
    tagged = replace(config_on_disk, ensemble=replace(config_on_disk.ensemble, member_name="markov_o2"))
    Trainer(tagged.with_model("markov", {"order": 2})).run()
    Evaluator(tagged.with_model("markov", {"order": 2})).run()
    assert _predictions(tagged, "holdout_markov_o2.npz").exists() and _predictions(tagged, "test_markov_o2.csv").exists()
    assert _predictions(config_on_disk, "holdout_markov.npz").read_bytes() == reference  # untouched
    assert not _predictions(config_on_disk, "test_markov.csv").exists()
    result = run_blend(_with_members(config_on_disk, "markov", "markov_o2"))
    assert set(result["weights"]) == {"markov", "markov_o2"}


def test_cli_passes_blend_members_and_run_tag():
    cfg = main.build_config(main.parse_args(["--mode", "blend", "--models", "transformer, gru"]))
    assert cfg.ensemble.models == ("transformer", "gru")
    tagged = main.build_config(main.parse_args(["--mode", "train", "--model", "gru", "--tag", "gru_seed1"]))
    assert tagged.prediction_name() == "gru_seed1"
    assert main.build_config(main.parse_args(["--mode", "train", "--model", "gru"])).prediction_name() == "gru"
