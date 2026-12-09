# Quality Guidelines

---

## Contracts every change must keep

- **Model** (`modeling/base_model.py`): subclass `BaseModel`, set
  `input_kind` (`"tabular"` | `"sequence"`), `uses_validation`,
  `supports_generation` (or override `can_generate(params)`); implement
  `fit(train, val=None)` and `predict_proba(data) -> (n, n_classes)` rows
  summing to 1; optionally `report()` (saved as `model_report` in run JSON).
  Deep models subclass `TorchSequenceModel` and implement only
  `build_network(meta)`; the network's `forward(batch_dict)` returns logits
  `(B, n_classes)`, and with `event_only=True` it must read only `events`
  and `mask` (then it can generate). Register in `MODEL_REGISTRY` (heavy
  dependencies: `LAZY_MODELS`), defaults in `ModelConfig.params`.
- **Feature group** (`feature_engineering/row_features.py`): pure function
  `(frame, ctx) -> GroupOutput`, causal, registered in `FEATURE_GROUPS`.
- **Representation** (`representations/`): `fit(train_samples)` learns all
  statistics, `transform(samples)` is side-effect free.
- **Config** is frozen: derive variants with `config.with_model(...)`,
  `config.with_feature_groups(...)` or `dataclasses.replace` — never mutate.

## Style

- Python 3.11, type hints on public functions, small files (< 250 lines),
  small functions; English comments/docstrings (the repo is submitted).
- Prefer vectorised numpy/pandas over Python loops on the 1.2M-row frame.
- Seed everything through config (`SampleConfig.seed`, `ValidationConfig.seed`,
  `TrainingConfig.seed`) so results are reproducible.

## Testing

- `pytest` must pass before pushing (`tests/` runs on synthetic data in ~1 min).
- New model -> it is automatically covered by
  `tests/test_representations_and_models.py::test_every_registered_model_returns_valid_probabilities`;
  add a behaviour test if it has special logic.
- **LightGBM and PyTorch never run in one process.** On macOS they load two
  different OpenMP runtimes (Homebrew `libomp` vs torch's bundled copy) and
  the process segfaults or deadlocks. The registry imports each lazily, a
  CLI run uses one model, and tests that train LightGBM go through
  `tests/isolation.py::run_isolated` (spawned child). Ensembles combine saved
  prediction files instead of fitting both models in one run.
- New feature group -> automatically covered by the causality test.
- Bug fix -> add a regression test.

## Experiment hygiene

- Compare models with the same split seed and the same validation cutoffs.
- A change "works" only if it beats the previous best by more than ~2× the
  CV std; log it in `experiments.md` either way (negative results go in the report).
- Never look at the test score to choose between variants.
- Blends (`ensembling/`) read saved prediction files, never fitted models.
  Weights are fitted on holdout predictions; report the cross-fitted score
  (`val` in `holdout_blend.json`), not the in-sample one. Cross-fitting only
  removes the bias of choosing the weights; members chosen or tuned on the same
  holdout split still make it optimistic, so quote the test score as the final
  number. `blend_test` applies the saved weights and must not fit anything; it
  refuses a member whose holdout and test runs used different configurations.
- Prediction files are named by `Config.prediction_name()` (model type, or
  `--tag`). Give ablations and extra seeds a `--tag`, or they overwrite the
  reference run's file.

## Forbidden

- Fitting anything on validation or test rows (blend weights on holdout
  *predictions* are the one exception, reported cross-fitted); using test labels
  outside `training/evaluator.py` and `ensembling/runner.py:run_blend_test`,
  both of which read them only to score.
- Pretrained models / embeddings or external data.
- Committing data, `outputs/`, or model binaries.
