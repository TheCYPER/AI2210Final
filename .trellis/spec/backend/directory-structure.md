# Directory Structure

> How the EventFlow pipeline is laid out. This is a Python ML project, not a
> web backend: "backend" here means the training / evaluation code.

---

## Overview

The pipeline is split into decoupled layers. Each layer is selected **by
name** from `configs/config.py` (or a CLI flag), so swapping a model, a
feature group or a representation never requires editing another layer.

```
CSV -> data_loading -> feature_engineering -> samples -> representations -> modeling -> training/tuning/generation
```

---

## Directory Layout

```
main.py                    CLI entry: --mode {eda,train,cv,tune,evaluate,generate} --model --params --features
configs/config.py          ONLY place for paths, columns, sample rules, features, model params, search spaces
data_loading/
  loader.py                read + sort CSVs (RangeIndex = stable row pointers)
  vocab.py                 EventVocab: event name <-> class id
  samples.py               SampleSet = cutoff rows into a shared frame (never copies data)
  splits.py                grouped holdout / k-fold over sequence_id
data_exploration/
  eda.py                   run_eda(): eda_summary.json + eda_detail.json + figures in outputs/eda/
  table.py                 EventTable: sorted training rows as aligned arrays (next event, gap, eval cutoffs)
  info.py                  entropy / conditional mutual information with a shuffled baseline
  structure.py history.py columns.py shift.py   the analyses (pure functions -> JSON-safe dicts)
  plots.py                 the only module that imports matplotlib
feature_engineering/
  row_features.py          causal feature groups + FEATURE_GROUPS registry
representations/
  tabular.py               one vector per cutoff (ColumnTransformer)
  sequence.py              lazy left-padded windows (SequenceInput.batch)
  __init__.py              REPRESENTATIONS registry
modeling/
  base_model.py            BaseModel contract (+ can_generate, report hooks)
  torch_base.py            TorchSequenceModel: shared training loop, event-only generation
  torch_layers.py          StepEncoder (per-position embedding) + RoPE helpers
  <name>_model.py          one model per file: markov, logreg, lgbm, gru, lstm, transformer, ...
  __init__.py              MODEL_REGISTRY (+ lazily imported LAZY_MODELS) + model_factory
training/
  pipeline.py              prepare data once, fit_pipeline(), sample builders (shared by all modes)
  trainer.py               holdout | cross_validator.py: grouped k-fold | evaluator.py: final test
  reporting.py             run_header() + save_run() -> outputs/metrics/*.json
  predictions.py           prediction files: holdout_<name>.npz (train), test_<name>.csv (evaluate)
hyperparameter_tuning/     Optuna (minimise log loss); sampler tpe|random|gp, pruner none|median|hyperband
generation/                rollout.py (sampling), diagnostics.py (metrics), runner.py
ensembling/                weights.py (mixture weights by EM, cross-fitting), runner.py (blend, blend_test);
                           reads prediction files only, never models
analysis/                  error analysis on OOF predictions
scripts/log_experiment.py  append a run to experiments.md
tests/                     pytest on synthetic data (conftest.py builds it;
                           isolation.py runs LightGBM in a child process)
experiments.md             experiment log / results table (committed, used in the report)
data/                      CSVs, git-ignored
outputs/                   run artefacts, git-ignored
```

---

## Module Organization

- **One model per file** in `modeling/`, registered in `modeling/__init__.py`.
  Example: `modeling/markov_model.py`, `modeling/logreg_model.py`.
- **One function per feature group** in `feature_engineering/row_features.py`,
  registered in `FEATURE_GROUPS`. Example: `event_lags`, `time_gaps`.
- **Run modes are thin orchestrators** that only call `training/pipeline.py`
  helpers (`prepare_train`, `eval_samples`, `fit_on_sequences`, `prepare_test`).
  Example: `training/trainer.py` is ~60 lines.
- Heavy deps (torch, lightgbm) are registered in `LAZY_MODELS` and imported
  only when that model is selected, so a run never loads both OpenMP
  runtimes (see quality-guidelines.md).

---

## Naming Conventions

- Registry keys are short snake_case: `"markov"`, `"logreg"`, `"window_counts"`.
- Model files: `<key>_model.py`; class: `<Name>Model`.
- Feature column names encode their parameters: `frac_w20_<EVENT>`, `event_lag_1`, `dt_lag_2`.
- Output files: `outputs/metrics/<mode>_<model>.json`, `outputs/predictions/test_<model>.csv`.

---

## Anti-patterns

- Hard-coding a path, column name or hyperparameter outside `configs/config.py`.
- A model that reads CSVs or builds its own features — models only see the
  representation output.
- Copying `run`-mode logic (split, fit, score) instead of reusing `training/pipeline.py`.
