# Data & Experiment Guidelines

> There is no database. Data lives in three CSVs; results live in JSON files
> and `experiments.md`. This file covers the rules that keep results valid.

---

## Data

- `data/eventflow_train.csv`, `data/eventflow_test.csv`,
  `data/eventflow_test_labels.csv` (git-ignored; download from the LMS).
- Loaded only through `data_loading/loader.py`, which sorts by
  `(sequence_id, event_index)` and resets to a RangeIndex. Every other module
  addresses rows by integer position (`SampleSet.rows`, `.starts`).

## Samples (the core abstraction)

- A sample is a cutoff row `t`: rows `0..t` observed, target = event at `t+1`
  (`data_loading/samples.py`). `prefix_len = t + 1`.
- Training: every cutoff (optionally capped per sequence).
- Validation: only cutoffs with prefix length in
  `SampleConfig.eval_prefix_len_range` (90–220, matching the test prefixes).
- Test: last row of each test prefix, ordered like the label file.

## Leakage rules (non-negotiable)

1. Splits are grouped by `sequence_id` (`data_loading/splits.py`).
2. Feature groups are causal: row `t` may use rows `<= t` of the same sequence
   only (`shift(+k)`, `cumsum`, `ffill`). `tests/test_row_features.py`
   checks every registered group automatically.
3. Anything learned from data (scalers, encoders, category maps, target
   statistics) is fitted inside `Representation.fit(train_samples)` or the
   model's `fit` — never on validation/test rows.
4. Test prefixes are built unlabelled (`prepare_test`); labels are read by
   `labels_for_test_prefixes`, called only from `training/evaluator.py`
   after prediction. Never for training, tuning, early stopping or selection.
5. Fit through `training/pipeline.fit_on_sequences(train_ids)`: models with
   `uses_validation = True` get a separate early-stopping split carved from
   the training sequences, so the validation set you report stays untouched.
6. No pretrained weights/embeddings or external data (course rule).

## Recording results

- Every run writes `outputs/metrics/<mode>_<model>.json` + `latest.json`
  via `training/reporting.py` (includes params and feature groups).
- After a run worth keeping: `python scripts/log_experiment.py --hypothesis ... --change ...`
  appends a row to `experiments.md`; fill the Verdict column by comparing
  the delta with the CV std (~0.003 log loss for the baselines).
- Report numbers must be traceable to a row in `experiments.md`.
