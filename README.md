# EventFlow — Temporal Event Prediction (AI2210 Group Project)

Predict the **next event** of a simulated operational system from its
timestamped history, as a probability distribution over 14 event classes.
Primary metric: **multiclass log loss** (lower is better). The project also
requires an autoregressive **event-sequence generation** study.

- Data: 6,500 complete training histories (120–250 events, 1.2M rows);
  900 test prefixes (90–220 events) whose next event is in
  `eventflow_test_labels.csv`.
- Rules that shape the code: no pretrained models; learned preprocessing is
  fitted on the training side of each split only; the test set is scored
  once per final model and never used for training or model selection.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
brew install libomp   # macOS only: LightGBM needs an OpenMP runtime
```

> **macOS:** LightGBM (Homebrew `libomp`) and PyTorch (its own `libomp`)
> must not run in the same Python process — it segfaults or hangs. Each
> `main.py` run uses one model and imports only that model's library, so
> normal use is safe; combine LightGBM and deep-model predictions through
> saved prediction files.

Download the three CSVs from the course LMS (Group Project AI2210 → dataset
link) into `data/`:

```
data/eventflow_train.csv
data/eventflow_test.csv
data/eventflow_test_labels.csv
```

## Reproduce

Everything reported in the write-up is run by one script; each run is logged to
`experiments.md` and its metrics JSON is kept in `results/<tag>.json`
(`results/summary.md` is the combined table):

```bash
scripts/run_all.sh                       # all stages: baselines lgbm deep generate summary
scripts/run_all.sh lgbm summary          # or pick stages
scripts/run_all.sh deep_cv summary      # optional: 5-fold CV of Transformer, GRU and LSTM (~7 h on MPS)
```

Deep-model ablation switches (`--params`): `use_sensors`, `use_time_gap`,
`use_categoricals` (each `false` drops one input group), `rope`, `window`,
`event_only`. GRU and LSTM also take `readout` (`last` = final state only, the
default; `attn` = final state plus an attention-weighted mean of every
position). Generation settings: `--generation '{"temperature": 0.8, "top_k": 5}'`.

Single runs:

```bash
python main.py --mode eda                      # summary, detailed report and plots -> outputs/eda/
python main.py --mode train    --model logreg  # grouped 80/20 holdout
python main.py --mode train    --model lgbm --features current,lags,time_gaps,window_counts,time_since,sensor_rolling
python main.py --mode train    --model gru          # deep model 1 (MPS/CUDA if available)
python main.py --mode train    --model lstm         # recurrent control: the GRU with nn.LSTM, same sizes
python main.py --mode train    --model transformer  # deep model 2 (causal, RoPE)
python main.py --mode generate --model transformer --params '{"event_only": true}'
python main.py --mode cv       --model logreg  # grouped 5-fold CV + OOF error analysis
python main.py --mode tune     --model markov --trials 30
python main.py --mode evaluate --model logreg  # refit on all train, score the test set
python main.py --mode generate --model markov  # rollouts + sequence diagnostics
python main.py --mode blend --models transformer,gru,lgbm  # blend weights from saved holdout predictions
python main.py --mode blend_test               # saved weights on saved test predictions: the blend's test score
pytest                                         # unit + integration tests (synthetic data)
```

**Blending.** Every `--mode train` run saves the validation probabilities it
was scored on (`outputs/predictions/holdout_<name>.npz`) and every
`--mode evaluate` run its test probabilities (`test_<name>.csv`). `--mode blend`
reads only those files, so LightGBM and PyTorch never share a process. `<name>`
is the model name; pass `--tag` to keep several runs of one model type apart,
e.g. `--mode train --model transformer --params '{"seed": 1}' --tag tf_seed1`,
then `--models transformer,tf_seed1,gru`. The opt-in `scripts/run_all.sh blend`
stage reproduces the blend of the three final models.

Useful overrides: `--params '{"order": 2}'` (deep models also accept any
training setting, e.g. `'{"lr": 3e-4, "window": 128}'`), `--features current,lags,time_gaps`,
`--apply_tune_results outputs/metrics/tune_markov.json`.

Tuning (`--mode tune`, search spaces in `TuningConfig.search_spaces`) separates
two choices. `--sampler` decides which configuration to try next: `random`,
`tpe` (default) or `gp` (Gaussian-process Bayesian optimisation). `--pruner`
decides whether a trial that falls behind is stopped: `none`, `median`
(default) or `hyperband` (successive halving); `--pruner_min_steps` (default 5)
is how many epochs every trial gets first. A deep model reports the log
loss of its early-stopping set after every epoch, so it can be pruned between
epochs while the holdout split is only used for the trial's final score.
`--tag NAME` writes `outputs/metrics/tune_NAME.json`, which is rewritten after
every trial and records each trial's parameters, score, state, epochs and
seconds, e.g.
`python main.py --mode tune --model gru --trials 30 --sampler tpe --pruner hyperband --tag gru_tpe_hb`.

Every run writes `outputs/metrics/<mode>_<model>.json` and `latest.json`;
`python scripts/log_experiment.py --hypothesis ... --change ...` appends the
run to [`experiments.md`](experiments.md), the results table used in the report.

## Validation protocol

- Splits are **grouped by `sequence_id`** — a system never appears on both
  sides of a split.
- A *sample* is a cutoff row *t*: rows `0..t` are observed, the target is the
  event at `t+1`. Training uses every cutoff; validation uses only cutoffs
  whose observed prefix length is 90–220, matching the test prefixes.
- Feature groups are **causal** (only rows ≤ t of the same sequence), so the
  features of a test prefix's last row equal those of the same row inside a
  full sequence (`tests/test_row_features.py` checks every group).
- Models that early-stop carve their stopping set out of the *training*
  sequences (`TrainingConfig.early_stopping_fraction`), so reported
  validation scores are never the ones used to pick the epoch.
- Test prefixes are predicted unlabelled; the label file is read only
  afterwards, for scoring (`training/evaluator.py`, and `--mode blend_test`
  for a blend).
- Blend weights are fitted on holdout predictions only. The blend's reported
  validation score is cross-fitted: each validation sequence is blended with
  weights fitted on the other sequences. That removes the bias of choosing the
  weights, not that of having tuned the members on the same holdout split.
  `--mode blend_test` applies the saved weights, fits nothing, and refuses a
  member whose holdout and test runs used different configurations.

## Current results

| model | information used | holdout | 5-fold CV | test | brief's reference |
|-------|------------------|---------|-----------|------|-------------------|
| uniform | nothing | 2.6391 | — | 2.6391 | ~2.64 |
| prior | class frequency | 2.1655 | — | — | — |
| markov (order 1) | previous event | 1.7728 | 1.7746 ± 0.0032 | 1.8071 | ~1.81 |
| logreg | current row | 1.7247 | 1.7283 ± 0.0036 | 1.7529 | ~1.75 |
| lgbm | all 6 causal feature groups | 1.4808 | 1.4808 ± 0.0021 | 1.4809 | — |
| gru | last 64 raw rows | 1.4451 | 1.4479 ± 0.0026 † | 1.4644 | — |
| lstm | last 64 raw rows | 1.4455 | 1.4466 ± 0.0029 † | — | — |
| transformer (RoPE) | last 64 raw rows | 1.4244 | 1.4280 ± 0.0040 † | 1.4358 | — |
| blend (0.66 transformer + 0.26 gru + 0.08 lgbm) | the three models' saved predictions | **1.4170** | — | — | — |

LightGBM's CV and test rows use the Optuna-tuned parameters (tuned holdout
1.4776); its holdout row and the deep models use the defaults. The blend's test
score has not been run; its holdout score is cross-fitted.

† The deep models' CV ran on a CUDA GPU; their holdout and test numbers come
from Apple MPS. The two are not bit-identical: fold 1 of the CV is the holdout split, and the same
Transformer configuration scores 1.4209 there against 1.4244 on MPS (GRU: 1.4442
against 1.4451). Compare runs from the same machine only, and read differences
below about 0.004 between two single runs as noise. Pooled over the five folds
the Transformer beats the GRU by 0.0199 (paired 95% CI 0.0190–0.0209, bootstrap
over sequences) and the LSTM beats the GRU by 0.0013 (0.0006–0.0020).

A longer window does not help: on one GPU, 128 and 220 rows move no model by
more than 0.0026 in either direction (GRU and LSTM stay within 0.0005). The one
gain seen on MPS, the LSTM at 128 rows (-0.0026), is not reproduced on the GPU
(+0.0005). See `dana_*_w*` and `*_window128` in [`results/summary.md`](results/summary.md).

The test set has 900 prefixes, so one test score has a standard
error of about 0.04: rank models on holdout and CV. Ablations and generation
diagnostics are in [`results/summary.md`](results/summary.md); every run is in
[`experiments.md`](experiments.md).

## Architecture

The pipeline is decoupled into layers; each layer is chosen by name in
`configs/config.py` (or from the CLI), so a model, a feature group or a
representation can be swapped without touching the others.

```
CSV ─► data_loading ─► feature_engineering ─► samples ─► representations ─► modeling ─► training / tuning / generation ─► ensembling
       (sort, vocab)   (causal row features)  (cutoffs)  (tabular | sequence) (registry)  (holdout, CV, test, Optuna, rollouts)  (blend saved predictions)
```

```
configs/config.py        single source of truth: paths, columns, samples, features, models, tuning, generation, EDA
data_loading/            load + sort CSVs, event vocabulary, cutoff samples, grouped splits
data_exploration/        EDA: short summary + detailed report (position effects, transitions, how far back history
                         matters, what each column adds given the current event, train vs test prefixes) + plots
feature_engineering/     causal feature groups: current, lags, time_gaps, window_counts, time_since, sensor_rolling
representations/         tabular (one vector per cutoff) and sequence (lazy left-padded windows)
modeling/                BaseModel + MODEL_REGISTRY; uniform, prior, markov, logreg, lgbm, gru, lstm, transformer
training/                pipeline (shared fit/predict), trainer (holdout), cross_validator, evaluator (test)
hyperparameter_tuning/   Optuna, minimising validation log loss
generation/              autoregressive sampling + diagnostics (JSD, n-gram JSD, distinct-n, duplicates, NN similarity)
ensembling/              blend saved prediction files: mixture weights (EM), cross-fitted holdout score, test scoring
analysis/                per-class NLL, confusion matrix, calibration
scripts/log_experiment.py  append a run to experiments.md
tests/                   pytest suite on synthetic data
```

### Extending

**New model** — create `modeling/my_model.py` subclassing `BaseModel`
(classical) or `TorchSequenceModel` (deep: implement only `build_network`;
`modeling/torch_layers.py` has a ready per-position encoder), set
`input_kind`, register it in `modeling/__init__.py` (models with heavy
dependencies go in `LAZY_MODELS`), and add default params in
`ModelConfig.params` (plus a search space in `TuningConfig` if you tune it).
Models that see only past events can drive `--mode generate`: Markov always,
deep models when trained with `event_only: true`.

**New feature group** — add a causal function in
`feature_engineering/row_features.py`, register it in `FEATURE_GROUPS`, enable
it with `--features`. The causality test picks it up automatically.

**New representation** — implement `fit`/`transform` and register it in
`representations/__init__.py`; models select it through `input_kind`.
