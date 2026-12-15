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

The project story in report order (EDA → columns → tree baseline → GRU/LSTM →
Transformer → ensemble), with every number traced to a file, is in
[`docs/narrative.md`](docs/narrative.md).

The presentation is in [`slides/`](slides/): open `slides/index.html` in a
browser (arrow keys to move, N for speaker notes, F for full screen), or use
`slides/slides.pdf`. The speaker script is `slides/script.md`. Chart numbers
come from files in `results/` via `python scripts/slide_data.py`.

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
scripts/run_all.sh                       # all stages: eda baselines lgbm deep generate summary
scripts/run_all.sh lgbm summary          # or pick stages
scripts/run_all.sh deep_cv summary      # optional: 5-fold CV of Transformer, GRU and LSTM (~7 h on MPS)
scripts/run_all.sh final12               # THE FINAL MODEL: 12-member blend (holdout + test), its error analysis (~10 h on one A100)
scripts/run_all.sh final                 # four-member blend of single runs (holdout + test) (~7 h on MPS)
scripts/run_all.sh why_models why        # reference models and probes of what history the models use
python scripts/final_analysis.py         # error analysis, calibration and test intervals of a blend (--members, --out)
python scripts/seed_mean_compare.py      # holdout: seed-averaged Transformer vs GRU vs LSTM (needs final12)
python scripts/ensemble_size.py          # holdout: blends of 2-7 saved members (needs final + why_models)
python scripts/generation_structure.py   # longer-range diagnostics of the saved rollouts (needs generate)
```

Deep-model ablation switches (`--params`): `use_sensors`, `use_time_gap`,
`use_categoricals` (each `false` drops one input group), `rope`, `window`,
`event_only`. GRU and LSTM also take `readout` (`last` = final state only, the
default; `attn` = final state plus an attention-weighted mean of every
position). Generation settings: `--generation '{"temperature": 0.8, "top_k": 5}'`.

Encoding options (`--params`, all off by default, so the default networks and
their logged scores are unchanged):

| option | values | what it changes |
|---|---|---|
| `position` (Transformer) | `rope` (default), `none`, `sinusoidal`, `learned`, `alibi`, `time_rope`, `rope_time`, `rope_learned` | how the model learns row order: rotation by row index, nothing, vectors added to the input (fixed or trained, counted back from the cutoff row), a per-head distance penalty on the attention scores, rotation by elapsed time (alone, or on every second frequency pair), or rotation by row index together with the trained vectors |
| `position` (GRU, LSTM) | `none` (default), `learned` | `learned` adds a trained vector to every row that says how many rows it lies before the cutoff row |
| `time_encoding` | `log` (default), `fourier` | `fourier` adds sines/cosines of the gap to the previous row, and the time from each row to the cutoff row with its sines/cosines |
| `use_position` | `false`, `true` | adds how many rows of its sequence each row has behind it |
| `sensor_delta` | `false`, `true` | adds the change of every numeric column since the previous row |
| `lr_schedule` | `constant` (default), `cosine`, `plateau` | lowers the learning rate along half a cosine over `max_epochs`, or halves it after two epochs without improvement on the stopping set |

A deep model also accepts the hand-made feature groups as extra row inputs:
`--model transformer --features current,window_counts,time_since`.

Feature settings (`--feature_params`, a JSON dict of `FeatureConfig` fields):
`window` (rows behind `window_counts`, `time_gaps` and `sensor_rolling`,
default 20), `lag_k` (default 3) and `count_windows` (windows of the
`multi_window_counts` group, default 5, 10 and 40 rows: the same class shares
as `window_counts` over a shorter and a longer stretch of history). Changed
settings are written into the run file and into the prediction files, so a
blend refuses a member whose holdout and test runs used different ones.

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
stage reproduces the earlier three-model blend and the `final` stage the
four-member blend; the final 12-member blend is described under
*Final blend (12 members)* below.

Useful overrides: `--params '{"order": 2}'` (deep models also accept any
training setting, e.g. `'{"lr": 3e-4, "window": 128}'`), `--features current,lags,time_gaps`,
`--apply_tune_results outputs/metrics/tune_markov.json`.
`--drop_columns telemetry_ch_1,telemetry_ch_2,telemetry_ch_3,telemetry_ch_4,ambient_index`
removes raw side columns from every representation, including the rolling
features built from them (the EDA finds these five carry no information about
the next event; dropping them from the final LightGBM gives 1.4658 against
1.4665, paired 95% CI −0.0013 to −0.0002, row 192 of `experiments.md`).
Dropped columns are recorded in the run file and the log row.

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
| logreg | current row | 1.7247 | 1.7283 ± 0.0036 | 1.7526 | ~1.75 |
| lgbm | all 6 causal feature groups | 1.4808 | 1.4808 ± 0.0021 | 1.4809 | — |
| gru | last 64 raw rows | 1.4451 | 1.4479 ± 0.0026 † | 1.4644 | — |
| lstm | last 64 raw rows | 1.4455 | 1.4466 ± 0.0029 † | — | — |
| transformer (RoPE) | last 64 raw rows | 1.4244 | 1.4280 ± 0.0040 † | 1.4358 | — |
| blend (0.66 transformer + 0.26 gru + 0.08 lgbm) | the three models' saved predictions | 1.4170 | — | — | — |
| **final blend** (12 members, see below) | tuned transformer, gru, lstm + learned positions, 4 seeds each | **1.3917** | — | **1.4196** | — |

LightGBM's CV and test rows use the Optuna-tuned parameters (tuned holdout
1.4776); its holdout row and the other deep-model rows use the defaults. Apart
from the last row, this table shows the default configurations. The
three-model blend was never scored on the test set; blend holdout scores are
cross-fitted. The final 12-member blend is under *Final blend (12 members)*
below, and a four-member blend of single runs built in parallel (holdout
1.3969, test 1.4154) under *Four-member blend and error analysis*.

† The deep models' CV ran on a CUDA GPU; their holdout and test numbers come
from Apple MPS. The two are not bit-identical: fold 1 of the CV is the holdout split, and the same
Transformer configuration scores 1.4209 there against 1.4244 on MPS (GRU: 1.4442
against 1.4451). Compare runs from the same machine only, and read differences
below about 0.006 between two single runs as noise (the seed spread of the tuned
Transformer; 0.004 with default settings). Pooled over the five folds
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

### Final blend (12 members)

The final model blends 12 networks: the tuned Transformer, GRU and LSTM
(settings under *Hyperparameter search* below), each with learned position
vectors and each trained with four seeds (2210, 1, 2, 3). The mixture weights
were fitted on the holdout predictions (EM, row 202; the Transformer seeds get
0.56 in total, the LSTM seeds 0.30, the GRU seeds 0.14) and saved in
`results/blend_final_weights.json` before any test prediction existed. For the
test run every member was refit on all training sequences (`--mode evaluate`),
and `--mode blend_test` applied the saved weights once (rows 203–215).

| | holdout | test |
|-|---------|------|
| transformer, mean of 4 seeds | 1.4059 | 1.4293 |
| gru, mean of 4 seeds | 1.4084 | 1.4312 |
| lstm, mean of 4 seeds | 1.4060 | 1.4398 |
| mean of the 12 members | 1.4067 | 1.4334 |
| blend, fixed weights | 1.3917 (cross-fitted) | **1.4196** |

Blending gains about as much on the test set as on the holdout: 0.0138 below
the members' mean loss (paired 95% CI 0.0108–0.0169, bootstrap over the 900
test sequences), against 0.0150 on the holdout. Every member scores 0.018–0.037
worse on the test set than on the holdout. The untuned baselines show a gap of
the same size (Markov +0.034, logreg +0.028), so choosing the members on the
holdout explains at most a small part of it; the rest comes from which
prefixes the test set holds (one per sequence, 900 in all, against 118,157
cutoffs on the holdout). With a standard error of 0.044 for one test score, the
test set does not rank the three kinds: the LSTM seeds trail the Transformer
seeds by 0.010 on it (paired 95% CI 0.000–0.021) but are level on the holdout.
The numbers are in `results/blend_final_test.json` and
`results/blend_final_test_ci.json`.

The four-member blend below (one run per model family plus LightGBM, trained
on another machine) was built in parallel and also scored once on the test set:
1.3969 on the holdout and 1.4154 on test. The two test scores differ by less
than test noise, so the choice follows the holdout, as for every other choice
in this project: the 12-member blend is the final model.

To reproduce it, run `scripts/run_all.sh final12`. It reads each member's tag
and exact settings (seed included) from `member_configs` in
`results/blend_final_weights.json` (`scripts/final12_members.py`;
`tests/test_final12_members.py` checks that they rebuild the saved
configurations), runs `--mode train` and `--mode evaluate` for each member,
then `--mode blend`, `--mode blend_test`, the error analysis of the 12-member
blend (`results/final12/`) and the seed-averaged comparison of the three
networks (`results/final12/seed_means.json`). The members were trained on an
A100 GPU; CUDA and MPS runs are not bit-identical. The three-member blend of
the seed-2210 runs alone scores 1.3941 (row 216).

### Hyperparameter search (deep models)

Each study ran on one A100 at window 64 and chose its settings on the holdout
split. That split is fold 1 of the CV, so folds 2–5 never took part in a
search. The picked settings were then run through the full 5-fold CV against
the defaults (rows 157, 158 and 176 of `experiments.md`):

| model | default CV | picked settings CV | pooled difference (paired 95% CI) | folds 2–5 only |
|-------|------------|--------------------|-----------------------------------|----------------|
| gru | 1.4479 ± 0.0026 | 1.4366 ± 0.0028 | −0.0113 (−0.0120 to −0.0105) | −0.0115 |
| lstm | 1.4466 ± 0.0029 | 1.4370 ± 0.0027 | −0.0096 (−0.0104 to −0.0089) | −0.0095 |
| transformer | 1.4280 ± 0.0040 | 1.4169 ± 0.0028 | −0.0110 (−0.0118 to −0.0103) | −0.0118 |

The gain on the four folds the search never saw is as large as on the fold it
selected on, so it is not an artefact of keeping the best of the search's trials
(30 for the GRU and LSTM, 20 for the Transformer, of which 8 were pruned).

| model | picked settings (default in brackets) |
|-------|---------------------------------------|
| gru | hidden 96 (128), 3 layers (2), dropout 0.17 (0.1), lr 3.0e-4 (1e-3), weight decay 1e-2 (1e-4), `readout` attn (last) |
| lstm | hidden 128 (128), 2 layers (2), dropout 0.30 (0.1), lr 3.1e-4 (1e-3), weight decay 5.6e-4 (1e-4), `readout` attn (last) |
| transformer | d_model 96 (128), 8 heads (4), 4 layers (3), ff_mult 2 (4), dropout 0.16 (0.1), lr 1.6e-3 (1e-3), weight decay 1.7e-3 (1e-4) |

The exact values are the `best_params` of `results/tune_gru_gp.json`,
`tune_lstm_tpe.json` and `tune_tf_tpe_med.json`.

**On top of learned position vectors** (`"position": "learned"`) the same
settings still help, by a little more than half as much (rows 177 and 178):

| model + learned positions | default CV | picked settings CV | pooled difference (paired 95% CI) |
|---------------------------|------------|--------------------|-----------------------------------|
| gru | 1.4171 ± 0.0037 | 1.4107 ± 0.0028 | −0.0064 (−0.0070 to −0.0057) |
| transformer | 1.4146 ± 0.0022 | 1.4078 ± 0.0031 | −0.0068 (−0.0074 to −0.0062) |

The LSTM was checked on the holdout split only: 1.4107 → 1.4057.

**Seed spread of the picked settings** (learned positions, holdout split; the
default seed 2210 and seeds 1, 2, 3; rows 150, 152, 162, 163, 168, 171,
196–201). The seed fixes the initial weights, the order of the training
samples and the dropout masks, and nothing else: the split is the same.

| model + learned positions | seeds 2210 / 1 / 2 / 3 | mean | std |
|---------------------------|------------------------|------|-----|
| transformer | 1.4021 / 1.4082 / 1.4065 / 1.4067 | 1.4059 | 0.0026 |
| gru | 1.4076 / 1.4086 / 1.4083 / 1.4089 | 1.4084 | 0.0006 |
| lstm | 1.4057 / 1.4063 / 1.4054 / 1.4066 | 1.4060 | 0.0005 |

Averaged over the four seeds, the Transformer and the LSTM are level (paired
difference −0.0001, 95% CI −0.0011 to +0.0009) and the GRU is 0.0025 behind
(−0.0035 to −0.0014 against the Transformer). The picked Transformer moves
more with the seed than the default one (1.4115–1.4124 over four seeds), so
its first run, 1.4021, flatters it: quote the CV figures or the seed mean
rather than a single holdout run. With the picked settings, Fourier time
features add nothing on top of learned positions (1.4017 against 1.4021,
row 193), and the one run with sinusoidal positions (1.4105, row 194) is
behind every learned-position seed.

**What the gain is made of** (holdout, one change at a time, no position
vectors). The learning rate alone (1e-3 → 3e-4) gives the GRU −0.0073 of its
−0.0103 and the LSTM −0.0046 of its −0.0101. The Transformer's learning rate
alone (1e-3 → 1.6e-3) gives nothing (+0.0013 against −0.0080 for all picked
settings): its gain comes from the shape and the regularisation. With position
vectors the picked shape alone gives −0.0047, the learning rate alone −0.0025.

**Search methods** (GRU, 30 trials each, same seed, so the first 10 trials are
identical):

| sampler / pruner | best holdout | finished trials better than the default (1.4442) | epochs trained |
|------------------|--------------|--------------------------------------------------|----------------|
| random / none | 1.4383 | 15 of 30 | 486 |
| TPE / none | 1.4361 | 22 of 30 | 634 |
| Gaussian process / none | 1.4339 | 24 of 30 | 669 |
| TPE / Hyperband | 1.4379 | 13 of 17 (13 pruned) | 367 |

The model-based samplers spend more of their trials in the good region. With
one study per method, the gaps between the best scores (0.002–0.004) are the
size of single-run noise and do not rank the methods. Hyperband trains 42%
fewer epochs than TPE without pruning, but it stops slow learners early — low
learning rates and deeper networks, which are the best GRU settings.

Several picked values sit at the edge of their range, so each was probed past
it on the holdout split (rows 164–167, 169, 170 and 173–175): hidden 64, a
fourth GRU layer, 5 and 6 Transformer layers, a higher Transformer learning
rate, the `last` readout, and half the recurrent learning rate with a 60-epoch
limit. None gives a gain that clears seed noise; the largest, half the GRU
learning rate, is −0.0021 for 44 epochs instead of 30.

### Four-member blend and error analysis

This blend uses one run per model family. The final model is the 12-member
blend above; the error analysis below was run on this four-member blend. The
same analysis of the 12-member blend (`results/final12/final_analysis.md`,
used in the report) gives the same picture: the nine rarest classes are 23% of
the cutoffs and 44% of the loss, the loss is 1.59 right after a change point
and 0.82 inside runs of 5–10, and temperature scaling gains 0.00003.

`scripts/run_all.sh final` refits the best configuration of each model family
once on the holdout split (for the blend weights) and once on all training
sequences (for the test set), then blends them:

- `tf_final`, `gru_final`, `lstm_final`: the picked settings above plus `"position": "learned"`, window 64;
- `lgbm_final`: the Optuna-tuned parameters with all six feature groups plus `multi_window_counts`.

The mixture weights are fitted on the holdout predictions only; the blend's
holdout score is cross-fitted (weights fitted on four fifths of the validation
sequences, scored on the fifth), and `--mode blend_test` applies the saved
weights to the test predictions without fitting anything. The test set was
scored once, after every choice was fixed. Run `python scripts/final_analysis.py`
for the tables and figures below (`results/final/final_analysis.md`).

| model | holdout | test | test 95% CI | test accuracy | blend − model on test (paired 95% CI) |
|---|---|---|---|---|---|
| tf_final | 1.4071 | 1.4275 | 1.342–1.511 | 0.572 | −0.0121 (−0.0225 to −0.0018) |
| gru_final | 1.4081 | 1.4288 | 1.347–1.510 | 0.570 | −0.0134 (−0.0243 to −0.0030) |
| lstm_final | 1.4060 | 1.4238 | 1.343–1.506 | 0.570 | −0.0083 (−0.0178 to +0.0008) |
| lgbm_final | 1.4665 | 1.4738 | 1.390–1.554 | 0.554 | −0.0584 (−0.0831 to −0.0339) |
| **blend** (0.372 tf + 0.234 gru + 0.372 lstm + 0.022 lgbm) | **1.3969** | **1.4154** | 1.334–1.496 | 0.574 | — |

Test intervals are bootstraps over the 900 test prefixes. A single test score
is uncertain to about ±0.08, but the paired differences are much tighter
because every model is scored on the same prefixes: the blend beats the
Transformer and the GRU on test, and its gain over the LSTM (−0.008, the same
size as on the holdout split) is not resolved by 900 prefixes.

**Ensemble size.** `python scripts/ensemble_size.py` blends the four final
members and the three reference models of `why_models` on the holdout split
(`results/final/ensemble_size.md`). Cross-fitted weighted blends of 4, 5 and
7 members score 1.3969, 1.3964 and 1.3961: three more members gain 0.0008,
under the seed spread of one run (0.002–0.006), and the reference models have
no test predictions. Equal-weight averages are best with 3–5 members
(1.3969–1.3971) and worse with all 7 (1.4014). This blend keeps the four. The
candidates here are one run per configuration; adding more seeds of the tuned
members does help (3 → 12 members: 1.3941 → 1.3917 on the cluster runs, see
*Final blend (12 members)*).

**LightGBM barely enters the blend** (weight 0.022, against 0.08 in the blend
of the default models). Its per-sample loss is the least correlated with the
others (0.95 against 0.98 among the networks), but it is 0.06 nats worse, and
with learned position vectors the networks already capture what its count and
time-since features add (see *What history the models use* below).

**Temperature scaling is not used.** A single temperature fitted by
cross-fitting on the holdout split changes no model by more than 0.0008
(fitted T between 0.99 and 1.035), under the 0.002 that was set in advance as
the bar for adopting it. Training on log loss with early stopping on log loss
already gives calibrated probabilities (holdout ECE 0.006 for the blend; see
`results/figures/final_reliability.png`).

**Where the loss comes from** (holdout, blend; `results/figures/final_nll_by_class.png`,
`final_confusion_blend.png`, `final_nll_slices.png`):

- *Rare next events.* The nine least frequent classes are 23% of the cutoffs
  but 45% of the loss; each is predicted only 0.5–1.1 nats better than its base
  rate. RECOVERY is 30% of the cutoffs and 9% of the loss (0.41 nats, 95%
  top-1 recall). As the top-1 guess, most rare events are assigned to RECOVERY,
  as expected from a well-calibrated model of a skewed distribution.
- *Change points.* Right after the current event has changed (run length 1)
  the loss is 1.60; inside a run of 5–10 equal events it is 0.83, and past 10
  it rises again (1.09) as runs end at unpredictable points.
- *Time gaps.* Loss rises steadily with the gap to the previous row, from 1.35
  in the shortest fifth to 1.44 in the longest.
- *Prefix length.* No trend between 90 and 220 rows (1.38–1.42): a longer
  history does not make the next event easier to predict.
- *Diversity.* The blend beats the best member on 54.5% of samples. Picking
  the best member per sample (an unreachable oracle) would score 1.235, so the
  members disagree a lot sample by sample, but not in a way a fixed weighting
  can use.

### What history the models use

`scripts/run_all.sh why_models why` trains three reference models on the
holdout split (`gru_plain`: GRU defaults; `gru_learned`: the same plus
`"position": "learned"`; `tf_rope`: Transformer defaults) and runs
`scripts/why_analysis.py` on them and on the final models. Nothing in it reads
the test set. Outputs: `results/why/*.json`, figures `results/figures/why_*.png`.

**The data: the next event depends on about the last 35 rows.** The mutual
information between the next event and the event k rows earlier falls from
0.39 nats (k = 1) to 0.055 (k = 20), bends there, and reaches a floor of about
0.006 nats by k ≈ 35, which is information about the sequence as a whole
(`why_history_in_the_data.png`, left). An order-k Markov table on event types
alone stops improving at k = 3 (1.652; order 4: 1.742, too sparse), so the
older rows do not matter as exact patterns: they matter through *which event
types occurred recently and how long ago*. For the event types whose
time-since feature LightGBM uses most, the latest occurrence lies inside a
16-row window at only 34–66% of the cutoffs, inside 48 rows at 58–91%
(right panel).

**LightGBM relies on exactly that summary.** By split gain its features are
count shares over windows (46%: 5 rows 24%, 10 rows 7%, 20 rows 11%, 40 rows 4%)
and time since the latest event of each type (27%); the last three events
as such get 2% (`why_lgbm_gain_by_group.png`). Dropping the count shares or the
time-since group costs 0.030 and 0.025 (rows 25 and 26 of `experiments.md`),
dropping the lags 0.003.

**The networks use the same range.** When the rows older than the last k are
replaced by another cutoff's rows (left panel of `why_context_curve.png`),
every network gains 0.09–0.13 between 24 and 48 rows of its own history and at
most 0.001 beyond 48. Masking the old rows as padding instead (right panel)
approaches the same curve from about 24 rows up, but below that it is also telling the model it is at the start
of a sequence, which costs on its own (up to 3.58 nats with one row, worse than
a uniform guess). By gradient × input, 70–74% of the attribution falls on the
last 16 rows and 17–21% on rows 16–31, the same in every model.

**Why a short window is enough, and why a longer one hurts the plain GRU.**
The window sweeps above give the plain GRU its best score at 32–36 rows
(1.424–1.426) and 1.445 at 64, while 16 rows lose 0.05. This matches the data:
a 32–36-row window holds nearly all the information, and inside it "this event
type occurred somewhere in the window" is itself a recency feature. At 64
rows the same memory no longer separates recent from older events, unless the
model knows where each row sits.

**What learned position vectors add.** With rows-back vectors the GRU reaches
1.4145 against 1.4451 without them (−0.031), and longer windows stop hurting
(1.411–1.414 from 48 to 128 rows). The probes locate the gain: with 24 rows of
own history the two GRUs score the same (1.549 against 1.540), and the gap
opens at 32 rows (−0.018) and 48 rows (−0.030). The vectors do not move the
attribution (both GRUs: 70–72% on the last 16 rows); they let the network use
rows 24–48 back better, the range where it matters whether an event is 20 or 40
rows old. In the Transformer the effect is visible in the attention
(`why_attention_by_lag.png`): with learned vectors, the first layer's
attention drops by a factor of about ten at 20 rows back and layers 2–3 drop
as sharply between 22 and 37 rows, at the knee and the floor of the information
curve, so the model has learned count windows with sharp edges; the last layer
spreads over the whole window. With RoPE the attention decays smoothly with distance and has no such
edges, and the last layer gives half as much weight to rows beyond 32 (7% against
15%). Both kinds of position code give distance, but RoPE puts it only into
the attention weights, while learned vectors add it to every row's content.

### Generated sequences: longer-range structure

`--mode generate` scores marginals, 2/3-grams, diversity and memorisation
(`results/summary.md`). `python scripts/generation_structure.py` adds three
checks that reach further, from the saved rollouts (200 holdout prefixes × 10
samples × 30 steps; `results/generation/structure.md`,
`results/figures/generation_structure.png`):

- *Lag-k pair JSD* (events k steps apart, k ≤ 16; mean of 20 size-matched
  subsets). The event-only Transformer at temperature 1.0 stays at the
  real-vs-real floor at every lag (lag 8: 0.0143 vs 0.0124, one-subset SD
  0.0016). The order-1 Markov chain matches lag 1 (0.0125) but is 2× the floor
  at lag 2 and about 4× at lags 4 and 8: realistic transitions, unrealistic
  ordering. Temperature 0.8 and top-k 5 are 2.5–5× the floor up to lag 8.
- *Run-length JSD* (bursts of one repeated event): Transformer and GRU at the
  floor (0.0009 vs 0.0011); truncated decoding makes bursts too long (0.006).
- *Prefix-affinity gain*: how much more a 10-step block resembles its own
  prefix's event mix than the other prefixes' (0 = it no longer reflects which
  system it continues). Real continuations: 0.029 ± 0.010 in steps 1–10. The
  networks match that (0.029–0.030); the Markov chain reaches 0.017 ± 0.004 and
  is at 0.001 ± 0.004 by steps 21–30 (Transformer 0.012 ± 0.005).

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
feature_engineering/     causal feature groups: current, lags, time_gaps, window_counts, multi_window_counts, time_since, sensor_rolling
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
