# EventFlow: project narrative

The story of the project in the order the report and the talk tell it, with
every number taken from a file in this repository. Log loss is in nats; lower
is better. "Holdout" is the grouped 80/20 split (5,200 / 1,300 sequences,
118,157 validation cutoffs with prefix length 90–220). "Row N" means row N of
[`experiments.md`](../experiments.md).

## Ambiguities resolved

| term in the notes | what it is in the repo |
|---|---|
| **ED** | The exploratory data analysis: `data_exploration/` (`python main.py --mode eda`, writes `outputs/eda/eda_summary.json`, `eda_detail.json` and 8 figures). |
| **"text length … ~32 weeks"** | History length in **rows** (events), not text or weeks. The EDA measures how much the event *k* rows back tells about the next event; it drops by two thirds between 24 and 32 rows (below). |
| **"667 rows" for LightGBM** | Not found anywhere: no file, log row or setting has this value. What the code builds is **one sample per cutoff row** (959,058 training samples on the holdout split) with **204 model columns** from **7 feature groups**. If "667" was "6 / 7 groups", that matches: 6 groups at first, 7 with `multi_window_counts`. To be confirmed by the note's author. |
| **"C"** | No ensemble or deep-model setting is called `C`. The only `C` in the code is the inverse regularisation strength of the logistic-regression template baseline (`configs/config.py`, `"logreg": {"C": 1.0}`); `data_loading/vocab.py` also writes C for the number of classes. The behaviour the note describes (runs of one configuration that differ, and averaging that steadies them) matches the **random seed**. The measured spread is **0.002–0.006 nats** per single run, not 0.0x. To be confirmed by the note's author. |
| **5-, 7- and 12-model ensembles** | Not in the repo: no log row, result file, prediction file or branch has them. The repo's blends have 3 members (row 45) and 4 members (the final blend, rows 187–188). A holdout-only check with the 7 prediction sets that exist was added (`scripts/ensemble_size.py`, below). |
| **Position-encoding change** | Commit `32fbcba` (Percy, 7 Dec): option `"position": "learned"` replaces RoPE in the Transformer and is added to the GRU and LSTM. A trained vector per *rows back from the cutoff row* is added to every row's input encoding. Details in section 6. |

## 1. EDA: what the data is and how far back it matters

**Approach.** Every EDA number is measured at *test-like cutoffs* (prefix
length 90–220, like the 900 test prefixes), and most are conditional mutual
informations net of a shuffled baseline: how much a column or a past event
tells about the *next* event once the *current* event is known. That asks the
question that matters for modelling, which is what a column adds on top of
the obvious predictor, and the shuffled baseline removes the bias of
estimating it from finite counts.

**Data.** 6,500 training sequences (1,203,963 rows, 26 columns, 120–250 rows
each); 900 test prefixes of 90–220 rows. 14 event types, highly skewed
(RECOVERY is 30% of the next events at cutoffs). Baselines: uniform 2.6391,
class prior 2.1655, Markov order 1 1.7728, course template (logistic
regression on the current row) 1.7247.

## 2. Column pruning and the history cutoff

**History stops mattering after about 32 rows.** I(next event; event *k*
rows back | current event), net of the shuffled baseline
(`outputs/eda/eda_detail.json`, `history.lag_information`):

| k | 1 | 2 | 4 | 8 | 16 | 24 | **32** | 48 | 64 | 80 |
|---|---|---|---|---|---|---|---|---|---|---|
| nats | 0.0996 | 0.0831 | 0.0608 | 0.0422 | 0.0307 | 0.0176 | **0.0061** | 0.0037 | 0.0028 | 0.0019 |

The recurrent models' window sweeps agree (section 5), and the
resampled-context probe shows every network gains 0.09–0.13 between 24 and 48
rows of its own history and at most 0.001 beyond 48 (README, *What history the
models use*).

**Columns that carry nothing.** Per numeric column, information about the
next event given the current one (`eda_detail.json`, `numeric.columns`):

| column | about the current event | about the next event | shuffled baseline |
|---|---|---|---|
| `telemetry_ch_1` … `telemetry_ch_4` | 0.0000–0.0002 | −0.0000 to 0.0001 | ≈0.0015 |
| `ambient_index` | 0.0011 | 0.0007 | 0.0014 |
| `acoustic_level` (weakest kept) | 0.0084 | 0.0018 | 0.0015 |
| `vibration_reading` (strongest) | 0.1369 | 0.0301 | 0.0015 |

The four telemetry channels and `ambient_index` are below their shuffled
baselines: they are noise for this task. The categorical context columns are
the same (`subsystem`, `shift_code`, `operator_group`, `firmware_channel`:
≤ 0.0001 nats; `device_family` 0.0006), and removing all of them from the
Transformer changes nothing (row 34: 1.4247 against 1.4244).

The sensors as a group must stay: without them the Transformer loses 0.015
(row 32: 1.4395), and with no side columns at all 0.032 (row 37: 1.4566).
Dropping only the five uninformative sensors from the final LightGBM:
**1.4658 against 1.4665**, a paired difference of −0.0007 (95% CI
−0.0013 to −0.0002, bootstrap over sequences) with 15 fewer numeric columns
(row 192; `python main.py … --drop_columns
telemetry_ch_1,telemetry_ch_2,telemetry_ch_3,telemetry_ch_4,ambient_index`).
The five can be dropped. The final models were trained before this check and
still include them; the gain is too small to justify refitting.

## 3. Row construction for the tree model

A tree model sees one vector per sample, so the history has to be summarised
by hand (`feature_engineering/row_features.py`, `representations/tabular.py`):

- **Sample = cutoff row *t*** of a training sequence: rows 0..*t* are
  observed, the target is the event at *t*+1. Training uses every cutoff
  (959,058 on the holdout split); validation uses cutoffs with prefix length
  90–220 (118,157).
- **Every feature of row *t* uses only rows ≤ *t*** of the same sequence
  (shifts, cumulative sums, forward fills), so the features of a test
  prefix's last row equal those of the same row inside a full sequence.
  `tests/test_row_features.py` checks this for every group.

| group | what it summarises | columns |
|---|---|---|
| `current` | the raw row: event type, 5 categorical context columns, severity, 16 sensors | 6 cat + 17 num |
| `lags` | event types of the previous 3 rows | 3 cat |
| `time_gaps` | gap to the previous row, the 2 gaps before it, mean gap over 20 rows | 4 |
| `window_counts` | share of each event type among the last 20 rows | 14 |
| `multi_window_counts` | the same shares over the last 5, 10 and 40 rows | 42 |
| `time_since` | time since the latest occurrence of each event type | 14 |
| `sensor_rolling` | 20-row rolling mean of each sensor and the current deviation from it | 32 |

123 numeric + 9 categorical columns; after one-hot encoding, **204 model
columns**.

**Only the last one or two events matter as exact events.** A Markov table on
event types gains 0.099 from order 1 to 2 (1.7728 → 1.6738), 0.022 from 2 to 3
(1.652) and overfits at 4 (1.742). Removing the three event lags from
LightGBM costs only 0.003 (row 23), against 0.030 for the 20-row class shares
(row 25) and 0.025 for time-since (row 26): what matters further back is
*which* events happened and *how long ago*, not their order. The 20-row
feature window is the best single window (8 rows: 1.5082, 20: 1.4808, 48:
1.5109; rows 67–72), and adding shares over 5, 10 and 40 rows gains 0.011
(row 73).

## 4. Tree baseline: LightGBM

| LightGBM | holdout | 5-fold CV | test |
|---|---|---|---|
| 6 groups, default parameters | 1.4808 | — | — |
| 6 groups, Optuna-tuned | 1.4776 | 1.4808 ± 0.0021 | 1.4809 |
| 7 groups, tuned (`lgbm_final`) | **1.4665** | — | **1.4738** |

LightGBM beats every classical baseline by a wide margin but stays 0.06 nats
behind the sequence models (section 5–6: 1.406–1.408 holdout, 1.424–1.429
test). It is the baseline the networks are compared with, not a final model;
in the final blend its weight is 0.022.

## 5. GRU and LSTM

Recurrent networks are the natural first choice for this data: they read the
raw rows in order, so the history does not need to be summarised by hand, and
their state carries what happened before.

**Defaults** (window 64, 2 layers × 128): GRU 1.4451, LSTM 1.4455 on holdout;
5-fold CV 1.4479 ± 0.0026 and 1.4466 ± 0.0029. Both already beat the tuned
LightGBM (1.4776 on the same 6 groups) by about 0.03.

**Window.** On one GPU (rows 52–57, 80–88, 126–127):

| window (rows) | 16 | 24 | 32 | 36 | 48 | 64 | 128 | 220 |
|---|---|---|---|---|---|---|---|---|
| GRU | 1.4951 | 1.4468 | 1.4296 | **1.4238** | 1.4456 | 1.4442 | 1.4444 | 1.4439 |
| LSTM | 1.4936 | 1.4483 | **1.4313** | 1.4383 | 1.4421 | 1.4436 | 1.4442 | 1.4435 |

Without position information the recurrent models are best at 32–36 rows, the
same horizon the EDA finds.

**Hyperparameter search** (Optuna, 30 trials each at window 64, chosen on the
holdout split, then checked by 5-fold CV against the defaults):

| model | default CV | tuned CV | difference (paired 95% CI) | on the 4 folds the search never saw |
|---|---|---|---|---|
| GRU | 1.4479 | 1.4366 | −0.0113 (−0.0120 to −0.0105) | −0.0115 |
| LSTM | 1.4466 | 1.4370 | −0.0096 (−0.0104 to −0.0089) | −0.0095 |

Tuning helps, and not because of selecting on the holdout fold: the gain is as
large on the folds the search never saw. Most of it is the learning rate
(1e-3 → 3e-4 gives the GRU −0.0073 of −0.0103). Picked settings: GRU hidden 96,
3 layers, dropout 0.17, lr 3.0e-4, weight decay 1e-2, attention readout; LSTM
hidden 128, 2 layers, dropout 0.30, lr 3.1e-4, weight decay 5.6e-4, attention
readout (`results/tune_gru_gp.json`, `tune_lstm_tpe.json`).

## 6. Transformer: context length and position encoding

**Context length barely matters from 48 rows up.** Causal Transformer, RoPE,
one GPU (rows 82, 89, 58–60, 90):

| window (rows) | 32 | 48 | 64 | 96 | 128 | 220 |
|---|---|---|---|---|---|---|
| holdout | 1.4285 | 1.4212 | **1.4209** | 1.4223 | 1.4228 | 1.4235 |

From 48 to 220 rows the scores stay within 0.003 of each other (single-run
noise is about 0.004). Shorter windows do hurt: 32 rows costs 0.008, and 16
rows 0.066 (row 35). Window 64 was kept.

**The position-encoding change** (commit `32fbcba`). The default Transformer
gets order from RoPE: queries and keys are rotated by their row index, so
attention scores depend on the distance between two rows. The change adds an
option `"position"`; `learned` switches RoPE off and instead

- keeps a table of `window` trained vectors (`nn.Embedding(window, d_model)`);
- indexes it by **rows back from the cutoff row** (the last row is 0, the one
  before it 1, …), not by position in the window, so a row's vector does not
  depend on how much padding the window has;
- adds that vector to the row's input encoding before the first layer
  (`modeling/transformer_model.py`, `_added_positions`).

The GRU and LSTM get the same table (`modeling/torch_layers.py`,
`rows_back_embedding`, `add_rows_back`), multiplied by the padding mask so
padded slots stay empty. Other options in the same commit, for comparison:
`sinusoidal` (fixed sin/cos vectors, same rows-back index), `alibi`, RoPE by
elapsed time, and RoPE plus learned vectors.

| model (window 64, one GPU) | without | with `learned` | seeds with `learned` |
|---|---|---|---|
| Transformer (RoPE → learned) | 1.4209 (4 seeds: mean 1.4229) | 1.4123 | 4 seeds, mean 1.4120 (rows 100, 114–116) |
| GRU | 1.4442 | 1.4131 | 3 seeds, mean 1.4140 (rows 121, 140–141) |
| LSTM | 1.4436 | 1.4107 | 2 seeds: 1.4107, 1.4150 (row 144) |

Fixed sinusoidal vectors do as well as learned ones (3 seeds 1.4108–1.4120);
ALiBi is worse (+0.039, row 102), and so is rotating by elapsed time (+0.017,
row 103); RoPE on top of learned vectors adds nothing (row 120). With learned
vectors the recurrent models no longer prefer a short window (GRU 1.411–1.414
from 48 to 128 rows). The probes in the README (*What history the models use*)
show why: the vectors let a network tell a 20-row-old event from a 40-row-old
one, and the Transformer's attention then shows sharp edges at 20 and 22–37
rows back, where the EDA's information curve bends and flattens.

With learned positions and the tuned settings the three final members score
1.4071 (Transformer), 1.4081 (GRU) and 1.4060 (LSTM) on holdout.

## 7. Ensemble

**Single runs fluctuate.** The same configuration trained with a different
random seed moves by:

| configuration | seeds | spread |
|---|---|---|
| Transformer, RoPE, default | 1.4209 / 1.4240 / 1.4248 / 1.4217 | 0.0039 |
| Transformer, learned, default | 1.4123 / 1.4115 / 1.4124 / 1.4118 | 0.0009 |
| Transformer, learned, tuned | 1.4021 / 1.4082 | 0.0061 |
| GRU, window 32 | 1.4296 / 1.4301 / 1.4280 | 0.0021 |
| LSTM, window 32 | 1.4313 / 1.4333 / 1.4312 | 0.0021 |

So differences under about 0.004 between two single runs are noise, and an
average of several networks is both better and steadier than any one of them.

**Final blend.** The final ensemble mixes the four final members with weights
fitted on holdout predictions (cross-fitted for its holdout score) and was
scored on the test set once:

| | holdout | test |
|---|---|---|
| best single member (LSTM) | 1.4060 | 1.4238 |
| **blend** (0.372 TF + 0.234 GRU + 0.372 LSTM + 0.022 LightGBM) | **1.3969** | **1.4154** |

On test the blend is better than the Transformer (−0.012, paired 95% CI
−0.023 to −0.002) and the GRU (−0.013); against the LSTM the gain (−0.008) is
not resolved by 900 prefixes.

**How many members?** No 5-, 7- or 12-model runs exist in the repo (see the
ambiguities table). `scripts/ensemble_size.py` checks the question on holdout
with the 7 prediction sets there are: the four final members plus three
reference models (GRU with learned positions, RoPE Transformer, plain GRU)
trained on the same split (`results/final/ensemble_size.md`):

| members | equal-weight average | cross-fitted weighted blend |
|---|---|---|
| best 2 (TF + LSTM) | 1.3981 | — |
| 4 final members | 1.4015 | **1.3969** |
| + GRU with learned positions (5) | 1.3999 | 1.3964 |
| all 7 | 1.4014 | 1.3961 |

With equal weights more members stop helping once weaker models come in; the
best subsets have 3–5 members (1.3969–1.3971). With fitted weights, going from
4 to 7 members gains 0.0008, a fifth of the seed spread of one run. The spread
between subsets shows why averaging steadies the result: two members chosen
differently differ by up to 0.041, four by 0.016, six by 0.005.

**Choice: the 4-member blend.** A larger blend is not clearly better on
holdout, and it could not be scored on test without refitting the three
reference models on all training data and looking at the test set a second
time. If 5-, 7- and 12-model runs from the notes exist outside the repo, they
should be logged with their member lists before they are reported.

## Presentation outline

1. **Task and evaluation**: next event from a prefix; log loss; grouped holdout + 5-fold CV; test scored once. Baselines 2.64 → 1.72.
2. **EDA**: test-like cutoffs, conditional information net of shuffling. History reach curve (falls to 0.006 nats at 32 rows).
3. **Columns**: 5 sensors and the categorical context carry no information; sensors as a group are worth 0.015.
4. **Rows for the tree model**: one sample per cutoff, causal features, 7 groups → 204 columns; the last 1–2 events plus recent class shares and time-since.
5. **LightGBM baseline**: 1.4808 → 1.4665 (tuning + multi-window shares); test 1.4738; 0.06 behind the networks.
6. **GRU / LSTM**: raw rows; window sweep best at 32–36; tuning −0.011 / −0.010 on CV, holding on unseen folds.
7. **Transformer**: context length flat from 48 rows; learned rows-back vectors: −0.009 for the Transformer (instead of RoPE), −0.031 for the GRU; attention-edge figure.
8. **Ensemble**: seed spread 0.002–0.006; 4-member blend 1.3969 holdout, **1.4154 test**; ensemble-size check; why 4.
9. **Error analysis and limits**: rare classes 23% of cutoffs / 45% of loss; change points; long gaps.
10. **Generation** (required section; see README and `results/summary.md`).
