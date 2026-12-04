# EventFlow Experiment Log

One row per experiment. Append rows with `scripts/log_experiment.py` right
after a run; fill **Verdict** by hand.

- **mode**: `holdout` (grouped 80/20 split), `cv` (grouped 5-fold),
  `test` (refit on all training sequences, scored once on the provided test
  set — never used for model selection), `generate` (rollout diagnostics).
- **score**: multiclass log loss on test-like validation cutoffs (observed
  prefix length 90–220), lower is better; `cv` shows mean ± std over folds.
- **delta**: score − previous row of the same mode.
- **Verdict**: `work` (improves by > 2× CV std) / `pending` (|delta| < 1× std) /
  `not work` (worse by > 2× std).

| id | time | mode | setting | hypothesis | change | score | delta | verdict | author | notes |
|----|------|------|---------|------------|--------|-------|-------|---------|--------|-------|
| 0 | 2026-11-14 13:12 | holdout | uniform {}; features=current | Reference: equal probability for all 14 classes | baseline | 2.6391 | — |  | Percy | should equal ln 14 = 2.639 |
| 1 | 2026-11-14 13:12 | holdout | prior {"smoothing": 1.0}; features=current | Reference: class frequency, no history | baseline | 2.1655 | -0.4736 |  | Percy |  |
| 2 | 2026-11-14 13:12 | holdout | markov {"alpha": 1.0, "order": 1}; features=current | Reference: previous-event transition table (order-1 Markov) | baseline | 1.7728 | -0.3927 |  | Percy | brief reports ~1.81 on test |
| 3 | 2026-11-14 13:12 | holdout | logreg {"C": 1.0, "max_iter": 400}; features=current | Reference: course template, current row only | baseline | 1.7247 | -0.0481 |  | Percy | brief reports ~1.75 on test |
| 4 | 2026-11-14 13:12 | cv | markov {"alpha": 1.0, "order": 1}; features=current | CV noise level for the transition-table baseline | baseline | 1.7746 ± 0.0032 | — |  | Percy |  |
| 5 | 2026-11-14 13:14 | cv | logreg {"C": 1.0, "max_iter": 400}; features=current | CV noise level for the template baseline | baseline | 1.7283 ± 0.0036 | -0.0463 |  | Percy |  |
| 6 | 2026-11-14 13:14 | test | uniform {}; features=current | Pipeline sanity vs brief (~2.64) | baseline | 2.6391 | — |  | Percy | test set, not used for selection |
| 7 | 2026-11-14 13:14 | test | markov {"alpha": 1.0, "order": 1}; features=current | Pipeline sanity vs brief (~1.81) | baseline | 1.8071 | -0.8320 |  | Percy | test set, not used for selection |
| 8 | 2026-11-14 13:14 | test | logreg {"C": 1.0, "max_iter": 400}; features=current | Pipeline sanity vs brief (~1.75) | baseline | 1.7529 | -0.0542 |  | Percy | test set, not used for selection |
| 9 | 2026-11-14 13:14 | generate | markov {"alpha": 1.0, "order": 1}; features=current | Order-1 Markov as a first event generator | baseline | 3gram_jsd=0.1103 | — |  | Percy | superseded by the size-matched JSD row below |
| 10 | 2026-11-14 13:23 | generate | markov {"alpha": 1.0, "order": 1}; features=current | Order-1 Markov as a first event generator (JSD size-matched to floor) | diagnostics: generated and real-vs-real floor scored on the same 488 rows | 3gram_jsd=0.1256 | +0.0153 |  | Percy | real-vs-real floor: 2gram 0.012, 3gram 0.094 |
| 11 | 2026-11-15 13:19 | holdout | lgbm {"bagging_fraction": 0.8, "bagging_freq": 1, "early_stopping_rounds": 50, "feature_f… | Causal history features + boosted trees beat the current-row template (1.725) | lgbm on all 6 causal feature groups | 1.4808 | -0.2439 | work | Percy | early-stopped at 309 rounds; top gain: since_RECOVERY 17%, since_COOLING_FAULT 10%; train 1.360 (overfits) |
| 12 | 2026-11-15 13:38 | holdout | gru {"cat_dim": 8, "d_model": 128, "dropout": 0.1, "event_dim": 32, "event_only": false, … | A GRU over the last 64 raw rows learns history without hand-crafted features | gru W=64, 2x128, raw row inputs | 1.4451 | -0.0357 | work | Percy | best epoch 8/13, 215k params; train 1.431 (little overfit); ~90 s/epoch on MPS |
| 13 | 2026-11-15 14:22 | holdout | transformer {"cat_dim": 8, "d_model": 128, "dropout": 0.1, "event_dim": 32, "event_only":… | A causal RoPE Transformer over the same window matches or beats the GRU | transformer W=64, 3 layers d=128, RoPE | 1.4244 | -0.0207 | work | Percy | best epoch 17/22, 612k params; train 1.404; ~2 min/epoch on MPS |
| 14 | 2026-12-04 17:57 | holdout | lgbm {"bagging_fraction": 0.8, "bagging_freq": 1, "early_stopping_rounds": 50, "feature_f… | Ablation reference: all 6 causal feature groups | lgbm full feature set (reference for leave-one-out rows) | 1.4808 | +0.0564 |  | Claude |  |
| 15 | 2026-12-04 18:04 | holdout | lgbm {"bagging_fraction": 0.8, "bagging_freq": 1, "early_stopping_rounds": 50, "feature_f… | Ablation: how much does 'current' contribute? | lgbm all groups minus current | 1.4802 | -0.0006 |  | Claude | compare with the full-set reference row, not the previous row |
| 16 | 2026-12-04 18:09 | holdout | lgbm {"bagging_fraction": 0.8, "bagging_freq": 1, "early_stopping_rounds": 50, "feature_f… | Ablation: how much does 'lags' contribute? | lgbm all groups minus lags | 1.4837 | +0.0035 |  | Claude | compare with the full-set reference row, not the previous row |
| 17 | 2026-12-04 18:13 | test | uniform {}; features=current | Pipeline sanity vs brief (~2.64) | uniform, test | 2.6391 | +0.8862 |  | Claude | results/base_uniform_test.json; 0 min |
| 18 | 2026-12-04 18:13 | test | markov {"alpha": 1.0, "order": 1}; features=current | Pipeline sanity vs brief (~1.81) | markov order 1, test | 1.8071 | -0.8320 |  | Claude | results/base_markov_test.json; 0 min |
| 19 | 2026-12-04 18:14 | test | logreg {"C": 1.0, "max_iter": 400}; features=current | Pipeline sanity vs brief (~1.75) | logreg current row, test | 1.7526 | -0.0545 |  | Claude | results/base_logreg_test.json; 0 min |
| 20 | 2026-12-04 18:17 | cv | logreg {"C": 1.0, "max_iter": 400}; features=current | CV noise level for the template baseline | logreg 5-fold | 1.7283 ± 0.0036 | -0.0000 |  | Claude | results/base_logreg_cv.json; 3 min |
| 21 | 2026-12-04 18:23 | holdout | lgbm {"bagging_fraction": 0.8, "bagging_freq": 1, "early_stopping_rounds": 50, "feature_f… | Ablation reference: all 6 causal feature groups | lgbm full feature set | 1.4808 | -0.0029 |  | Claude | results/lgbm_full_holdout.json; 6 min |
| 22 | 2026-12-04 18:30 | holdout | lgbm {"bagging_fraction": 0.8, "bagging_freq": 1, "early_stopping_rounds": 50, "feature_f… | Ablation: how much does 'current' contribute? | lgbm all groups minus current | 1.4802 | -0.0006 |  | Claude | results/lgbm_minus_current.json; 6 min |
| 23 | 2026-12-04 18:36 | holdout | lgbm {"bagging_fraction": 0.8, "bagging_freq": 1, "early_stopping_rounds": 50, "feature_f… | Ablation: how much does 'lags' contribute? | lgbm all groups minus lags | 1.4837 | +0.0035 |  | Claude | results/lgbm_minus_lags.json; 6 min |
| 24 | 2026-12-04 18:42 | holdout | lgbm {"bagging_fraction": 0.8, "bagging_freq": 1, "early_stopping_rounds": 50, "feature_f… | Ablation: how much does 'time_gaps' contribute? | lgbm all groups minus time_gaps | 1.4867 | +0.0030 |  | Claude | results/lgbm_minus_time_gaps.json; 6 min |
| 25 | 2026-12-04 18:47 | holdout | lgbm {"bagging_fraction": 0.8, "bagging_freq": 1, "early_stopping_rounds": 50, "feature_f… | Ablation: how much does 'window_counts' contribute? | lgbm all groups minus window_counts | 1.5111 | +0.0244 |  | Claude | results/lgbm_minus_window_counts.json; 5 min |
| 26 | 2026-12-04 18:52 | holdout | lgbm {"bagging_fraction": 0.8, "bagging_freq": 1, "early_stopping_rounds": 50, "feature_f… | Ablation: how much does 'time_since' contribute? | lgbm all groups minus time_since | 1.5055 | -0.0056 |  | Claude | results/lgbm_minus_time_since.json; 4 min |
| 27 | 2026-12-04 18:56 | holdout | lgbm {"bagging_fraction": 0.8, "bagging_freq": 1, "early_stopping_rounds": 50, "feature_f… | Ablation: how much does 'sensor_rolling' contribute? | lgbm all groups minus sensor_rolling | 1.4824 | -0.0231 |  | Claude | results/lgbm_minus_sensor_rolling.json; 4 min |
| 28 | 2026-12-04 22:39 | cv | lgbm {"bagging_fraction": 0.8, "bagging_freq": 1, "early_stopping_rounds": 50, "feature_f… | Variance of the final LightGBM across folds | lgbm all groups, tuned=15 trials | 1.4808 ± 0.0021 | -0.2475 |  | Claude | results/lgbm_cv.json; 76 min |
| 29 | 2026-12-04 23:03 | test | lgbm {"bagging_fraction": 0.8, "bagging_freq": 1, "early_stopping_rounds": 50, "feature_f… | Final LightGBM test score (refit on all train) | lgbm all groups, tuned | 1.4809 | -0.2717 |  | Claude | results/lgbm_test.json; 24 min |
