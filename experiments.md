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
| 17 | 2026-12-04 22:32 | holdout | gru {"cat_dim": 8, "d_model": 128, "dropout": 0.1, "event_dim": 32, "event_only": false, … | GRU over the last 64 raw rows | gru defaults | 1.4451 | -0.0386 |  | Claude | results/gru_holdout.json; 17 min |
| 18 | 2026-12-05 04:12 | holdout | transformer {"cat_dim": 8, "d_model": 128, "dropout": 0.1, "event_dim": 32, "event_only":… | Causal RoPE Transformer over the last 64 raw rows | transformer | 1.4244 | -0.0207 |  | Claude | results/tf_holdout.json; 62 min |
| 19 | 2026-12-05 05:12 | holdout | transformer {"cat_dim": 8, "d_model": 128, "dropout": 0.1, "event_dim": 32, "event_only":… | Ablation: sensor readings + missing flags | transformer use_sensors=false | 1.4395 | +0.0151 |  | Claude | results/tf_minus_sensors.json; 60 min |
| 20 | 2026-12-05 06:05 | holdout | transformer {"cat_dim": 8, "d_model": 128, "dropout": 0.1, "event_dim": 32, "event_only":… | Ablation: log time-gap input | transformer use_time_gap=false | 1.4385 | -0.0010 |  | Claude | results/tf_minus_time_gap.json; 52 min |
| 21 | 2026-12-05 07:08 | holdout | transformer {"cat_dim": 8, "d_model": 128, "dropout": 0.1, "event_dim": 32, "event_only":… | Ablation: categorical context columns | transformer use_categoricals=false | 1.4247 | -0.0138 |  | Claude | results/tf_minus_cats.json; 62 min |
| 22 | 2026-12-05 07:18 | holdout | transformer {"cat_dim": 8, "d_model": 128, "dropout": 0.1, "event_dim": 32, "event_only":… | Ablation: shorter temporal context | transformer window -> 16 | 1.4900 | +0.0653 |  | Claude | results/tf_window16.json; 10 min |
| 23 | 2026-12-05 08:06 | holdout | transformer {"cat_dim": 8, "d_model": 128, "dropout": 0.1, "event_dim": 32, "event_only":… | Ablation: RoPE positional information | transformer rope=false | 1.4903 | +0.0003 |  | Claude | results/tf_no_rope.json; 48 min |
| 24 | 2026-12-05 08:53 | holdout | transformer {"cat_dim": 8, "d_model": 128, "dropout": 0.1, "event_dim": 32, "event_only":… | Events only (no side columns): what do measurements add? | transformer event_only | 1.4566 | -0.0337 |  | Claude | results/tf_event_only.json; 46 min |
| 25 | 2026-12-05 09:16 | test | gru {"cat_dim": 8, "d_model": 128, "dropout": 0.1, "event_dim": 32, "event_only": false, … | Final GRU test score (refit on all train) | gru, test | 1.4644 | -0.2885 |  | Claude | results/gru_test.json; 22 min |
| 26 | 2026-12-05 10:35 | test | transformer {"cat_dim": 8, "d_model": 128, "dropout": 0.1, "event_dim": 32, "event_only":… | Final Transformer test score (refit on all train) | transformer, test | 1.4358 | -0.0286 |  | Claude | results/tf_test.json; 79 min |
| 27 | 2026-12-05 10:35 | generate | markov {"alpha": 1.0, "order": 1}; features=current | Order-1 Markov generator (reference) | markov rollouts {"temperature": 1.0} | 3gram_jsd=0.1256 | +0.0000 |  | Claude | results/gen_markov.json; 0 min |
| 28 | 2026-12-05 11:24 | generate | transformer {"cat_dim": 8, "d_model": 128, "dropout": 0.1, "event_dim": 32, "event_only":… | Event-only Transformer, ancestral sampling | transformer rollouts {"temperature": 1.0} | 3gram_jsd=0.0934 | -0.0322 |  | Claude | results/gen_tf_t10.json; 48 min |
| 29 | 2026-12-05 12:13 | generate | transformer {"cat_dim": 8, "d_model": 128, "dropout": 0.1, "event_dim": 32, "event_only":… | Lower temperature: realism vs diversity | transformer rollouts {"temperature": 0.8} | 3gram_jsd=0.1061 | +0.0127 |  | Claude | results/gen_tf_t08.json; 49 min |
| 30 | 2026-12-05 13:05 | generate | transformer {"cat_dim": 8, "d_model": 128, "dropout": 0.1, "event_dim": 32, "event_only":… | Top-k=5 sampling: does truncation hurt diversity? | transformer rollouts {"top_k": 5} | 3gram_jsd=0.1176 | +0.0115 |  | Claude | results/gen_tf_topk5.json; 51 min |
| 31 | 2026-12-05 13:22 | generate | gru {"cat_dim": 8, "d_model": 128, "dropout": 0.1, "event_dim": 32, "event_only": true, "… | Event-only GRU generator vs Transformer | gru rollouts {"temperature": 1.0} | 3gram_jsd=0.0914 | -0.0262 |  | Claude | results/gen_gru_t10.json; 17 min |
