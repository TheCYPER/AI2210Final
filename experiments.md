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
