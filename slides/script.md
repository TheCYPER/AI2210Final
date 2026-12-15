# Speaker script

A few sentences per slide of [`index.html`](index.html) (also in
[`slides.pdf`](slides.pdf)). The same text appears under each slide when you
press N in the browser. Say it in your own words rather than reading it out.
The slides show the chart and its one key number; definitions, caveats and
second findings are only in what you say. About 850 words, so about 6 minutes
at a normal pace; slow down on the charts.

| Slides | Presenter |
|---|---|
| 1–4, 7, 14 | Percy |
| 5–6, 11–12 | Yintong |
| 8–10, 13 | Yonghan |

## 1. Predicting the next event in a machine’s event log (Percy)

We are Team Laoganma. Our project predicts which event a machine logs next,
given its history of events.

## 2. The task (Percy)

Each row in a history is one event: its type, a timestamp, five categorical
columns, a severity level and 16 sensor readings. We cut a history at some row
and predict the type of the next event as 14 probabilities. The score is log
loss, so the probabilities need to be calibrated, not just the top guess
right. A uniform guess scores 2.64. Training histories are 120 to 250 events
long; test prefixes 90 to 220.

## 3. Every choice was made without the test labels (Percy)

We split by whole histories, so no machine is in both training and holdout.
The holdout gives 118,157 test-like cutoffs. Every choice was made on that
holdout, or on grouped cross-validation when two options were close. Test was
scored once per model, after its settings were fixed. Seeds alone move a score
by up to 0.006, so we treat smaller gaps as ties.

## 4. History beyond about 32 rows adds almost nothing (Percy)

This curve shows how much the event k rows back tells us about the next one,
beyond what the current event already says, with a shuffled baseline
subtracted. It drops quickly and is near zero by 32 rows. That shaped the
features, the window length and the position encoding that follow.

## 5. LightGBM relies on recent history (Yintong)

For LightGBM we built six groups of features from each prefix, using only past
rows; with all six it scores 1.4808 on holdout. Taking out one group at a
time, the two that matter most are the mix of event types in the last 20 rows
and the time since each type last happened. Both describe recent history. The
current row adds nothing the other groups don't already have.

## 6. Networks reading raw rows beat hand-made features (Yintong)

All six models see the same samples; the Markov chain and logistic regression
are the brief's reference baselines. Moving from the current row to features
of the history is the biggest step, from about 1.72 to 1.48. Networks reading
the last 64 raw rows do better than tuned LightGBM even with default settings,
and the Transformer is the best of them.

## 7. The largest gain: tell each row how far back it is (Percy)

The largest improvement came from a small change: a trained vector for how
many rows back each event is, added to its input. It cut the GRU and LSTM loss
by about 0.03, from 1.444 to about 1.41. Hyperparameter tuning, checked by
5-fold cross-validation, gave about 0.010 per network, a third of that. After
both changes, the three networks are within seed noise of each other.

## 8. Final model: 12 networks blended (Yonghan)

The final model averages 12 networks: the three architectures, four seeds
each, with weights fitted on holdout predictions only. The blend beats every
single network on holdout and scores 1.4196 on test. The smaller blend with
LightGBM is slightly better on test, but we chose on holdout; on test the two
differ by 0.004, a tenth of the test set's standard error. In accuracy terms
the top guess is right 57% of the time, and the right event is in the top
three 80% of the time.

## 9. With position vectors, attention drops 20 rows back (Yonghan)

This shows what the position vectors change inside the Transformer. With them,
attention in the first layer drops by about four times at 20 rows back, the
same window as LightGBM's best feature; with RoPE it fades without a clear
edge. A second check agrees: when we replace rows older than 48 with rows from
another cutoff, the loss changes by at most 0.001.

## 10. Errors are highest just after the event changes (Yonghan)

Loss is highest right after the event type changes, and that is also the most
common case: 60% of cutoffs. Inside a run of the same event the model is much
more confident. The other weak point is rare events: the nine rarest are under
a quarter of the cases but 44% of the loss.

## 11. Generation: two sampled continuations (Yintong)

To generate, we sample the next event from an event-only Transformer at
temperature 1, feed it back in, and repeat for 30 steps. Here are the first
steps after one held-out prefix. The samples follow the real pattern, warnings
followed by cooling or maintenance, without copying the real continuation. So
we evaluate generation over many samples.

## 12. At temperature 1.0, samples match real data (Yintong)

Here we compare 2,000 generated continuations with real ones. The dashed line
is the best we can expect: two sets of real data compared with each other.
Sampling at temperature 1 matches it. A lower temperature or top-k makes the
output repetitive, and the Markov chain gets the event mix right but not the
order.

## 13. Beyond one step, the Markov chain loses the order (Yonghan)

Trigrams only cover three steps, so we also compared pairs of events k steps
apart, up to 16, with the same divergence. The Markov chain is fine for the
next step but about four times the floor by step four. The Transformer stays
near the real-data floor throughout.

## 14. Conclusions and limitations (Percy)

The next event depends mostly on the last 32 rows, and telling the networks
how far back each row is mattered more than which network we used. Our blend
scores 1.42 on test, against 1.75 to 1.81 for the reference baselines. The
test set is too small to rank close models, one holdout split was used for
both tuning and blending, and rare events after a change are still hard.
Questions are welcome; each of us will answer on our own part.
