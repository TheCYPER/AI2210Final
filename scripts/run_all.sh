#!/usr/bin/env bash
# Reproduce every experiment reported in the write-up.
#
#   scripts/run_all.sh [stage ...]     stages: baselines lgbm deep deep_cv generate blend summary
#                                      (default: all except deep_cv and blend)
#
# Every main.py run is appended to experiments.md (scripts/log_experiment.py)
# and its metrics JSON is copied to results/<tag>.json, so runs of the same
# model/mode do not overwrite each other. Error analyses and rollouts are copied
# to results/analysis/ and results/generation/. Finish with the "summary" stage
# to rebuild results/summary.md.
#
# Holdout and test runs also save their predictions (outputs/predictions/) under
# the model name; ablation runs pass --tag so they do not overwrite the
# reference runs' files, which the opt-in "blend" stage reads.
#
# Rough wall-clock (Apple M-series with MPS / one CUDA GPU; LightGBM on 8 CPU cores):
#   baselines ~5 min | lgbm ~3 h | deep ~6 h (+~4 h with DEEP_CV=1) | generate ~1.5 h | blend ~30 min
#
# Environment knobs:
#   LGBM_TRIALS=15        Optuna trials for LightGBM (0 = skip tuning, use defaults)
#   DEEP_CV=0             1 = also run grouped 5-fold CV for the three deep models
#   DEEP_TUNE_TRIALS=0    >0 = Optuna-tune the Transformer before the test run
#   AUTHOR=""             name written to the experiment log
set -euo pipefail  # written for bash 3.2+ (macOS default)
cd "$(dirname "$0")/.."

LGBM_TRIALS="${LGBM_TRIALS:-15}"
DEEP_CV="${DEEP_CV:-0}"
DEEP_TUNE_TRIALS="${DEEP_TUNE_TRIALS:-0}"
AUTHOR="${AUTHOR:-}"
ALL_GROUPS=(current lags time_gaps window_counts time_since sensor_rolling)
join() { local IFS=,; echo "$*"; }
FEATURES="$(join "${ALL_GROUPS[@]}")"
mkdir -p results/analysis results/generation

# run <tag> "<hypothesis>" "<change>" -- <main.py args...>
run() {
  local tag="$1" hyp="$2" change="$3"; shift 4
  echo "=== [$tag] python main.py $*"
  local start=$SECONDS
  python main.py "$@"
  python scripts/log_experiment.py --author "$AUTHOR" --hypothesis "$hyp" --change "$change" \
    --notes "results/$tag.json; $(( (SECONDS - start) / 60 )) min"
  cp outputs/metrics/latest.json "results/$tag.json"
}

copy_analysis() {  # copy_analysis <outputs/analysis subdir> <tag>
  if [[ -d "outputs/analysis/$1" ]]; then rm -rf "results/analysis/$2"; cp -R "outputs/analysis/$1" "results/analysis/$2"; fi
}

stage_baselines() {
  run base_uniform_test  "Pipeline sanity vs brief (~2.64)" "uniform, test" -- --mode evaluate --model uniform
  run base_markov_test   "Pipeline sanity vs brief (~1.81)" "markov order 1, test" -- --mode evaluate --model markov
  run base_logreg_test   "Pipeline sanity vs brief (~1.75)" "logreg current row, test" -- --mode evaluate --model logreg
  run base_logreg_cv     "CV noise level for the template baseline" "logreg 5-fold" -- --mode cv --model logreg
}

stage_lgbm() {
  # 1. Feature ablation: leave one causal feature group out at a time (holdout).
  run lgbm_full_holdout "Ablation reference: all 6 causal feature groups" "lgbm full feature set" \
    -- --mode train --model lgbm --features "$FEATURES"
  copy_analysis holdout_lgbm lgbm_full_holdout
  for drop in "${ALL_GROUPS[@]}"; do
    local keep=()
    for g in "${ALL_GROUPS[@]}"; do [[ "$g" != "$drop" ]] && keep+=("$g"); done
    run "lgbm_minus_${drop}" "Ablation: how much does '$drop' contribute?" "lgbm all groups minus $drop" \
      -- --mode train --model lgbm --features "$(join "${keep[@]}")" --tag "lgbm_minus_${drop}"
  done
  # 2. Tuning on the grouped holdout (never on the test set).
  local tuned=()
  if (( LGBM_TRIALS > 0 )); then
    python main.py --mode tune --model lgbm --features "$FEATURES" --trials "$LGBM_TRIALS"
    cp outputs/metrics/tune_lgbm.json results/tune_lgbm.json
    tuned=(--apply_tune_results results/tune_lgbm.json)
  fi
  # 3. Grouped 5-fold CV (+ OOF error analysis) and the final test score.
  run lgbm_cv "Variance of the final LightGBM across folds" "lgbm all groups, tuned=$LGBM_TRIALS trials" \
    -- --mode cv --model lgbm --features "$FEATURES" ${tuned[@]+"${tuned[@]}"}
  copy_analysis lgbm lgbm_cv_oof
  run lgbm_test "Final LightGBM test score (refit on all train)" "lgbm all groups, tuned" \
    -- --mode evaluate --model lgbm --features "$FEATURES" ${tuned[@]+"${tuned[@]}"}
  copy_analysis test_lgbm lgbm_test
}

stage_deep() {
  local tuned=()
  if (( DEEP_TUNE_TRIALS > 0 )); then
    python main.py --mode tune --model transformer --trials "$DEEP_TUNE_TRIALS"
    cp outputs/metrics/tune_transformer.json results/tune_transformer.json
    tuned=(--apply_tune_results results/tune_transformer.json)
  fi
  # 1. Holdout references (same split as every ablation row below).
  run gru_holdout "GRU over the last 64 raw rows" "gru defaults" -- --mode train --model gru
  copy_analysis holdout_gru gru_holdout
  run lstm_holdout "LSTM's separate cell state keeps long history better than the GRU" \
    "lstm, same sizes as gru (W=64, 2x128); only the recurrent cell differs" -- --mode train --model lstm
  copy_analysis holdout_lstm lstm_holdout
  run tf_holdout "Causal RoPE Transformer over the last 64 raw rows" "transformer" \
    -- --mode train --model transformer ${tuned[@]+"${tuned[@]}"}
  copy_analysis holdout_transformer tf_holdout
  # 2. Ablations: switch off one input group / component at a time (compare with tf_holdout).
  run tf_minus_sensors   "Ablation: sensor readings + missing flags" "transformer use_sensors=false" \
    -- --mode train --model transformer ${tuned[@]+"${tuned[@]}"} --params '{"use_sensors": false}' --tag tf_minus_sensors
  run tf_minus_time_gap  "Ablation: log time-gap input" "transformer use_time_gap=false" \
    -- --mode train --model transformer ${tuned[@]+"${tuned[@]}"} --params '{"use_time_gap": false}' --tag tf_minus_time_gap
  run tf_minus_cats      "Ablation: categorical context columns" "transformer use_categoricals=false" \
    -- --mode train --model transformer ${tuned[@]+"${tuned[@]}"} --params '{"use_categoricals": false}' --tag tf_minus_cats
  run tf_window16        "Ablation: shorter temporal context" "transformer window -> 16" \
    -- --mode train --model transformer ${tuned[@]+"${tuned[@]}"} --params '{"window": 16}' --tag tf_window16
  # Longer context than the default 64 rows (compare with the *_holdout references).
  run tf_window128       "Longer context: does a 128-row window beat 64?" "transformer window -> 128" \
    -- --mode train --model transformer ${tuned[@]+"${tuned[@]}"} --params '{"window": 128}' --tag tf_window128
  run gru_window128      "Longer context: does a 128-row window beat 64?" "gru window -> 128" \
    -- --mode train --model gru --params '{"window": 128}' --tag gru_window128
  run lstm_window128     "Longer context: does a 128-row window beat 64?" "lstm window -> 128" \
    -- --mode train --model lstm --params '{"window": 128}' --tag lstm_window128
  # Shorter context between the two measured points (16 hurts, 64 is the default).
  run tf_window32        "How short can the window be before it hurts?" "transformer window -> 32" \
    -- --mode train --model transformer ${tuned[@]+"${tuned[@]}"} --params '{"window": 32}' --tag tf_window32
  run gru_window32       "How short can the window be before it hurts?" "gru window -> 32" \
    -- --mode train --model gru --params '{"window": 32}' --tag gru_window32
  run lstm_window32      "How short can the window be before it hurts?" "lstm window -> 32" \
    -- --mode train --model lstm --params '{"window": 32}' --tag lstm_window32
  # Recurrent readout: let the head read every position, not only the last state.
  run gru_attn_readout   "A recurrent model squeezes the window through its last state; an attention readout over all positions removes that bottleneck" \
    "gru readout last -> attn" -- --mode train --model gru --params '{"readout": "attn"}' --tag gru_attn_readout
  run lstm_attn_readout  "A recurrent model squeezes the window through its last state; an attention readout over all positions removes that bottleneck" \
    "lstm readout last -> attn" -- --mode train --model lstm --params '{"readout": "attn"}' --tag lstm_attn_readout
  run tf_no_rope         "Ablation: RoPE positional information" "transformer rope=false" \
    -- --mode train --model transformer ${tuned[@]+"${tuned[@]}"} --params '{"rope": false}' --tag tf_no_rope
  run tf_event_only      "Events only (no side columns): what do measurements add?" "transformer event_only" \
    -- --mode train --model transformer ${tuned[@]+"${tuned[@]}"} --params '{"event_only": true}' --tag tf_event_only
  # 3. Optional CV (or run the deep_cv stage on its own later), then final test scores.
  if [[ "$DEEP_CV" == "1" ]]; then stage_deep_cv; fi
  run gru_test "Final GRU test score (refit on all train)" "gru, test" -- --mode evaluate --model gru
  copy_analysis test_gru gru_test
  run tf_test "Final Transformer test score (refit on all train)" "transformer, test" \
    -- --mode evaluate --model transformer ${tuned[@]+"${tuned[@]}"}
  copy_analysis test_transformer tf_test
}

stage_deep_cv() {  # grouped 5-fold CV of the three deep models (~4 h for the Transformer on MPS, ~1.5 h each for GRU/LSTM)
  local tuned=()
  [[ -f results/tune_transformer.json ]] && tuned=(--apply_tune_results results/tune_transformer.json)
  run tf_cv "Variance of the final Transformer across folds" "transformer 5-fold" \
    -- --mode cv --model transformer ${tuned[@]+"${tuned[@]}"}
  copy_analysis transformer tf_cv_oof
  run gru_cv "Variance of the GRU across folds" "gru 5-fold" -- --mode cv --model gru
  copy_analysis gru gru_cv_oof
  run lstm_cv "Variance of the LSTM across folds" "lstm 5-fold" -- --mode cv --model lstm
  copy_analysis lstm lstm_cv_oof
}

stage_blend() {  # opt-in: weighted blend of the three final models (needs the lgbm and deep stages)
  # Run it with the same LGBM_TRIALS as the lgbm stage. The LightGBM member must be the
  # configuration that is scored on the test set, so when that one is tuned, refit the tuned
  # model on the holdout split first (the lgbm stage's holdout reference uses default params).
  # blend_test refuses to score if a member's holdout and test configurations differ.
  if (( LGBM_TRIALS > 0 )); then
    run lgbm_tuned_holdout "Tuned LightGBM on the holdout split (blend member)" "lgbm all groups, tuned" \
      -- --mode train --model lgbm --features "$FEATURES" --apply_tune_results results/tune_lgbm.json
  fi
  run blend_holdout "The three models err differently, so a weighted average beats the best one" \
    "blend transformer+gru+lgbm, weights fitted on holdout predictions (cross-fitted score)" \
    -- --mode blend --models transformer,gru,lgbm
  copy_analysis holdout_blend blend_holdout
  run blend_test "Final blend test score (weights fixed on holdout)" "blend, test" -- --mode blend_test
  copy_analysis test_blend blend_test
}

gen_run() {  # gen_run <tag> <model> <params-json> <generation-json> <hypothesis>
  run "$1" "$5" "$2 rollouts $4" -- --mode generate --model "$2" --params "$3" --generation "$4"
  rm -rf "results/generation/$1" && cp -R "outputs/generation/$2" "results/generation/$1"
}

stage_generate() {
  gen_run gen_markov      markov      '{}'                    '{"temperature": 1.0}' "Order-1 Markov generator (reference)"
  gen_run gen_tf_t10      transformer '{"event_only": true}'  '{"temperature": 1.0}' "Event-only Transformer, ancestral sampling"
  gen_run gen_tf_t08      transformer '{"event_only": true}'  '{"temperature": 0.8}' "Lower temperature: realism vs diversity"
  gen_run gen_tf_topk5    transformer '{"event_only": true}'  '{"top_k": 5}'         "Top-k=5 sampling: does truncation hurt diversity?"
  gen_run gen_gru_t10     gru         '{"event_only": true}'  '{"temperature": 1.0}' "Event-only GRU generator vs Transformer"
}

stage_summary() { python scripts/summarize_results.py; }

if [[ $# -eq 0 ]]; then set -- baselines lgbm deep generate summary; fi
for stage in "$@"; do
  case "$stage" in
    baselines|lgbm|deep|deep_cv|generate|blend|summary) "stage_$stage" ;;
    *) echo "unknown stage '$stage' (baselines lgbm deep deep_cv generate blend summary)" >&2; exit 2 ;;
  esac
done
