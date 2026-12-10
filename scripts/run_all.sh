#!/usr/bin/env bash
# Reproduce every experiment reported in the write-up.
#
#   scripts/run_all.sh [stage ...]     stages: eda baselines lgbm deep deep_cv generate blend final final12
#                                      why_models why summary
#                                      (default: eda baselines lgbm deep generate summary)
#   final12 rebuilds the final model of the report (12-member blend, GPU, ~10 h on one A100).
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

stage_eda() {  # ~1 min; training rows and test prefixes only, never the test labels
  python main.py --mode eda
  mkdir -p results/eda
  cp outputs/eda/eda_summary.json outputs/eda/eda_detail.json results/eda/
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

# ---------------------------------------------------------------------------
# Final models: the best configuration of each family (picked on the holdout
# split / 5-fold CV, see the README), each run once on the holdout split (its
# predictions fit the blend weights) and once refitted on all training
# sequences (its test predictions). The test set is scored once per member and
# once for the blend; nothing is chosen on it.
FINAL_TF='{"window": 64, "d_model": 96, "n_heads": 8, "n_layers": 4, "ff_mult": 2, "dropout": 0.1633396927448641, "lr": 0.0016145690053854375, "weight_decay": 0.0017495608522712022, "position": "learned"}'
FINAL_GRU='{"window": 64, "hidden": 96, "num_layers": 3, "dropout": 0.16536130326296872, "lr": 0.0003, "weight_decay": 0.01, "readout": "attn", "position": "learned"}'
FINAL_LSTM='{"window": 64, "hidden": 128, "num_layers": 2, "dropout": 0.29939663131776534, "lr": 0.00030575550355233986, "weight_decay": 0.0005572576942326736, "readout": "attn", "position": "learned"}'
FINAL_LGBM_FEATURES="$FEATURES,multi_window_counts"
FINAL_MEMBERS="tf_final,gru_final,lstm_final,lgbm_final"

final_member() {  # final_member <tag> <model> <description> <main.py args...>
  local tag="$1" model="$2" desc="$3"; shift 3
  run "${tag}_holdout" "Final member $tag on the holdout split (blend weights are fitted on these predictions)" \
    "$desc" -- --mode train --model "$model" --tag "$tag" "$@"
  copy_analysis "holdout_$tag" "${tag}_holdout"
  run "${tag}_test" "Final member $tag refitted on all training sequences, scored once on the test set" \
    "$desc, test" -- --mode evaluate --model "$model" --tag "$tag" "$@"
  copy_analysis "test_$tag" "${tag}_test"
}

stage_final_lgbm() {  # CPU only (~30 min)
  final_member lgbm_final lgbm "lgbm tuned (results/tune_lgbm.json), 6 groups + multi_window_counts" \
    --features "$FINAL_LGBM_FEATURES" --apply_tune_results results/tune_lgbm.json
}

stage_final_deep() {  # one GPU, run one after the other (~5 h on an M4 Max with MPS)
  final_member tf_final transformer "transformer learned positions + tf_tpe_med settings" --params "$FINAL_TF"
  final_member gru_final gru "gru learned positions + gru_gp settings" --params "$FINAL_GRU"
  final_member lstm_final lstm "lstm learned positions + lstm_tpe settings" --params "$FINAL_LSTM"
}

stage_final_blend() {  # needs stage_final_lgbm and stage_final_deep
  run final_blend_holdout "The four final members err differently, so a weighted average beats the best one" \
    "blend $FINAL_MEMBERS, weights fitted on holdout predictions (cross-fitted score)" \
    -- --mode blend --models "$FINAL_MEMBERS"
  copy_analysis holdout_blend final_blend_holdout
  run final_blend_test "Final blend test score (weights fixed on holdout)" "blend $FINAL_MEMBERS, test" -- --mode blend_test
  copy_analysis test_blend final_blend_test
}

stage_final() { stage_final_lgbm; stage_final_deep; stage_final_blend; }

# ---------------------------------------------------------------------------
# The final model of the report: a 12-member blend of the tuned Transformer,
# GRU and LSTM with learned position vectors, four seeds each (2210, 1, 2, 3).
# Members and their exact settings come from results/blend_final_weights.json
# (scripts/final12_members.py; tests/test_final12_members.py checks that they
# rebuild the saved configurations). Each member is trained on the holdout
# split, then refitted on all training sequences for its test predictions; the
# blend weights are fitted on holdout predictions only and applied once to the
# test predictions. About 10 h on one A100 (24 runs), longer on MPS; CUDA and
# MPS runs are not bit-identical, so expect small differences in the scores.
stage_final12() {
  local lines tags=() tag model features params members
  lines="$(python scripts/final12_members.py)"
  while IFS=$'\t' read -r tag model features params <&3; do
    final_member "$tag" "$model" "final 12-member blend member $tag" --features "$features" --params "$params"
    tags+=("$tag")
  done 3<<< "$lines"
  members="$(join "${tags[@]}")"
  run blend_final_holdout "Final blend: 4 seeds of each tuned kind average out the seed noise" \
    "blend of 12 members, weights fitted on holdout predictions (cross-fitted score)" \
    -- --mode blend --models "$members"
  copy_analysis holdout_blend blend_final_holdout
  run blend_final_test "Final blend scored once on test with the weights fixed on the holdout" \
    "blend of 12 members, test" -- --mode blend_test
  copy_analysis test_blend blend_final_test
  python scripts/final_analysis.py --members "$members" --out results/final12 --figures results/final12/figures
  python scripts/seed_mean_compare.py
}

# ---------------------------------------------------------------------------
# Why the models behave as they do (scripts/why_analysis.py, analysis/why.py).
# Three reference models are refitted on the holdout split so their weights are
# kept (outputs/models/holdout_<tag>.joblib); the probes then read the saved
# models of these and of the final members. Nothing here reads the test set.
stage_why_models() {  # ~1.5 h on MPS
  run gru_plain_holdout "Reference for the probes: GRU without position vectors" "gru defaults (W=64)" \
    -- --mode train --model gru --tag gru_plain
  run gru_learned_holdout "Reference for the probes: the same GRU plus rows-back position vectors" \
    "gru defaults + position learned" -- --mode train --model gru --params '{"position": "learned"}' --tag gru_learned
  run tf_rope_holdout "Reference for the probes: default Transformer with RoPE" "transformer defaults (RoPE)" \
    -- --mode train --model transformer --tag tf_rope
}

stage_why() {  # needs stage_why_models and the holdout runs of stage_final (~40 min, CPU)
  python scripts/why_analysis.py --deep gru_plain,gru_learned,tf_rope,tf_final,gru_final,lstm_final
  python scripts/why_analysis.py --lgbm lgbm_final
  python scripts/why_analysis.py --markov --recency --plot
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

if [[ $# -eq 0 ]]; then set -- eda baselines lgbm deep generate summary; fi
for stage in "$@"; do
  case "$stage" in
    eda|baselines|lgbm|deep|deep_cv|generate|blend|final|final_lgbm|final_deep|final_blend|final12|why_models|why|summary) "stage_$stage" ;;
    *) echo "unknown stage '$stage' (eda baselines lgbm deep deep_cv generate blend final final_lgbm final_deep final_blend final12 why_models why summary)" >&2; exit 2 ;;
  esac
done
