#!/usr/bin/env bash
# Leave-one-feature-group-out ablation for LightGBM on the grouped holdout.
# Each run drops exactly one causal feature group from the full set and logs
# the result to experiments.md (compare against the full-set holdout row).
set -euo pipefail
cd "$(dirname "$0")/.."
ALL=(current lags time_gaps window_counts time_since sensor_rolling)
join() { local IFS=,; echo "$*"; }

python main.py --mode train --model lgbm --features "$(join "${ALL[@]}")"
python scripts/log_experiment.py --author Claude \
  --hypothesis "Ablation reference: all 6 causal feature groups" \
  --change "lgbm full feature set (reference for leave-one-out rows)"

for drop in "${ALL[@]}"; do
  keep=()
  for g in "${ALL[@]}"; do [[ "$g" != "$drop" ]] && keep+=("$g"); done
  python main.py --mode train --model lgbm --features "$(join "${keep[@]}")"
  python scripts/log_experiment.py --author Claude \
    --hypothesis "Ablation: how much does '$drop' contribute?" \
    --change "lgbm all groups minus $drop" \
    --notes "compare with the full-set reference row, not the previous row"
done
