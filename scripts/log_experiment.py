#!/usr/bin/env python3
"""Append one row to experiments.md from outputs/metrics/latest.json.

Run right after `python main.py --mode {train,cv,evaluate,generate}`:

    python scripts/log_experiment.py \
        --hypothesis "lag features capture short-range order" \
        --change "features: current -> current,lags"

The delta is computed against the previous row with the same mode (log loss:
negative delta = improvement). Fill the Verdict column by hand, judging the
delta against the CV std (see the table header).
"""

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "experiments.md"
LATEST = ROOT / "outputs" / "metrics" / "latest.json"
N_CELLS = 11


def read_score(result: dict) -> Tuple[str, Optional[float]]:
    mode = result["mode"]
    if mode == "cv":
        return f"{result['log_loss_mean']:.4f} ± {result['log_loss_std']:.4f}", result["log_loss_mean"]
    if mode == "holdout":
        return f"{result['val']['log_loss']:.4f}", result["val"]["log_loss"]
    if mode == "test":
        return f"{result['test']['log_loss']:.4f}", result["test"]["log_loss"]
    if mode == "generate":
        g = result["generated_vs_real"]
        return f"3gram_jsd={g.get('3gram_jsd', float('nan')):.4f}", g.get("3gram_jsd")
    sys.exit(f"Mode '{mode}' is not logged (tune results live in outputs/metrics/tune_*.json)")


def previous(mode: str) -> Tuple[Optional[float], int]:
    """Latest numeric score for this mode and the next row id."""
    if not LOG.exists():
        sys.exit(f"{LOG} not found")
    last, max_id = None, -1
    for line in LOG.read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != N_CELLS or not cells[0].isdigit():
            continue
        max_id = max(max_id, int(cells[0]))
        match = re.search(r"[-+]?\d*\.\d+", cells[6])
        if cells[2] == mode and match:
            last = float(match.group(0))
    return last, max_id + 1


def clean(text: str, limit: int = 90) -> str:
    text = text.replace("|", "\\|").replace("\n", " ").strip()
    return text if len(text) <= limit else text[: limit - 1] + "…"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hypothesis", required=True)
    parser.add_argument("--change", required=True)
    parser.add_argument("--notes", default="")
    parser.add_argument("--author", default="")
    args = parser.parse_args()

    if not LATEST.exists():
        sys.exit("No outputs/metrics/latest.json — run main.py first.")
    result = json.loads(LATEST.read_text())
    score_str, score = read_score(result)
    base, next_id = previous(result["mode"])
    delta = f"{score - base:+.4f}" if (base is not None and score is not None) else "—"
    setting = f"{result['model']} {json.dumps(result.get('params', {}), sort_keys=True)}; features={','.join(result.get('feature_groups', []))}"
    if result.get("feature_params"):
        setting += f"; feature_params={json.dumps(result['feature_params'], sort_keys=True)}"
    if result.get("dropped_columns"):
        setting += f"; drop={','.join(result['dropped_columns'])}"
    row = (
        f"| {next_id} | {datetime.now():%Y-%m-%d %H:%M} | {result['mode']} | {clean(setting)} "
        f"| {clean(args.hypothesis)} | {clean(args.change)} | {score_str} | {delta} |  "
        f"| {clean(args.author, 20)} | {clean(args.notes)} |"
    )
    with LOG.open("a") as handle:
        handle.write(row + "\n")
    print(f"logged row #{next_id}: {result['mode']} {result['model']} {score_str} (delta {delta})")


if __name__ == "__main__":
    main()
