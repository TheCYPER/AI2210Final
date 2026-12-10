#!/usr/bin/env python3
"""Seed-averaged comparison of the three tuned networks on the holdout split.

Each network kind (Transformer, GRU, LSTM with learned positions) was trained
with four seeds; these are the members of the final 12-member blend. For every
holdout cutoff the four seeds' losses are averaged, and kinds are compared on
these averages with a paired bootstrap that resamples whole sequences.

    python scripts/seed_mean_compare.py      # run where outputs/predictions holds the members' holdout files
    -> results/final12/seed_means.json

Members and their model kinds are read from results/blend_final_weights.json.
Reads holdout predictions only; fits nothing.
"""

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from configs import Config  # noqa: E402
from ensembling.runner import check_aligned  # noqa: E402
from training.predictions import load_holdout_predictions, predictions_path  # noqa: E402

WEIGHTS = ROOT / "results" / "blend_final_weights.json"
OUT = ROOT / "results" / "final12" / "seed_means.json"
N_BOOT = 2000
SEED = 2210


def nll(y: np.ndarray, proba: np.ndarray) -> np.ndarray:
    """Per-sample negative log-likelihood of the true class."""
    return -np.log(np.clip(proba[np.arange(len(y)), y], 1e-15, None))


def grouped_bootstrap_ci(diff: np.ndarray, groups: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED) -> Tuple[float, float]:
    """95% interval of the mean of `diff`, resampling whole groups (sequences) with replacement."""
    _, inverse = np.unique(groups, return_inverse=True)
    sums = np.bincount(inverse, weights=diff)
    counts = np.bincount(inverse)
    draws = np.random.default_rng(seed).integers(0, len(sums), size=(n_boot, len(sums)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def members_by_kind(weights_file: Path) -> Dict[str, List[str]]:
    saved = json.loads(weights_file.read_text())
    kinds: Dict[str, List[str]] = {}
    for name in saved["members"]:
        kinds.setdefault(saved["member_configs"][name]["model"], []).append(name)
    return kinds


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)

    cfg = Config()
    kinds = members_by_kind(args.weights)
    loaded = {name: load_holdout_predictions(predictions_path(cfg, "holdout", name), name)
              for names in kinds.values() for name in names}
    check_aligned(list(loaded.values()))
    first = next(iter(loaded.values()))
    y, groups = first.y_true, first.sequence_ids
    losses = {name: nll(y, p.y_proba) for name, p in loaded.items()}
    seed_mean = {kind: np.mean([losses[n] for n in names], axis=0) for kind, names in kinds.items()}

    result = {
        "note": "Holdout split, seed-averaged per-sample loss of each network kind; paired bootstrap over "
                f"sequences ({N_BOOT} draws, seed {SEED}). Reporting only: nothing is fitted or chosen here.",
        "n_samples": int(len(y)),
        "n_sequences": int(len(np.unique(groups))),
        "kinds": {kind: {"members": names,
                         "seed_scores": {n: float(losses[n].mean()) for n in names},
                         "mean_of_seed_scores": float(np.mean([losses[n].mean() for n in names])),
                         "std_of_seed_scores": float(np.std([losses[n].mean() for n in names], ddof=1))}
                  for kind, names in kinds.items()},
        "differences": {},
    }
    for a, b in itertools.combinations(kinds, 2):
        diff = seed_mean[a] - seed_mean[b]
        low, high = grouped_bootstrap_ci(diff, groups)
        result["differences"][f"{a}_minus_{b}"] = {"mean": float(diff.mean()), "ci95": [low, high]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps(result["differences"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
