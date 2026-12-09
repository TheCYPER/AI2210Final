"""Error analysis of the final models and their blend, from saved prediction files.

Reads only prediction files (training/predictions.py), so it runs in any
process and trains nothing but a one-parameter temperature:

  temperature        T in softmax(log p / T), fitted by grouped cross-fitting on the
                     holdout split. Adopted for the test set only if it lowers the
                     cross-fitted holdout loss by more than `ADOPT_GAIN`.
  slices             mean NLL of every member and the blend by true class, current
                     event, prefix length, run length of the current event and the
                     time gap to the previous row (holdout: 118k samples).
  test_scores        each model's test log loss with a bootstrap 95% interval, and the
                     blend's paired difference to every member (resampling prefixes).
  diversity          correlation of the members' per-sample NLL, and how often the
                     blend beats the best member.
  ensemble_size      holdout loss of equal-weight averages of every subset of k
                     members (best, mean and spread over subsets), and of
                     cross-fitted weighted blends of nested member lists.

The holdout numbers are the ones to read: 900 test prefixes give a standard
error of about 0.04 on one log loss.
"""

import logging
from itertools import combinations
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from data_loading import kfold_splits
from data_loading.samples import POS_COL
from ensembling.weights import blend, crossfit_blend
from utils.metrics import normalize_proba

logger = logging.getLogger("analysis.final_analysis")

ADOPT_GAIN = 0.002  # about the seed-to-seed spread of one deep run on the holdout split
N_BOOT = 2000


def nll(y: np.ndarray, proba: np.ndarray) -> np.ndarray:
    p = normalize_proba(proba)
    return -np.log(p[np.arange(len(y)), y])


# ----------------------------------------------------------------- temperature


def apply_temperature(proba: np.ndarray, t: float) -> np.ndarray:
    logp = np.log(normalize_proba(proba)) / t
    logp -= logp.max(axis=1, keepdims=True)
    p = np.exp(logp)
    return p / p.sum(axis=1, keepdims=True)


def fit_temperature(y: np.ndarray, proba: np.ndarray) -> float:
    res = minimize_scalar(lambda t: nll(y, apply_temperature(proba, t)).mean(), bounds=(0.5, 2.0), method="bounded")
    return float(res.x)


def crossfit_temperature(y, proba, groups, n_folds: int, seed: int) -> Tuple[np.ndarray, List[float]]:
    out, temps = np.empty_like(proba), []
    for _, held in kfold_splits(np.unique(groups), n_folds, seed):
        mask = np.isin(groups, held)
        t = fit_temperature(y[~mask], proba[~mask])
        out[mask] = apply_temperature(proba[mask], t)
        temps.append(t)
    return out, temps


def temperature_study(y, proba, groups, n_folds: int, seed: int) -> Dict[str, object]:
    scaled, temps = crossfit_temperature(y, proba, groups, n_folds, seed)
    before, after = float(nll(y, proba).mean()), float(nll(y, scaled).mean())
    t_full = fit_temperature(y, proba)
    return {
        "log_loss_before": before,
        "log_loss_after_crossfit": after,
        "gain": before - after,
        "temperature_per_fold": temps,
        "temperature_full_holdout": t_full,
        "adopt": (before - after) > ADOPT_GAIN,
        "rule": f"adopt only if the cross-fitted holdout gain exceeds {ADOPT_GAIN}",
    }


# ----------------------------------------------------------------- context


def run_lengths(events: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """How many identical events in a row end at each row (1 = the event differs from the previous one)."""
    out = np.ones(len(events), dtype=np.int64)
    for i in range(1, len(events)):
        if starts[i] == starts[i - 1] and events[i] == events[i - 1]:
            out[i] = out[i - 1] + 1
    return out


def cutoff_context(frame: pd.DataFrame, rows: np.ndarray, cols) -> pd.DataFrame:
    """Per-sample context of the cutoff row: current event, prefix length, run length, gap."""
    seq = frame[cols.sequence_id].to_numpy()
    events = frame[cols.event].to_numpy()
    ts = frame[cols.timestamp].to_numpy(dtype=np.float64)
    new_seq = np.r_[True, seq[1:] != seq[:-1]]
    starts = np.cumsum(new_seq)
    gap = np.where(new_seq, np.nan, np.r_[np.nan, np.diff(ts)])
    runs = run_lengths(events, starts)
    return pd.DataFrame(
        {
            "current_event": events[rows],
            "prefix_len": frame[POS_COL].to_numpy()[rows] + 1,
            "run_length": runs[rows],
            "gap": gap[rows],
        }
    )


def slice_table(context: pd.DataFrame, losses: Dict[str, np.ndarray], key: str, bins=None) -> pd.DataFrame:
    values = context[key]
    if bins is not None:  # ordered intervals, so rows come out in bin order
        values = pd.cut(values, bins=bins, include_lowest=True)
    frame = pd.DataFrame({key: values, **{k: v for k, v in losses.items()}})
    grouped = frame.groupby(key, sort=True, observed=True)
    table = grouped.agg(["mean"]).droplevel(1, axis=1)
    table.insert(0, "n", grouped.size())
    table.index = table.index.astype(str)
    return table


# ----------------------------------------------------------------- test


def bootstrap_ci(values: np.ndarray, n_boot: int = N_BOOT, seed: int = 0) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def test_scores(y: np.ndarray, probas: Dict[str, np.ndarray], reference: str) -> Dict[str, Dict]:
    out = {}
    ref = nll(y, probas[reference])
    for name, proba in probas.items():
        loss = nll(y, proba)
        row = {"log_loss": float(loss.mean()), "ci95": bootstrap_ci(loss), "accuracy": float((proba.argmax(1) == y).mean())}
        if name != reference:
            diff = ref - loss
            row[f"{reference}_minus_this"] = float(diff.mean())
            row[f"{reference}_minus_this_ci95"] = bootstrap_ci(diff)
        out[name] = row
    return out


def diversity(y: np.ndarray, probas: Dict[str, np.ndarray], blended: np.ndarray) -> Dict[str, object]:
    names = list(probas)
    losses = np.stack([nll(y, probas[n]) for n in names])
    corr = np.corrcoef(losses)
    best = int(np.argmin(losses.mean(axis=1)))
    b = nll(y, blended)
    return {
        "nll_correlation": {a: {c: float(corr[i, j]) for j, c in enumerate(names)} for i, a in enumerate(names)},
        "best_member": names[best],
        "blend_beats_best_member_share": float((b < losses[best]).mean()),
        "oracle_member_log_loss": float(losses.min(axis=0).mean()),  # pick the best member per sample (unreachable)
    }


def crossfit_blend_holdout(y, probas: Sequence[np.ndarray], groups, n_folds: int, seed: int) -> np.ndarray:
    blended, _ = crossfit_blend(list(probas), y, groups, n_folds, seed)
    return blended


def subset_average_scores(y: np.ndarray, probas: Dict[str, np.ndarray]) -> List[Dict[str, object]]:
    """For every k: mean log loss of the equal-weight average of each k-member subset.

    Reports the best subset, the mean over subsets and their spread (max - min):
    how much the choice of members matters at each ensemble size.
    """
    names = list(probas)
    out = []
    for k in range(1, len(names) + 1):
        scores = {c: float(nll(y, np.mean([probas[n] for n in c], axis=0)).mean()) for c in combinations(names, k)}
        values = np.array(list(scores.values()))
        best = min(scores, key=scores.get)
        out.append({
            "k": k,
            "n_subsets": len(scores),
            "best": scores[best],
            "best_members": list(best),
            "mean": float(values.mean()),
            "spread": float(values.max() - values.min()),
        })
    return out


def nested_blend_scores(y, probas: Dict[str, np.ndarray], groups, sizes: Sequence[int], n_folds: int, seed: int) -> List[Dict[str, object]]:
    """Cross-fitted weighted blend and equal-weight average of the first k members, for each k in `sizes`."""
    names = list(probas)
    out = []
    for k in sizes:
        members = [probas[n] for n in names[:k]]
        out.append({
            "k": k,
            "members": names[:k],
            "crossfit_weighted": float(nll(y, crossfit_blend_holdout(y, members, groups, n_folds, seed)).mean()),
            "equal_average": float(nll(y, np.mean(members, axis=0)).mean()),
        })
    return out


__all__ = [
    "apply_temperature",
    "blend",
    "bootstrap_ci",
    "crossfit_blend_holdout",
    "cutoff_context",
    "diversity",
    "fit_temperature",
    "nested_blend_scores",
    "nll",
    "slice_table",
    "subset_average_scores",
    "temperature_study",
    "test_scores",
]
