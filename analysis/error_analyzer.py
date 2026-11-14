"""Error analysis on out-of-fold predictions: where does the log loss come from?"""

import logging
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np

from utils.io import save_json
from utils.metrics import normalize_proba, per_class_nll

logger = logging.getLogger("analysis.error_analyzer")

N_CALIBRATION_BINS = 10


def calibration_table(y_true: np.ndarray, proba: np.ndarray, n_bins: int = N_CALIBRATION_BINS) -> Dict[str, Any]:
    """Reliability of the top-1 probability, plus expected calibration error."""
    conf = proba.max(axis=1)
    correct = proba.argmax(axis=1) == y_true
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if not mask.any():
            continue
        gap = abs(conf[mask].mean() - correct[mask].mean())
        ece += mask.mean() * gap
        bins.append({"bin": [float(lo), float(hi)], "count": int(mask.sum()),
                     "confidence": float(conf[mask].mean()), "accuracy": float(correct[mask].mean())})
    return {"ece": float(ece), "bins": bins}


def run_error_analysis(
    y_true: np.ndarray, y_proba: np.ndarray, class_names: Sequence[str], out_dir: str
) -> Dict[str, Any]:
    y = np.asarray(y_true, dtype=np.int64)
    proba = normalize_proba(y_proba)
    n_classes = len(class_names)
    pred = proba.argmax(axis=1)
    nll = per_class_nll(y, proba, n_classes)
    support = np.bincount(y, minlength=n_classes)
    total_nll = -np.log(proba[np.arange(len(y)), y]).sum()
    confusion = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(confusion, (y, pred), 1)

    per_class = [
        {
            "class": name,
            "support": int(support[c]),
            "mean_nll": None if np.isnan(nll[c]) else float(nll[c]),
            "share_of_total_nll": float(np.nan_to_num(nll[c]) * support[c] / total_nll) if total_nll else 0.0,
            "recall": float((pred[y == c] == c).mean()) if support[c] else None,
        }
        for c, name in enumerate(class_names)
    ]
    report = {
        "per_class": sorted(per_class, key=lambda r: -r["share_of_total_nll"]),
        "confusion_matrix": {"labels": list(class_names), "matrix": confusion.tolist()},
        "calibration": calibration_table(y, proba),
    }
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    save_json(report, f"{out_dir}/error_analysis.json")
    logger.info("Error analysis saved to %s (ECE %.4f)", out_dir, report["calibration"]["ece"])
    return report
