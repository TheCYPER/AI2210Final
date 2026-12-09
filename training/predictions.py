"""Prediction files: the probabilities a run was scored on, kept for blending.

Models are never loaded together (LightGBM and PyTorch cannot share a process),
so every run writes its own file and ensembling/ only reads files:

  holdout_<name>.npz   --mode train      rows, sequence_id, y_true, y_proba, classes, meta
  test_<name>.csv      --mode evaluate   sequence_id, predicted_next_event, one column per class
  test_<name>.meta.json                  the run configuration behind the CSV

<name> is `Config.prediction_name()`: the model type, or the run's --tag.
`meta` is `run_fingerprint(config)`. A blend records it per member when its
weights are fitted and compares it before scoring the test set, so weights
are never applied to a member trained with other settings.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from configs.config import Config
from utils.metrics import normalize_proba

HOLDOUT_KEYS = ("rows", "sequence_id", "y_true", "y_proba", "classes")
PREDICTED_COL = "predicted_next_event"
SPLIT_SUFFIX = {"holdout": ".npz", "test": ".csv"}
BLEND_NAME = "blend"  # reserved: the blend's own result and prediction files use it
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def is_valid_name(name: str) -> bool:
    """Prediction names end up in file names: letters, digits, '_', '-' and '.' only."""
    return bool(_NAME.fullmatch(name))


def is_member_name(name: str) -> bool:
    """A name a run may save its predictions under (valid and not reserved)."""
    return is_valid_name(name) and name != BLEND_NAME


def run_fingerprint(config: Config) -> Dict[str, Any]:
    """What must be equal for two runs to count as the same model configuration."""
    fingerprint = {
        "model": config.models.model_type,
        "params": config.model_params(),
        "feature_groups": list(config.features.groups),
        "train_max_samples_per_seq": config.samples.train_max_samples_per_seq,
    }
    changed = config.changed_feature_params()
    if changed:  # absent for default settings: files saved before they could be changed still match
        fingerprint["feature_params"] = changed
    if config.columns.drop:  # same rule: absent when nothing is dropped
        fingerprint["dropped_columns"] = list(config.columns.drop)
    return json.loads(json.dumps(fingerprint, sort_keys=True))  # same form as after a save/load


def _checked(name: str) -> str:
    if not is_valid_name(name):
        raise ValueError(f"Invalid prediction name '{name}': use letters, digits, '_', '-' or '.'")
    return name


def predictions_path(config: Config, split: str, name: str) -> Path:
    """File for `split` ("holdout" or "test") predictions saved under `name`."""
    if split not in SPLIT_SUFFIX:
        raise ValueError(f"Unknown prediction split '{split}' (expected one of {sorted(SPLIT_SUFFIX)})")
    return Path(config.paths.predictions_dir) / f"{split}_{_checked(name)}{SPLIT_SUFFIX[split]}"


@dataclass(frozen=True)
class HoldoutPredictions:
    name: str
    rows: np.ndarray  # cutoff row positions in the sorted training frame, shape (n,)
    sequence_ids: np.ndarray  # shape (n,)
    y_true: np.ndarray  # class ids, shape (n,)
    y_proba: np.ndarray  # shape (n, n_classes)
    classes: Tuple[str, ...]
    meta: Optional[Dict[str, Any]] = None  # run_fingerprint of the run; None for files saved without it


def save_holdout_predictions(
    path,
    rows: np.ndarray,
    sequence_ids: np.ndarray,
    y_true: np.ndarray,
    y_proba: np.ndarray,
    classes: Sequence[str],
    meta: Optional[Dict[str, Any]] = None,
) -> str:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "rows": np.asarray(rows, dtype=np.int64),
        "sequence_id": np.asarray(sequence_ids).astype(str),
        "y_true": np.asarray(y_true, dtype=np.int64),
        "y_proba": normalize_proba(y_proba),
        "classes": np.asarray(list(classes), dtype=str),
    }
    if meta is not None:
        arrays = {**arrays, "meta": np.asarray(json.dumps(meta, sort_keys=True))}
    np.savez_compressed(target, **arrays)
    return str(target)


def load_holdout_predictions(path, name: str) -> HoldoutPredictions:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(
            f"No holdout predictions for '{name}' at {source}. Run "
            f"`python main.py --mode train --model <model>` first (add `--tag {name}` if that is not the model name)."
        )
    with np.load(source) as data:
        missing = [key for key in HOLDOUT_KEYS if key not in data.files]
        if missing:
            raise ValueError(f"{source} is not a holdout prediction file (missing {missing})")
        loaded = HoldoutPredictions(
            name=name,
            rows=data["rows"],
            sequence_ids=data["sequence_id"],
            y_true=data["y_true"],
            y_proba=data["y_proba"],
            classes=tuple(str(c) for c in data["classes"]),
            meta=json.loads(str(data["meta"])) if "meta" in data.files else None,
        )
    n = len(loaded.rows)
    if not (len(loaded.sequence_ids) == len(loaded.y_true) == n and loaded.y_proba.shape == (n, len(loaded.classes))):
        raise ValueError(f"{source} holds arrays of inconsistent shapes")
    return loaded


def _meta_path(path) -> Path:
    return Path(path).with_suffix(".meta.json")


def save_test_predictions(
    path,
    sequence_ids: np.ndarray,
    proba: np.ndarray,
    classes: Sequence[str],
    id_col: str,
    meta: Optional[Dict[str, Any]] = None,
) -> str:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    names = np.asarray(list(classes), dtype=object)
    frame = pd.DataFrame(proba, columns=list(classes))
    frame.insert(0, id_col, np.asarray(sequence_ids))
    frame.insert(1, PREDICTED_COL, names[np.asarray(proba).argmax(axis=1)])
    frame.to_csv(target, index=False)
    sidecar = _meta_path(target)
    if meta is not None:
        sidecar.write_text(json.dumps(meta, sort_keys=True, indent=2))
    elif sidecar.exists():
        sidecar.unlink()  # a configuration left by an earlier run would describe the wrong predictions
    return str(target)


def load_test_meta(path) -> Optional[Dict[str, Any]]:
    """Configuration saved next to a test prediction file, or None if there is none."""
    sidecar = _meta_path(path)
    return json.loads(sidecar.read_text()) if sidecar.exists() else None


def load_test_predictions(path, name: str, classes: Sequence[str], id_col: str) -> pd.DataFrame:
    """Probabilities indexed by sequence id, columns in `classes` order."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(
            f"No test predictions for '{name}' at {source}. Run "
            f"`python main.py --mode evaluate --model <model>` first (add `--tag {name}` if that is not the model name)."
        )
    frame = pd.read_csv(source)
    missing = [c for c in (id_col, *classes) if c not in frame.columns]
    if missing:
        raise ValueError(f"{source} is missing columns {missing[:5]}: its class set differs from the fitted blend")
    if frame[id_col].duplicated().any():
        raise ValueError(f"{source} lists a sequence more than once")
    return frame.set_index(id_col)[list(classes)]
