"""Load the EventFlow CSVs into chronologically sorted frames."""

import logging
from pathlib import Path

import pandas as pd

from configs.config import ColumnConfig, PathConfig

logger = logging.getLogger("data_loading.loader")


def _require_file(path: str) -> Path:
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(
            f"Missing data file: {path}. Download the EventFlow CSVs from the LMS "
            "link and place them in data/ (see README)."
        )
    return target


def _validate_columns(frame: pd.DataFrame, required, source: str) -> None:
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError(f"{source} is missing required columns: {missing}")


def load_events(path: str, columns: ColumnConfig) -> pd.DataFrame:
    """Read an event CSV and sort it by (sequence_id, event_index).

    The returned frame has a fresh RangeIndex, so integer row positions can be
    used as stable pointers by samples and representations.
    """
    frame = pd.read_csv(_require_file(path))
    required = (columns.sequence_id, columns.event_index, columns.timestamp, columns.event)
    _validate_columns(frame, required, path)
    ordered = frame.sort_values([columns.sequence_id, columns.event_index], kind="stable")
    logger.info(
        "Loaded %s: %d rows, %d sequences",
        path,
        len(ordered),
        ordered[columns.sequence_id].nunique(),
    )
    return ordered.reset_index(drop=True)


def load_train(paths: PathConfig, columns: ColumnConfig) -> pd.DataFrame:
    return load_events(paths.train_csv, columns)


def load_test(paths: PathConfig, columns: ColumnConfig) -> pd.DataFrame:
    return load_events(paths.test_csv, columns)


def load_test_labels(paths: PathConfig, columns: ColumnConfig) -> pd.DataFrame:
    labels = pd.read_csv(_require_file(paths.test_labels_csv))
    _validate_columns(labels, (columns.sequence_id, columns.test_label), paths.test_labels_csv)
    if not labels[columns.sequence_id].is_unique:
        raise ValueError("Test labels must contain one row per sequence_id")
    return labels
