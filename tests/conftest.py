"""Synthetic EventFlow-shaped data so tests run without the real CSVs."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.config import SENSOR_COLUMNS, Config, PathConfig  # noqa: E402

EVENTS = ["ALPHA", "BETA", "GAMMA", "DELTA", "EPSILON"]
SUBSYSTEM = {"ALPHA": "Power", "BETA": "Cooling", "GAMMA": "Cooling", "DELTA": "Motor", "EPSILON": "General"}
# Strongly structured transitions so learnable models clearly beat the prior.
TRANSITIONS = np.array(
    [
        [0.05, 0.80, 0.05, 0.05, 0.05],
        [0.05, 0.05, 0.80, 0.05, 0.05],
        [0.05, 0.05, 0.05, 0.80, 0.05],
        [0.05, 0.05, 0.05, 0.05, 0.80],
        [0.80, 0.05, 0.05, 0.05, 0.05],
    ]
)


def make_events(n_seq: int = 40, min_len: int = 30, max_len: int = 60, seed: int = 0, prefix: str = "TR") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_seq):
        length = int(rng.integers(min_len, max_len + 1))
        state = int(rng.integers(0, len(EVENTS)))
        ts = 0.0
        family, firmware = f"F{rng.integers(0, 3)}", f"FW{rng.integers(0, 3)}"
        for i in range(length):
            ts += float(rng.uniform(0.1, 2.0))
            event = EVENTS[state]
            row = {
                "sequence_id": f"{prefix}{s:05d}",
                "event_index": i,
                "timestamp": round(ts, 4),
                "event_type": event,
                "subsystem": SUBSYSTEM[event],
                "severity": int(rng.integers(0, 4)),
                "shift_code": int(rng.integers(0, 3)),
                "operator_group": f"G{rng.integers(0, 3)}",
                "device_family": family,
                "firmware_channel": firmware,
            }
            for c in SENSOR_COLUMNS:
                row[c] = np.nan if rng.random() < 0.05 else float(rng.normal(state, 1.0))
            rows.append(row)
            state = int(rng.choice(len(EVENTS), p=TRANSITIONS[state]))
    return pd.DataFrame(rows)


def write_dataset(directory: Path, seed: int = 0):
    """Write train/test/label CSVs mimicking the real release format."""
    train = make_events(n_seq=60, seed=seed)
    full_test = make_events(n_seq=20, min_len=40, max_len=60, seed=seed + 1, prefix="TE")
    rng = np.random.default_rng(seed)
    prefixes, labels = [], []
    for sid, group in full_test.groupby("sequence_id"):
        cut = int(rng.integers(30, len(group)))  # observed prefix length
        prefixes.append(group.iloc[:cut])
        labels.append({"sequence_id": sid, "next_event": group.iloc[cut]["event_type"]})
    directory.mkdir(parents=True, exist_ok=True)
    train.to_csv(directory / "eventflow_train.csv", index=False)
    pd.concat(prefixes).to_csv(directory / "eventflow_test.csv", index=False)
    pd.DataFrame(labels).to_csv(directory / "eventflow_test_labels.csv", index=False)


def small_config(tmp_path: Path) -> Config:
    data_dir = tmp_path / "data"
    write_dataset(data_dir)
    config = Config()
    paths = PathConfig(
        train_csv=str(data_dir / "eventflow_train.csv"),
        test_csv=str(data_dir / "eventflow_test.csv"),
        test_labels_csv=str(data_dir / "eventflow_test_labels.csv"),
        output_dir=str(tmp_path / "outputs"),
    )
    for directory in paths.all_output_dirs():
        Path(directory).mkdir(parents=True, exist_ok=True)
    return replace(
        config,
        paths=paths,
        samples=replace(config.samples, eval_prefix_len_range=(20, 50)),
        validation=replace(config.validation, n_folds=3),
        tuning=replace(config.tuning, n_trials=2),
        generation=replace(
            config.generation, prefix_len=20, horizon=8, n_prefixes=5, samples_per_prefix=4, nn_reference_size=30
        ),
    )


@pytest.fixture
def events() -> pd.DataFrame:
    return make_events()


@pytest.fixture
def config_on_disk(tmp_path) -> Config:
    return small_config(tmp_path)
