"""Exploratory data analysis: summary JSON, detailed report JSON and figures in outputs/eda/.

Two files are written:
  eda_summary.json  the short overview (sizes, class shares, missing values, column roles)
  eda_detail.json   the detailed report: position effects, transitions and runs, how far
                    back the history matters, and what each side column adds once the
                    current event is known (data_exploration/{structure,history,columns,shift}.py)
The detailed report reads the training rows and the test prefixes only.
"""

import logging
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from configs.config import Config
from data_exploration import columns, history, plots, shift, structure
from data_exploration.table import build_event_table
from data_loading import EventVocab, load_test, load_test_labels, load_train
from utils.io import save_json

logger = logging.getLogger("data_exploration.eda")


def _summary(train: pd.DataFrame, test: pd.DataFrame, labels: pd.DataFrame, config: Config) -> Dict[str, Any]:
    cols = config.columns
    seq = cols.sequence_id
    train_len = train.groupby(seq).size()
    test_len = test.groupby(seq).size()
    gaps = train.groupby(seq)[cols.timestamp].diff().dropna()
    candidates = [c for c in cols.categorical if c != cols.event]
    return {
        "train_rows": len(train),
        "train_sequences": int(train[seq].nunique()),
        "test_sequences": int(test[seq].nunique()),
        "train_length": train_len.describe().round(2).to_dict(),
        "test_prefix_length": test_len.describe().round(2).to_dict(),
        "event_share_train": train[cols.event].value_counts(normalize=True).round(4).to_dict(),
        "next_event_share_test": labels[cols.test_label].value_counts(normalize=True).round(4).to_dict(),
        "missing_fraction": train.isna().mean().round(4)[lambda s: s > 0].to_dict(),
        "constant_within_sequence": {
            c: float((train.groupby(seq)[c].nunique() <= 1).mean()) for c in candidates
        },
        "columns_determined_by_event": [
            c for c in candidates if (train.groupby(cols.event)[c].nunique() <= 1).all()
        ],
        "gap": gaps.describe().round(4).to_dict(),
    }


def _json_safe(value: Any) -> Any:
    """Plain Python containers and numbers; a statistic that is undefined (NaN, inf) becomes None."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def build_detail(train: pd.DataFrame, test: pd.DataFrame, vocab: EventVocab, config: Config) -> Dict[str, Any]:
    """Detailed report from the training rows and the test prefixes (no labels of the test set)."""
    cols, cfg = config.columns, config.eda
    table = build_event_table(train, vocab, config)
    min_prefix_len = config.samples.eval_prefix_len_range[0]
    return _json_safe({
        "classes": list(vocab.classes),
        "eval_prefix_len_range": list(config.samples.eval_prefix_len_range),
        "overview": structure.overview(train, test, table, cols),
        "lengths": structure.lengths(train, test, cols, cfg.position_bucket),
        "class_share": structure.class_shares(table),
        "position": structure.position_profile(table, cfg),
        "transition": structure.transitions(table, cfg),
        "runs": structure.runs(table),
        "history": {
            "lag_information": history.lag_information(table, cfg, min_prefix_len),
            "seen_recently": history.seen_recently(table, cfg.seen_windows),
            "sequence_tendency": history.sequence_tendency(table, cfg),
        },
        "gap": columns.time_gaps(table, cfg),
        "categorical": columns.categorical_columns(table, cols, cfg),
        "numeric": columns.numeric_columns(table, cols, cfg),
        "train_vs_test": shift.train_vs_test(table, test, vocab, cols),
    })


def run_eda(config: Config) -> Dict[str, Any]:
    train = load_train(config.paths, config.columns)
    test = load_test(config.paths, config.columns)
    labels = load_test_labels(config.paths, config.columns)
    vocab = EventVocab.from_events(train[config.columns.event])
    out = Path(config.paths.eda_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = _summary(train, test, labels, config)
    save_json(summary, str(out / "eda_summary.json"))
    detail = build_detail(train, test, vocab, config)
    save_json(detail, str(out / "eda_detail.json"))
    plots.draw_all(detail, out)
    logger.info("EDA written to %s (eda_summary.json, eda_detail.json, %d figures)", out, len(list(out.glob("*.png"))))
    return summary
