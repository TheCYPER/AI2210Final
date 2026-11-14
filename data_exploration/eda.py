"""Exploratory data analysis: summary JSON + a handful of plots in outputs/eda/."""

import logging
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from configs.config import Config  # noqa: E402
from data_loading import EventVocab, load_test, load_test_labels, load_train  # noqa: E402
from utils.io import save_json  # noqa: E402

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


def _transition_matrix(train: pd.DataFrame, vocab: EventVocab, config: Config) -> np.ndarray:
    cols = config.columns
    cur = vocab.encode(train[cols.event].to_numpy())
    nxt = train.groupby(cols.sequence_id)[cols.event].shift(-1)
    mask = nxt.notna().to_numpy()
    counts = np.zeros((vocab.size, vocab.size))
    np.add.at(counts, (cur[mask], vocab.encode(nxt[mask].to_numpy())), 1)
    return counts / counts.sum(axis=1, keepdims=True)


def _plots(train, test, vocab: EventVocab, config: Config, out: Path) -> None:
    cols = config.columns
    fig, ax = plt.subplots(figsize=(9, 4))
    train[cols.event].value_counts().plot.bar(ax=ax)
    ax.set_title("Event frequency (train)")
    fig.tight_layout()
    fig.savefig(out / "event_frequency.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(train.groupby(cols.sequence_id).size(), bins=40, alpha=0.6, label="train length")
    ax.hist(test.groupby(cols.sequence_id).size(), bins=40, alpha=0.6, label="test prefix length")
    ax.legend()
    ax.set_title("Sequence lengths")
    fig.tight_layout()
    fig.savefig(out / "sequence_length.png", dpi=120)
    plt.close(fig)

    trans = _transition_matrix(train, vocab, config)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(trans, cmap="viridis")
    ax.set_xticks(range(vocab.size), vocab.classes, rotation=90, fontsize=7)
    ax.set_yticks(range(vocab.size), vocab.classes, fontsize=7)
    ax.set_xlabel("next event")
    ax.set_ylabel("current event")
    fig.colorbar(im, ax=ax)
    ax.set_title("P(next | current)")
    fig.tight_layout()
    fig.savefig(out / "transition_matrix.png", dpi=120)
    plt.close(fig)


def run_eda(config: Config) -> Dict[str, Any]:
    train = load_train(config.paths, config.columns)
    test = load_test(config.paths, config.columns)
    labels = load_test_labels(config.paths, config.columns)
    vocab = EventVocab.from_events(train[config.columns.event])
    out = Path(config.paths.eda_dir)
    out.mkdir(parents=True, exist_ok=True)
    summary = _summary(train, test, labels, config)
    save_json(summary, str(out / "eda_summary.json"))
    _plots(train, test, vocab, config, out)
    logger.info("EDA written to %s", out)
    return summary
