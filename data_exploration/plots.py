"""EDA figures (matplotlib, headless). Each function draws one PNG from the numbers of the report."""

from pathlib import Path
from typing import Any, Dict, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

DPI = 120
TOP_CLASSES = 6  # lines drawn in the position profile


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def event_frequency(classes: Sequence[str], counts: Sequence[int], out: Path) -> None:
    order = np.argsort(counts)[::-1]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar([classes[i] for i in order], [counts[i] for i in order])
    ax.tick_params(axis="x", rotation=90)
    ax.set_title("Event frequency (train)")
    _save(fig, out / "event_frequency.png")


def sequence_length(lengths: Dict[str, Any], out: Path) -> None:
    edges = np.asarray(lengths["edges"])
    width = (edges[1] - edges[0]) * 0.45
    fig, ax = plt.subplots(figsize=(7, 4))
    for offset, (key, label) in enumerate((("train", "train length"), ("test_prefix", "test prefix length"))):
        counts = np.asarray(lengths[key], dtype=float)
        ax.bar(edges[:-1] + offset * width, counts / max(counts.sum(), 1), width=width, align="edge", label=label)
    ax.set_xlabel("rows")
    ax.set_ylabel("share of sequences")
    ax.legend()
    ax.set_title("Sequence lengths")
    _save(fig, out / "sequence_length.png")


def transition_matrix(classes: Sequence[str], matrix: Sequence[Sequence[float]], out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(np.asarray(matrix), cmap="viridis")
    ax.set_xticks(range(len(classes)), classes, rotation=90, fontsize=7)
    ax.set_yticks(range(len(classes)), classes, fontsize=7)
    ax.set_xlabel("next event")
    ax.set_ylabel("current event")
    fig.colorbar(im, ax=ax)
    ax.set_title("P(next | current)")
    _save(fig, out / "transition_matrix.png")


def position_profile(classes: Sequence[str], position: Dict[str, Any], shares: Sequence[float], out: Path) -> None:
    by_row = np.asarray(position["share_by_row"])
    fig, ax = plt.subplots(figsize=(8, 4))
    for i in np.argsort(shares)[::-1][:TOP_CLASSES]:
        ax.plot(np.arange(1, len(by_row) + 1), by_row[:, i], label=classes[i])
    ax.set_xlabel("row in the sequence")
    ax.set_ylabel("share of sequences with this event")
    ax.legend(fontsize=7)
    ax.set_title("Event mix by position (rows every sequence has)")
    _save(fig, out / "position_profile.png")


def history_reach(history: Dict[str, Any], out: Path) -> None:
    lags, seen = history["lag_information"], history["seen_recently"]
    if not lags and not seen:
        return
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.bar(range(len(lags)), [r["net"] for r in lags])
    left.set_xticks(range(len(lags)), [str(r["lag"]) for r in lags])
    left.set_xlabel("rows back")
    left.set_ylabel("nats, given the current event, net of shuffled baseline")
    left.set_title("Information in the event k rows back", fontsize=10)
    if seen:
        right.plot([r["window"] for r in seen], [r["p_next_class_in_window"] for r in seen], marker="o")
        right.set_xscale("log", base=2)
    right.set_ylim(0, 1)
    right.set_xlabel("window (rows)")
    right.set_ylabel("share of cutoffs")
    right.set_title("Next class already seen in the last W rows", fontsize=10)
    _save(fig, out / "history_reach.png")


def time_gaps(gap: Dict[str, Any], out: Path) -> None:
    if not gap["hist"]:
        return
    edges, counts = np.asarray(gap["edges"]), np.asarray(gap["hist"], dtype=float)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(edges[:-1], counts / max(counts.sum(), 1), width=np.diff(edges), align="edge")
    ax.axvline(gap["stats"]["50%"], color="black", linewidth=1)
    ax.set_xlabel("time since the previous event")
    ax.set_ylabel("share of gaps")
    ax.set_title(f"Inter-event gaps (median {gap['stats']['50%']:.2f}, mean {gap['stats']['mean']:.2f})")
    _save(fig, out / "time_gaps.png")


def numeric_by_event(classes: Sequence[str], numeric: Dict[str, Any], out: Path) -> None:
    z = np.array([[np.nan if v is None else v for v in row] for row in numeric["z_by_event"]], dtype=float)
    if z.size == 0 or np.isnan(z).all():
        return
    limit = max(float(np.nanmax(np.abs(z))), 1e-6)
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(z, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(range(len(numeric["names"])), numeric["names"], rotation=90, fontsize=7)
    ax.set_yticks(range(len(classes)), classes, fontsize=7)
    fig.colorbar(im, ax=ax, label="mean z-score during the event")
    ax.set_title("Numeric columns by current event")
    _save(fig, out / "numeric_by_event.png")


def column_information(detail: Dict[str, Any], out: Path) -> None:
    """Net information each column adds about the next event once the current event is known."""
    rows = [("time gap (latest)", detail["gap"]["info_next_given_current"]["net"])]
    rows += [(name, c["info_next_given_current"]["net"]) for name, c in detail["categorical"]["columns"].items()]
    rows += [(name, c["info_next_given_current"]["net"]) for name, c in detail["numeric"]["columns"].items()
             if "info_next_given_current" in c]
    lags = detail["history"]["lag_information"]
    if lags:
        rows.append((f"event {lags[0]['lag']} row back", lags[0]["net"]))
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(8, max(3.0, 0.28 * len(rows))))
    ax.barh([r[0] for r in rows], [max(r[1], 0.0) for r in rows])
    ax.tick_params(axis="y", labelsize=7)
    ax.set_xlabel("nats, net of shuffled baseline")
    ax.set_title("I(next ; column | current event) at test-like cutoffs")
    _save(fig, out / "column_information.png")


def draw_all(detail: Dict[str, Any], out: Path) -> None:
    classes = detail["classes"]
    event_frequency(classes, detail["class_share"]["counts"], out)
    sequence_length(detail["lengths"], out)
    transition_matrix(classes, detail["transition"]["matrix"], out)
    position_profile(classes, detail["position"], detail["class_share"]["all_rows"], out)
    history_reach(detail["history"], out)
    time_gaps(detail["gap"], out)
    numeric_by_event(classes, detail["numeric"], out)
    column_information(detail, out)
