"""Figures for the presentation (slides/slides.tex).

One panel per figure, drawn at the size it has on a 16:9 Beamer slide, so the
text is readable when projected. Reads only result files that are already in
the repository; nothing is retrained.

    python scripts/slide_figures.py          # -> slides/figures/*.pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import logging

import matplotlib

matplotlib.use("Agg")
logging.getLogger("fontTools").setLevel(logging.ERROR)  # quiet font-subsetting notes
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "slides" / "figures"

INK, ACCENT, BLUE, GREY = "#14213D", "#B9531A", "#2F6DB5", "#8A8F9C"
SIZE = (5.6, 2.15)  # inches: the width of the slide's text area, leaving room for a title and one line

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
    "axes.edgecolor": "#9AA0AC", "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.6, "lines.markersize": 4,
    "pdf.fonttype": 42,
})


def load(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text())


def save(fig, name: str) -> None:
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / name)
    plt.close(fig)


def information_by_lag() -> None:
    """I(next event; event k rows back | current event), net of a shuffled baseline (EDA)."""
    rows = load("results/eda/eda_detail.json")["history"]["lag_information"]
    fig, ax = plt.subplots(figsize=SIZE)
    ax.plot([r["lag"] for r in rows], [r["net"] for r in rows], color=ACCENT, marker="o")
    ax.axvline(32, color=GREY, ls="--", lw=1)
    ax.annotate("32 rows back: 0.006 nats", xy=(32, 0.0061), xytext=(40, 0.045), color=INK,
                arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
    ax.set(xlim=(0, 82), ylim=(0, 0.105), xlabel="k (rows back from the cutoff)",
           ylabel="information about the\nnext event (nats)")
    ax.grid(alpha=0.25)
    save(fig, "information_by_lag.pdf")


def attention_by_lag() -> None:
    """First-layer attention of the cutoff row, mean over heads, tuned Transformer vs the RoPE default."""
    fig, ax = plt.subplots(figsize=SIZE)
    for tag, label, colour in [("tf_final", "learned rows-back vectors", ACCENT), ("tf_rope", "RoPE", BLUE)]:
        weights = load(f"results/why/deep_{tag}.json")["attention"]["mean_over_heads"][0]
        ax.plot(range(len(weights)), weights, color=colour, label=label)
    ax.axvline(20, color=GREY, ls="--", lw=1)
    ax.set_yscale("log")
    ax.set(xlim=(0, 63), xlabel="rows back from the cutoff", ylabel="attention weight\n(layer 1)")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(alpha=0.25)
    save(fig, "attention_by_lag.pdf")


def loss_by_run_length() -> None:
    """Holdout loss of the 12-member blend by how many rows the current event has repeated."""
    slices = load("results/final12/final_analysis.json")["holdout"]["slices"]["run_length"]
    labels = ["1 (just\nchanged)", "2", "3", "4–5", "6–10", "over 10"]
    values = [v["blend"] for v in slices.values()]
    fig, ax = plt.subplots(figsize=SIZE)
    bars = ax.bar(labels, values, color=[ACCENT] + [BLUE] * (len(values) - 1), width=0.6)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.03, f"{value:.2f}", ha="center", color=INK, fontsize=9)
    ax.set(ylim=(0, 1.85), xlabel="rows the current event has repeated", ylabel="holdout log loss")
    ax.grid(alpha=0.25, axis="y")
    save(fig, "loss_by_run_length.pdf")


def pair_jsd_by_lag() -> None:
    """JSD between real and generated (event t, event t+k) pairs; floor = real vs real."""
    s = load("results/generation/structure.json")
    lags = s["settings"]["lags"]
    fig, ax = plt.subplots(figsize=SIZE)
    ax.plot(lags, [s["real_vs_real_floor"][f"lag{k}_pair_jsd"] for k in lags], color=INK, ls="--", marker="o",
            label="real vs real (floor)")
    for tag, label, colour in [("gen_tf_t10", "Transformer, T = 1.0", ACCENT), ("gen_markov", "Markov chain", BLUE)]:
        ax.plot(lags, [s["generators"][tag][f"lag{k}_pair_jsd"] for k in lags], color=colour, marker="o",
                label=label)
    ax.set_xscale("log", base=2)
    ax.set_xticks(lags, [str(k) for k in lags])
    ax.set(ylim=(0, 0.055), xlabel="k (steps apart)", ylabel="JSD of event pairs (bits)")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(alpha=0.25)
    save(fig, "pair_jsd_by_lag.pdf")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    information_by_lag()
    attention_by_lag()
    loss_by_run_length()
    pair_jsd_by_lag()
    print(f"wrote 4 figures to {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
