#!/usr/bin/env python3
"""Run the probes of analysis/why.py on saved holdout models and plot them.

    python scripts/why_analysis.py --deep gru_plain,gru_learned,tf_rope,tf_final   # torch models
    python scripts/why_analysis.py --lgbm lgbm_final                              # LightGBM (own process)
    python scripts/why_analysis.py --markov                                       # order-k Markov tables
    python scripts/why_analysis.py --recency                                      # last occurrence of each type; MI by lag
    python scripts/why_analysis.py --plot                                         # figures from the JSONs

Each probe writes results/why/<name>.json; --plot reads them all and writes
results/figures/why_*.png. Deep models and LightGBM must run in separate calls
(they cannot share a process on macOS). Nothing is trained except the Markov
tables, and the test set is never read.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib  # noqa: E402

from analysis import why  # noqa: E402
from utils.logger import setup_logger  # noqa: E402

OUT = ROOT / "results" / "why"
FIG = ROOT / "results" / "figures"


def _save(name: str, payload: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(payload, indent=1))


def _load_model(tag: str):
    return joblib.load(ROOT / "outputs" / "models" / f"holdout_{tag}.joblib")


def _groups(tag: str):
    run = json.loads((ROOT / "results" / f"{tag}_holdout.json").read_text())
    return run["feature_groups"], run


def run_deep(tags, n_context: int, n_saliency: int) -> None:
    groups0 = None
    data = None
    for tag in tags:
        groups, run = _groups(tag)
        if data is None or groups != groups0:
            groups0, data = groups, why.holdout_data(groups)
        _, _, _, val = data
        fitted = _load_model(tag)
        seq = fitted.representation.transform(val)
        model = fitted.model
        out = {
            "tag": tag,
            "model": run["model"],
            "params": run["params"],
            "holdout_log_loss": run["val"]["log_loss"],
            "n_val_samples": len(val),
        }
        ctx = why.subsample(len(seq), n_context, seed=1)
        out["context_curve"] = why.context_curve(model, seq, ctx, mode="mask")
        out["context_curve_resampled"] = why.context_curve(model, seq, ctx, mode="resample")
        out["saliency"] = why.saliency_by_lag(model, seq, why.subsample(len(seq), n_saliency, seed=2))
        if run["model"] == "transformer":
            out["attention"] = why.attention_by_lag(model, seq, why.subsample(len(seq), n_saliency, seed=3))
        _save(f"deep_{tag}", out)


def run_lgbm(tag: str) -> None:
    _save(f"lgbm_{tag}", {"tag": tag, **why.lgbm_importance(_load_model(tag))})


def run_markov() -> None:
    cfg, prepared, train_ids, val = why.holdout_data(("current",))
    _save("markov_orders", {"rows": why.markov_orders(cfg, prepared, train_ids, val)})


def run_recency() -> None:
    from configs.config import Config
    from data_loading.loader import load_train

    cfg = Config()
    cols = cfg.columns
    frame = load_train(cfg.paths, cols).sort_values([cols.sequence_id, cols.event_index], kind="stable")
    table = why.rows_since_last(frame, cols.sequence_id, cols.event, tuple(cfg.samples.eval_prefix_len_range))
    mi = why.lagged_mutual_information(frame, cols.sequence_id, cols.event, tuple(cfg.samples.eval_prefix_len_range))
    _save("recency", {"prefix_range": list(cfg.samples.eval_prefix_len_range), "by_event": table, "lagged_mi": mi})


# --------------------------------------------------------------------- figures

LABELS = {
    "gru_plain": "GRU, no position vectors",
    "gru_learned": "GRU + rows-back vectors",
    "gru_final": "GRU final (tuned)",
    "lstm_final": "LSTM final (tuned)",
    "tf_rope": "Transformer, RoPE",
    "tf_final": "Transformer final (learned pos., tuned)",
}


def plot() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    FIG.mkdir(parents=True, exist_ok=True)
    deep = {p.stem[5:]: json.loads(p.read_text()) for p in sorted(OUT.glob("deep_*.json"))}

    if deep:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        panels = [
            ("context_curve_resampled", "older rows replaced by another cutoff's rows"),
            ("context_curve", "older rows masked as padding"),
        ]
        for ax, (key, title) in zip(axes, panels):
            for tag, d in deep.items():
                if key not in d:
                    continue
                c = d[key]
                ax.plot([r["rows_visible"] for r in c], [r["log_loss"] for r in c], marker="o", ms=3,
                        label=LABELS.get(tag, tag))
            ax.set_xscale("log", base=2)
            ax.set_xlabel("rows of this cutoff's own history the model sees")
            ax.set_title(title, fontsize=10)
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("holdout log loss")
        axes[0].legend(fontsize=8)
        fig.suptitle("How much history does each model use?")
        fig.tight_layout()
        fig.savefig(FIG / "why_context_curve.png", dpi=160)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for tag, d in deep.items():
            share = np.array(d["saliency"]["share"])
            axes[0].plot(np.arange(len(share)), share, label=LABELS.get(tag, tag))
            axes[1].plot(np.arange(len(share)), np.cumsum(share), label=LABELS.get(tag, tag))
        axes[0].set_yscale("log")
        axes[0].set_xlabel("rows back from the cutoff row")
        axes[0].set_ylabel("share of |grad x input|")
        axes[0].set_title("Where does the prediction depend on the input?")
        axes[1].set_xlabel("rows back from the cutoff row")
        axes[1].set_ylabel("cumulative share")
        axes[1].axhline(0.9, color="grey", lw=0.8, ls="--")
        for ax in axes:
            ax.grid(alpha=0.3)
        axes[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIG / "why_saliency_by_lag.png", dpi=160)
        plt.close(fig)

        tfs = {t: d for t, d in deep.items() if "attention" in d}
        if tfs:
            fig, axes = plt.subplots(1, len(tfs), figsize=(5.5 * len(tfs), 4), squeeze=False)
            for ax, (tag, d) in zip(axes[0], tfs.items()):
                for layer, w in enumerate(d["attention"]["mean_over_heads"]):
                    ax.plot(np.arange(len(w)), w, label=f"layer {layer + 1}")
                ax.set_yscale("log")
                ax.set_xlabel("rows back from the cutoff row")
                ax.set_ylabel("attention of the cutoff row (mean over heads)")
                ax.set_title(LABELS.get(tag, tag), fontsize=10)
                ax.grid(alpha=0.3)
                ax.legend(fontsize=8)
            fig.tight_layout()
            fig.savefig(FIG / "why_attention_by_lag.png", dpi=160)
            plt.close(fig)

    lgbm = sorted(OUT.glob("lgbm_*.json"))
    if lgbm:
        d = json.loads(lgbm[-1].read_text())
        groups = d["gain_share_by_group"]
        fig, ax = plt.subplots(figsize=(6, 3.2))
        ax.barh(list(groups)[::-1], list(groups.values())[::-1], color="#4c72b0")
        ax.set_xlabel("share of total split gain")
        ax.set_title(f"LightGBM ({d['tag']}): gain by feature group")
        fig.tight_layout()
        fig.savefig(FIG / "why_lgbm_gain_by_group.png", dpi=160)
        plt.close(fig)
    recency = OUT / "recency.json"
    if recency.exists():
        d = json.loads(recency.read_text())
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4))
        mi = d["lagged_mi"]
        axes[0].plot([r["lag"] for r in mi], [r["mutual_information"] for r in mi], marker="o", ms=2.5)
        axes[0].set_yscale("log")
        axes[0].set_xlabel("k (rows back from the next event; 1 = cutoff row)")
        axes[0].set_ylabel("I(next event; event k rows back), nats")
        axes[0].set_title("Information in a single older event", fontsize=10)
        windows = [int(k.split("_")[1]) for k in next(iter(d["by_event"].values())) if k.startswith("within_")]
        # the event types whose time_since feature LightGBM uses most, plus the rarest
        shown = ["MAINTENANCE_CHECK", "RECOVERY", "TEMP_WARNING", "COMPONENT_REPLACED", "LOAD_INCREASE",
                 "COOLING_FAULT", "PRESSURE_WARNING", "CONTROL_ALERT"]
        for event in shown:
            if event in d["by_event"]:
                v = d["by_event"][event]
                axes[1].plot(windows, [v[f"within_{w}"] for w in windows], marker="o", ms=3, label=event)
        axes[1].set_xticks(windows)
        axes[1].set_ylim(0, 1.02)
        axes[1].set_xlabel("window (rows, including the cutoff row)")
        axes[1].set_ylabel("share of cutoffs")
        axes[1].set_title("Latest occurrence of each type lies inside the window", fontsize=10)
        axes[1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        for ax in axes:
            ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIG / "why_history_in_the_data.png", dpi=160)
        plt.close(fig)
    print(f"figures in {FIG}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--deep", default=None, help="comma-separated tags of saved holdout deep models")
    parser.add_argument("--lgbm", default=None, help="tag of a saved holdout LightGBM model")
    parser.add_argument("--markov", action="store_true", help="order-k Markov tables on the holdout split")
    parser.add_argument("--recency", action="store_true", help="rows back to the last occurrence of each event type")
    parser.add_argument("--plot", action="store_true", help="figures from results/why/*.json")
    parser.add_argument("--n_context", type=int, default=30000, help="validation samples for the context curve")
    parser.add_argument("--n_saliency", type=int, default=10000, help="validation samples for saliency/attention")
    args = parser.parse_args()
    setup_logger("analysis.why")
    if args.deep:
        run_deep([t.strip() for t in args.deep.split(",") if t.strip()], args.n_context, args.n_saliency)
    if args.lgbm:
        run_lgbm(args.lgbm)
    if args.markov:
        run_markov()
    if args.recency:
        run_recency()
    if args.plot:
        plot()
    return 0


if __name__ == "__main__":
    sys.exit(main())
