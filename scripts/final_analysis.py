#!/usr/bin/env python3
"""Error analysis, calibration and test intervals of the final members and their blend.

    python scripts/final_analysis.py                       # members of scripts/run_all.sh stage_final
    python scripts/final_analysis.py --members tf_final,gru_final
    python scripts/final_analysis.py --members <12 tags> --out results/final12 --figures results/final12/figures

Needs the members' holdout and test prediction files and the blend's test file
(scripts/run_all.sh final). Writes results/final/final_analysis.{json,md} and
results/figures/final_*.png. Fits nothing but a temperature (analysis/final_analysis.py).
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis import final_analysis as fa  # noqa: E402
from configs import Config  # noqa: E402
from data_loading import EventVocab, annotate_positions, load_test, load_train  # noqa: E402
from data_loading.samples import make_last_row_samples  # noqa: E402
from ensembling.runner import check_aligned  # noqa: E402
from training.pipeline import labels_for_test_prefixes  # noqa: E402
from training.predictions import load_holdout_predictions, load_test_predictions, predictions_path  # noqa: E402

OUT = ROOT / "results" / "final"
FIG = ROOT / "results" / "figures"
DEFAULT_MEMBERS = "tf_final,gru_final,lstm_final,lgbm_final"


def md_table(frame: pd.DataFrame, digits: int = 4) -> str:
    frame = frame.reset_index()
    head = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    sep = "|" + "|".join("---" for _ in frame.columns) + "|"
    rows = []
    for _, r in frame.iterrows():
        cells = [f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else str(v) for v in r.to_numpy()]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([head, sep, *rows])


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--members", default=DEFAULT_MEMBERS)
    parser.add_argument("--out", type=Path, default=OUT, help="folder for final_analysis.{json,md}")
    parser.add_argument("--figures", type=Path, default=FIG, help="folder for the final_*.png figures")
    return parser.parse_args(argv)


def main() -> int:
    args = parse_args()
    names = [m.strip() for m in args.members.split(",") if m.strip()]
    out, fig_dir = args.out, args.figures
    cfg = Config()
    cols = cfg.columns
    out.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------- holdout
    members = [load_holdout_predictions(predictions_path(cfg, "holdout", n), n) for n in names]
    check_aligned(members)
    first = members[0]
    y, groups, classes = first.y_true, first.sequence_ids, list(first.classes)
    hold = {m.name: m.y_proba for m in members}
    hold["blend"] = fa.crossfit_blend_holdout(y, list(hold.values()), groups, cfg.ensemble.n_folds, cfg.ensemble.seed)
    temp = {n: fa.temperature_study(y, p, groups, cfg.ensemble.n_folds, cfg.ensemble.seed) for n, p in hold.items()}
    losses = {n: fa.nll(y, p) for n, p in hold.items()}

    train = annotate_positions(load_train(cfg.paths, cols), cols)
    context = fa.cutoff_context(train, first.rows, cols)
    context["true_event"] = np.array(classes)[y]
    slices = {
        "true_event": fa.slice_table(context, losses, "true_event"),
        "current_event": fa.slice_table(context, losses, "current_event"),
        "prefix_len": fa.slice_table(context, losses, "prefix_len", bins=[89, 110, 130, 150, 170, 190, 220]),
        "run_length": fa.slice_table(context, losses, "run_length", bins=[0, 1, 2, 3, 5, 10, 1000]),
        "gap": fa.slice_table(context, losses, "gap", bins=list(np.nanquantile(context["gap"], [0, 0.2, 0.4, 0.6, 0.8, 1.0]))),
    }
    for key in ("true_event", "current_event"):  # categories: hardest first; binned slices keep their order
        slices[key] = slices[key].sort_values("blend", ascending=False)
    best_member = min(names, key=lambda n: losses[n].mean())
    blend_pred = hold["blend"].argmax(1)
    confusion = np.zeros((len(classes), len(classes)), dtype=np.int64)
    np.add.at(confusion, (y, blend_pred), 1)

    # ------------------------------------------------------------- test (read once, nothing fitted on it)
    test_frames = {n: load_test_predictions(predictions_path(cfg, "test", n), n, classes, cols.sequence_id) for n in [*names, "blend"]}
    ids = test_frames["blend"].index.to_numpy()
    vocab = EventVocab(classes=tuple(classes))
    y_test = labels_for_test_prefixes(cfg, vocab, ids)
    test = {n: f.loc[ids, classes].to_numpy(dtype=np.float64) for n, f in test_frames.items()}
    if temp["blend"]["adopt"]:
        test["blend+T"] = fa.apply_temperature(test["blend"], temp["blend"]["temperature_full_holdout"])
    scores = fa.test_scores(y_test, test, reference="blend")
    test_raw = annotate_positions(load_test(cfg.paths, cols), cols)
    last = make_last_row_samples(test_raw, vocab, cols)
    test_ctx = fa.cutoff_context(test_raw, last.rows, cols).set_index(last.sequence_ids).loc[ids].reset_index(drop=True)
    test_ctx["true_event"] = np.array(classes)[y_test]
    test_class = fa.slice_table(test_ctx, {n: fa.nll(y_test, p) for n, p in test.items()}, "true_event")

    report = {
        "members": names,
        "holdout": {
            "n_samples": int(len(y)),
            "log_loss": {n: float(v.mean()) for n, v in losses.items()},
            "temperature": temp,
            "diversity": fa.diversity(y, {n: hold[n] for n in names}, hold["blend"]),
            "confusion_blend": {"labels": classes, "matrix": confusion.tolist()},
            "slices": {k: json.loads(v.to_json(orient="index")) for k, v in slices.items()},
        },
        "test": {"n_prefixes": int(len(y_test)), "scores": scores, "by_true_event": json.loads(test_class.to_json(orient="index"))},
    }
    (out / "final_analysis.json").write_text(json.dumps(report, indent=1, default=float))

    # ------------------------------------------------------------- markdown
    lines = ["# Final models: error analysis", "",
             "Generated by `scripts/final_analysis.py` from saved prediction files. Holdout = grouped 80/20 split, "
             f"{len(y)} cutoffs (prefix length 90-220); the blend's holdout probabilities are cross-fitted.", "",
             "## Scores", "", "| model | holdout | test | test 95% CI | test acc | blend − model on test (95% CI) |", "|---|---|---|---|---|---|"]
    for n in [*names, "blend", *(["blend+T"] if "blend+T" in scores else [])]:
        s = scores[n]
        diff = s.get("blend_minus_this")
        dci = s.get("blend_minus_this_ci95")
        hold_ll = f"{losses[n].mean():.4f}" if n in losses else "—"
        lines.append(f"| {n} | {hold_ll} | {s['log_loss']:.4f} | {s['ci95'][0]:.4f}–{s['ci95'][1]:.4f} | {s['accuracy']:.3f} | "
                     + (f"{diff:+.4f} ({dci[0]:+.4f}…{dci[1]:+.4f})" if diff is not None else "—") + " |")
    lines += ["", "## Temperature scaling (cross-fitted on the holdout split)", "",
              "| model | before | after | gain | T (full holdout) | adopted |", "|---|---|---|---|---|---|"]
    for n, t in temp.items():
        lines.append(f"| {n} | {t['log_loss_before']:.4f} | {t['log_loss_after_crossfit']:.4f} | {t['gain']:+.4f} | "
                     f"{t['temperature_full_holdout']:.3f} | {'yes' if t['adopt'] else 'no'} |")
    lines += ["", f"Rule: {temp['blend']['rule']}.", ""]
    d = report["holdout"]["diversity"]
    lines += ["## Member diversity (holdout)", "",
              f"Best single member: {d['best_member']}. The blend has lower NLL than it on "
              f"{d['blend_beats_best_member_share']:.1%} of samples. Picking the best member per sample "
              f"(an unreachable oracle) would score {d['oracle_member_log_loss']:.4f}.", "",
              "Correlation of per-sample NLL:", "",
              md_table(pd.DataFrame(d["nll_correlation"]).round(3), 3), ""]
    for key, title in [("true_event", "true next event"), ("current_event", "current (last observed) event"),
                       ("prefix_len", "prefix length"), ("run_length", "run length of the current event"),
                       ("gap", "time gap to the previous row (quintiles)")]:
        lines += [f"## Holdout mean NLL by {title}", "", md_table(slices[key]), ""]
    lines += ["## Test mean NLL by true next event (900 prefixes: read with care)", "", md_table(test_class), ""]
    (out / "final_analysis.md").write_text("\n".join(lines))

    # ------------------------------------------------------------- figures
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tab = slices["true_event"].sort_values("blend", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    width = 0.8 / (len(names) + 1)
    xs = np.arange(len(tab))
    for i, n in enumerate([*names, "blend"]):
        ax.bar(xs + i * width, tab[n], width, label=n)
    ax.set_xticks(xs + 0.4 - width / 2, [f"{c}\n(n={k})" for c, k in zip(tab.index, tab["n"])], rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("mean NLL (holdout)")
    ax.set_title("Where the log loss comes from: true next event")
    ax.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(fig_dir / "final_nll_by_class.png", dpi=160)
    plt.close(fig)

    norm = confusion / confusion.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=75, fontsize=7)
    ax.set_yticks(range(len(classes)), classes, fontsize=7)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if norm[i, j] >= 0.1:
                ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted (top-1)")
    ax.set_ylabel("true next event")
    ax.set_title("Blend confusion matrix, holdout (row-normalised)")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(fig_dir / "final_confusion_blend.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    variants = {"blend": hold["blend"]}
    t = temp["blend"]["temperature_full_holdout"]
    variants[f"blend, T={t:.2f}"] = fa.apply_temperature(hold["blend"], t)
    for label, p in variants.items():
        conf, correct = p.max(1), p.argmax(1) == y
        edges = np.linspace(0, 1, 11)
        which = np.clip(np.digitize(conf, edges) - 1, 0, 9)
        xs_, ys_ = [], []
        for b in range(10):
            sel = which == b
            if sel.sum() > 50:
                xs_.append(conf[sel].mean())
                ys_.append(correct[sel].mean())
        ax.plot(xs_, ys_, marker="o", label=label)
    ax.plot([0, 1], [0, 1], color="grey", ls="--", lw=0.8)
    ax.set_xlabel("top-1 probability")
    ax.set_ylabel("top-1 accuracy")
    ax.set_title("Reliability (holdout)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "final_reliability.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, key, title in zip(axes, ["current_event", "prefix_len", "run_length"],
                              ["current event", "prefix length", "run length of current event"]):
        tab = slices[key]
        if key == "current_event":
            tab = tab.sort_values("blend", ascending=False)
        xs = np.arange(len(tab))
        ax.plot(xs, tab[best_member], marker="o", label=best_member)
        ax.plot(xs, tab["blend"], marker="o", label="blend")
        ax.set_xticks(xs, [str(i) for i in tab.index], rotation=60, ha="right", fontsize=7)
        ax.set_title(f"holdout NLL by {title}", fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "final_nll_slices.png", dpi=160)
    plt.close(fig)
    print(f"wrote {out / 'final_analysis.md'} and figures in {fig_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
