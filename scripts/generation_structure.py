"""Longer-range structure of the saved rollouts (generation section of the report).

`--mode generate` scores marginals, 2/3-grams, diversity and memorisation.
This script adds three checks that reach further than a trigram, computed from
the saved rollouts (results/generation/<tag>/rollouts.npz), so no model is
refitted:

  lag-k pair JSD   do events k steps apart co-occur as in real data (k up to 16)?
  run-length JSD   are bursts of one repeated event as long as in real data?
  prefix affinity  does each continuation resemble its own prefix's event mix
  gain             more than other prefixes', and does that fade over the horizon?

The real-vs-real floor uses the same held-out continuations as the generation
runs: the long-enough holdout sequences that were not chosen as prefixes,
rebuilt from the data (holdout split only; no test data).

    python scripts/generation_structure.py
    -> results/generation/structure.json, structure.md,
       results/figures/generation_structure.png
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from configs.config import Config  # noqa: E402
from data_loading import holdout_split  # noqa: E402
from generation.diagnostics import lag_pair_jsd, prefix_affinity_gain, run_length_jsd  # noqa: E402
from generation.runner import _event_arrays  # noqa: E402
from training.pipeline import prepare_train  # noqa: E402

TAGS = ["gen_tf_t10", "gen_gru_t10", "gen_tf_t08", "gen_tf_topk5", "gen_markov"]
LAGS = (1, 2, 4, 8, 16)


def held_out_continuations(prefixes: np.ndarray, horizon: int):
    """Real continuations of the chosen prefixes' sequences are in the npz; this
    returns those of every *other* long-enough holdout sequence (the floor set)."""
    config = Config().with_feature_groups(("current",))  # as in the generation runs; only event ids are read
    prepared = prepare_train(config)
    _, val_ids = holdout_split(
        prepared.sequence_ids(config.columns.sequence_id), config.validation.holdout_fraction, config.validation.seed
    )
    prefix_len = prefixes.shape[1]
    seqs = [s for s in _event_arrays(prepared, config, val_ids) if len(s) >= prefix_len + horizon]
    chosen = {p.tobytes() for p in prefixes.astype(seqs[0].dtype)}
    others = [s[prefix_len : prefix_len + horizon] for s in seqs if s[:prefix_len].tobytes() not in chosen]
    if len(seqs) - len(others) != len(prefixes):
        raise SystemExit(f"matched {len(seqs) - len(others)} of {len(prefixes)} prefixes; rollouts and data disagree")
    return np.stack(others)


def jsd_scores(truth, sample):
    out = {f"lag{k}_pair_jsd": lag_pair_jsd(truth, sample, k) for k in LAGS}
    out["run_length_jsd"] = run_length_jsd(truth, sample)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tags", default=",".join(TAGS))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--draws", type=int, default=20, help="random size-matched subsets averaged per generator")
    args = parser.parse_args(argv)
    gen_dir = ROOT / "results" / "generation"
    runs = {t: np.load(gen_dir / t / "rollouts.npz") for t in args.tags.split(",")}
    first = next(iter(runs.values()))
    prefixes, truth = first["prefixes"], first["truth"]
    for tag, z in runs.items():
        if not (np.array_equal(z["prefixes"], prefixes) and np.array_equal(z["truth"], truth)):
            raise SystemExit(f"{tag} used different prefixes; score it separately")
    n_classes = int(max(prefixes.max(), truth.max(), *(z["generated"].max() for z in runs.values()))) + 1
    others = held_out_continuations(prefixes, truth.shape[1])
    rng = np.random.default_rng(args.seed)

    result = {
        "settings": {"n_prefixes": len(prefixes), "prefix_len": prefixes.shape[1], "horizon": truth.shape[1],
                     "floor_sequences": len(others), "lags": list(LAGS), "affinity_window": 64,
                     "draws": args.draws},
        # Floor: real continuations of other sequences, scored like a generator.
        "real_vs_real_floor": jsd_scores(truth, others),
        # Target for the affinity gain (no conditioning at all gives 0 by construction).
        "real_same_prefix": prefix_affinity_gain(prefixes, truth, n_classes),
        "generators": {},
    }
    for tag, z in runs.items():
        gen = z["generated"]
        flat = gen.reshape(-1, gen.shape[-1])
        # JSD is size-biased, so score as many generated rows as the floor has, and
        # average over draws: one draw of 488 of 2,000 rows moves a JSD by ~0.002.
        size = min(len(others), len(flat))
        draws = [jsd_scores(truth, flat[rng.choice(len(flat), size=size, replace=False)]) for _ in range(args.draws)]
        scores = {k: float(np.mean([d[k] for d in draws])) for k in draws[0]}
        scores.update({k + "_sd": float(np.std([d[k] for d in draws], ddof=1)) for k in draws[0]})
        result["generators"][tag] = {**scores, **prefix_affinity_gain(prefixes, gen, n_classes)}

    (gen_dir / "structure.json").write_text(json.dumps(result, indent=2))
    (gen_dir / "structure.md").write_text(to_markdown(result))
    plot(result, ROOT / "results" / "figures" / "generation_structure.png")
    print(to_markdown(result))


def _gain_keys(r):
    return [k for k in r["real_same_prefix"] if not k.endswith("_se")]


def to_markdown(r) -> str:
    keys = [f"lag{k}_pair_jsd" for k in LAGS] + ["run_length_jsd"]
    gains = _gain_keys(r)
    cell = lambda d, k: f"{d[k]:.4f} ± {d[k + '_se']:.4f}"  # noqa: E731
    lines = [
        "# Longer-range structure of generated continuations",
        "",
        "Generated by `scripts/generation_structure.py` from the saved rollouts "
        f"({r['settings']['n_prefixes']} holdout prefixes of {r['settings']['prefix_len']} rows, "
        f"{r['settings']['horizon']} steps). JSD in bits, lower is better; the floor scores "
        f"{r['settings']['floor_sequences']} real continuations of other holdout sequences the same way.",
        "",
        "| generator | " + " | ".join(keys) + " |",
        "|---" * (len(keys) + 1) + "|",
        "| real vs real (floor) | " + " | ".join(f"{r['real_vs_real_floor'][k]:.4f}" for k in keys) + " |",
    ]
    for tag, s in r["generators"].items():
        lines.append(f"| {tag} | " + " | ".join(f"{s[k]:.4f} ± {s[k + '_sd']:.4f}" for k in keys) + " |")
    lines += [
        "",
        f"Generator JSDs are means over {r['settings']['draws']} random size-matched subsets (± their standard "
        "deviation, i.e. the noise of one subset).",
        "",
        "Prefix-affinity gain (± standard error over prefixes): affinity (1 − total-variation distance "
        f"between the event shares of a prefix's last {r['settings']['affinity_window']} rows and of a "
        "10-step block) to the continuation's own prefix minus its mean affinity to the other prefixes. "
        "0 = the block no longer reflects which system it continues; real continuations give the target.",
        "",
        "| continuation | " + " | ".join(g.replace("affinity_gain_", "") for g in gains) + " |",
        "|---" * (len(gains) + 1) + "|",
        "| real (target) | " + " | ".join(cell(r["real_same_prefix"], g) for g in gains) + " |",
    ]
    for tag, s in r["generators"].items():
        lines.append(f"| {tag} | " + " | ".join(cell(s, g) for g in gains) + " |")
    return "\n".join(lines) + "\n"


def plot(r, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.4))
    lag_keys = [f"lag{k}_pair_jsd" for k in LAGS]
    a.plot(LAGS, [r["real_vs_real_floor"][k] for k in lag_keys], "k--", marker="o", label="real vs real (floor)")
    for tag, s in r["generators"].items():
        a.errorbar(LAGS, [s[k] for k in lag_keys], yerr=[s[k + "_sd"] for k in lag_keys], marker="o", capsize=2,
                   label=tag)
    a.set(xscale="log", xlabel="lag k (steps)", ylabel="JSD of (event t, event t+k) pairs, bits",
          title="Co-occurrence of events k steps apart")
    a.set_xticks(list(LAGS))
    a.set_xticklabels([str(k) for k in LAGS])
    a.grid(alpha=0.3)
    a.legend(fontsize=7)
    gains = _gain_keys(r)
    x = np.arange(len(gains))
    series = [("real (target)", r["real_same_prefix"], dict(color="k", marker="s", lw=2))]
    series += [(t, s, dict(marker="o")) for t, s in r["generators"].items()]
    for i, (label, d, style) in enumerate(series):
        off = (i - len(series) / 2) * 0.03
        b.errorbar(x + off, [d[g] for g in gains], yerr=[1.96 * d[g + "_se"] for g in gains], label=label,
                   capsize=2, **style)
    b.axhline(0, color="grey", lw=0.8)
    b.set(xticks=x, xticklabels=["steps 1–10", "steps 11–20", "steps 21–30"],
          ylabel="affinity gain (own − other prefixes)", title="Does a continuation still reflect its own system?")
    b.grid(alpha=0.3)
    b.legend(fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    main()
