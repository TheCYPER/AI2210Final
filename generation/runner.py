"""
Generative event-sequence analysis (project section 4.4).

Fit an event-only model on the training split, roll out several sampled
continuations from real held-out prefixes, and compare them with the real
continuations. A "real vs reference" row (real held-out continuations scored
against real training windows) gives the noise floor for each diagnostic.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from configs.config import Config
from data_loading import holdout_split
from data_loading.samples import POS_COL
from generation.diagnostics import summarize
from generation.rollout import sample_continuations
from modeling import model_class
from training.pipeline import PreparedData, fit_on_sequences, prepare_train
from training.reporting import run_header, save_run
from utils.io import save_json

logger = logging.getLogger("generation.runner")


def _event_arrays(prepared: PreparedData, config: Config, sequence_ids) -> List[np.ndarray]:
    """Event-id array of every listed sequence, in frame order."""
    cols = config.columns
    frame = prepared.frame[prepared.frame[cols.sequence_id].isin(set(sequence_ids))]
    ids = prepared.vocab.encode(frame[cols.event].to_numpy())
    starts = np.flatnonzero(frame[POS_COL].to_numpy() == 0)
    return np.split(ids, starts[1:])


def _prefixes_and_truth(seqs: List[np.ndarray], prefix_len: int, horizon: int, n: int, rng):
    """Split long-enough held-out sequences into rollout prefixes and a disjoint
    set of other real continuations (same offset) used as the noise floor."""
    long_enough = [s for s in seqs if len(s) >= prefix_len + horizon]
    if len(long_enough) < 2:
        raise ValueError(f"Need >= 2 held-out sequences with >= {prefix_len + horizon} events")
    order = rng.permutation(len(long_enough))
    n_used = min(n, len(long_enough) - 1)
    chosen, others = order[:n_used], order[n_used:]
    prefixes = np.stack([long_enough[i][:prefix_len] for i in chosen])
    truth = np.stack([long_enough[i][prefix_len : prefix_len + horizon] for i in chosen])
    other_real = np.stack([long_enough[i][prefix_len : prefix_len + horizon] for i in others])
    return prefixes, truth, other_real


def _reference_windows(seqs: List[np.ndarray], horizon: int, size: int, rng) -> np.ndarray:
    windows = []
    for i in rng.integers(0, len(seqs), size=size):
        s = seqs[i]
        start = rng.integers(0, len(s) - horizon + 1)
        windows.append(s[start : start + horizon])
    return np.stack(windows)


def _examples(prepared: PreparedData, prefixes, truth, generated, k: int = 5) -> str:
    decode = prepared.vocab.decode
    lines = ["# Example rollouts", ""]
    for i in range(min(k, len(prefixes))):
        lines += [
            f"## Prefix {i} (last 8 observed events)",
            " → ".join(decode(prefixes[i][-8:])),
            "",
            "**Real:** " + " → ".join(decode(truth[i][:12])),
        ]
        for j in range(min(3, generated.shape[1])):
            lines.append(f"**Sample {j}:** " + " → ".join(decode(generated[i, j, :12])))
        lines.append("")
    return "\n".join(lines)


def run_generation(config: Config) -> Dict[str, Any]:
    gen = config.generation
    cfg = config.with_model(gen.model_type)
    if not model_class(gen.model_type).can_generate(cfg.model_params(gen.model_type)):
        raise ValueError(
            f"Model '{gen.model_type}' cannot generate; pick an event-only model "
            '(markov, or a deep model with --params \'{"event_only": true}\')'
        )
    rng = np.random.default_rng(gen.seed)
    prepared = prepare_train(cfg)
    train_ids, val_ids = holdout_split(
        prepared.sequence_ids(cfg.columns.sequence_id), cfg.validation.holdout_fraction, cfg.validation.seed
    )
    fitted = fit_on_sequences(cfg, prepared, train_ids)

    prefixes, truth, other_real = _prefixes_and_truth(
        _event_arrays(prepared, cfg, val_ids), gen.prefix_len, gen.horizon, gen.n_prefixes, rng
    )
    reference = _reference_windows(_event_arrays(prepared, cfg, train_ids), gen.horizon, gen.nn_reference_size, rng)
    generated = sample_continuations(
        fitted.model, prefixes, gen.samples_per_prefix, gen.horizon, rng, gen.temperature, gen.top_k
    )
    # Score generated and floor on the same number of rows (JSD is size-biased).
    jsd_rows = min(len(other_real), generated.shape[0] * generated.shape[1])
    kwargs = dict(
        n_classes=prepared.vocab.size, ngram_orders=gen.ngram_orders, nn_ngram=gen.nn_ngram,
        jsd_rows=jsd_rows, seed=gen.seed,
    )
    result = {
        **run_header(cfg, "generate"),
        "settings": {"prefix_len": gen.prefix_len, "horizon": gen.horizon, "n_prefixes": len(prefixes),
                     "samples_per_prefix": gen.samples_per_prefix, "temperature": gen.temperature, "top_k": gen.top_k,
                     "jsd_rows": jsd_rows},
        "generated_vs_real": summarize(truth, generated, reference, **kwargs),
        # Two independent sets of real continuations: the best a generator can hope for.
        # duplicate_rate is not meaningful here (one continuation per sequence).
        "real_vs_real_floor": summarize(truth, other_real[:jsd_rows, None, :], reference, **kwargs),
    }
    out_dir = Path(cfg.paths.generation_dir) / gen.model_type
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(result, str(out_dir / "diagnostics.json"))
    (out_dir / "examples.md").write_text(_examples(prepared, prefixes, truth, generated))
    np.savez_compressed(out_dir / "rollouts.npz", prefixes=prefixes, truth=truth, generated=generated)
    save_run(cfg, result)
    logger.info("Generation diagnostics: %s", result["generated_vs_real"])
    return result
