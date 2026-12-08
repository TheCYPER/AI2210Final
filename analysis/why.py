"""Why do the models score as they do? Probes of saved holdout models.

Every probe reads a model saved by `--mode train` (outputs/models/holdout_<tag>.joblib)
and the holdout validation samples it was scored on, and trains nothing:

  context_curve      log loss when the model may read only the last k rows of its
                     window (older rows are masked as padding). How much history it uses.
  saliency_by_lag    |gradient x input| of log p(true class) at each window position,
                     normalised per sample. Which rows the prediction depends on.
  attention_by_lag   Transformer only: attention of the cutoff row to every earlier
                     row, per layer. Where it reads from.
  markov_orders      order-k Markov tables (k = 1..4) on the same split: how much of
                     the signal sits in the last few event ids alone.
  lgbm_importance    LightGBM gain summed per feature group, and the top features.

Deep-model probes import torch, LightGBM probes import lightgbm: on macOS the two
cannot share a process, so scripts/why_analysis.py runs one family per call.
"""

import logging
import re
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from configs.config import Config
from data_loading import holdout_split
from training.pipeline import PreparedData, eval_samples, fit_on_sequences, prepare_train
from utils.metrics import log_loss

logger = logging.getLogger("analysis.why")

DEFAULT_LAGS = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)


def holdout_data(groups: Sequence[str]) -> Tuple[Config, PreparedData, np.ndarray, object]:
    """Config, prepared frame, training ids and validation samples of the grouped holdout split."""
    cfg = Config().with_feature_groups(tuple(groups))
    prepared = prepare_train(cfg)
    train_ids, val_ids = holdout_split(
        prepared.sequence_ids(cfg.columns.sequence_id), cfg.validation.holdout_fraction, cfg.validation.seed
    )
    return cfg, prepared, train_ids, eval_samples(prepared, cfg, val_ids)


def subsample(n: int, size: int, seed: int = 0) -> np.ndarray:
    if size >= n:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, size=size, replace=False))


# --------------------------------------------------------------------- deep models


def truncated_batch(seq, idx: np.ndarray, window: int, keep: int) -> Dict[str, np.ndarray]:
    """The model's usual window, with every row older than the last `keep` masked as padding."""
    batch = seq.batch(idx, window)
    cut = window - keep
    if cut > 0:
        for key in ("events", "cats", "pos", "nums", "log_dt"):
            batch[key][:, :cut] = 0
        batch["num_missing"][:, :cut] = False
        batch["mask"][:, :cut] = False
    return batch


def _probas(model, batches) -> np.ndarray:
    import torch

    net = model.net_
    net.eval()
    parts = []
    with torch.no_grad():
        for batch in batches:
            logits = net(model._to_tensors(batch, model.device_))
            parts.append(torch.softmax(logits.float(), dim=-1).cpu().numpy().astype(np.float64))
    return np.concatenate(parts)


def resampled_batch(seq, idx: np.ndarray, window: int, keep: int, donor: np.ndarray) -> Dict[str, np.ndarray]:
    """The model's usual window, with every row older than the last `keep` taken from another cutoff.

    Masking old rows (truncated_batch) also tells the model it is at the start of a
    sequence, which changes its prediction for that reason alone. Here the old rows
    stay real rows, but from a different validation cutoff (`donor`, aligned with
    `idx`), so only their information about this cutoff is removed.
    """
    batch = seq.batch(idx, window)
    cut = window - keep
    if cut > 0:
        other = seq.batch(donor, window)
        for key, value in batch.items():
            if key != "y" and getattr(value, "ndim", 0) >= 2 and value.shape[1] == window:
                value[:, :cut] = other[key][:, :cut]
    return batch


def context_curve(
    model,
    seq,
    idx: np.ndarray,
    lags: Sequence[int] = DEFAULT_LAGS,
    batch_size: int = 2048,
    mode: str = "mask",
    seed: int = 0,
) -> List[Dict]:
    """Log loss and accuracy when only the last k rows carry this cutoff's history.

    mode "mask": older rows are padding (truncated_batch); "resample": older rows come
    from a random other cutoff (resampled_batch). k = the full window is the model as trained.
    """
    if mode not in ("mask", "resample"):
        raise ValueError(f"unknown mode {mode!r}")
    window, y = model.window, seq.y[idx]
    donor = np.random.default_rng(seed).permutation(idx)

    def batches(k):
        for s in range(0, len(idx), batch_size):
            if mode == "mask":
                yield truncated_batch(seq, idx[s : s + batch_size], window, k)
            else:
                yield resampled_batch(seq, idx[s : s + batch_size], window, k, donor[s : s + batch_size])

    rows = []
    for k in sorted({min(int(k), window) for k in lags} | {window}):
        proba = _probas(model, batches(k))
        rows.append({"rows_visible": k, "log_loss": log_loss(y, proba), "accuracy": float((proba.argmax(1) == y).mean())})
        logger.info("context (%s) %3d rows: log loss %.4f", mode, k, rows[-1]["log_loss"])
    return rows


def saliency_by_lag(model, seq, idx: np.ndarray, batch_size: int = 512) -> Dict[str, List[float]]:
    """Mean share of |grad x input| (encoder output, summed over features) at each lag; lag 0 = cutoff row.

    The gradient is of log p(true next event). The encoder output is taken before any
    position vectors are added, so the share measures how much the *content* of a row
    moves the prediction. `grad_norm` is the mean L2 norm of the gradient alone.
    """
    import torch
    import torch.nn.functional as F

    net = model.net_
    net.eval()
    store = {}

    def keep(_module, _inputs, output):
        output.retain_grad()
        store["x"] = output

    hook = net.encoder.register_forward_hook(keep)
    share_sum, grad_sum, n = None, None, 0
    try:
        for start in range(0, len(idx), batch_size):
            batch = seq.batch(idx[start : start + batch_size], model.window)
            tensors = model._to_tensors(batch, model.device_)
            y = torch.from_numpy(batch["y"]).to(model.device_)
            net.zero_grad(set_to_none=True)
            logp = F.log_softmax(net(tensors).float(), dim=-1)
            logp.gather(1, y[:, None]).sum().backward()
            x = store["x"]
            attribution = (x.grad * x).abs().sum(-1).detach()  # (B, W)
            attribution = attribution / attribution.sum(1, keepdim=True).clamp_min(1e-12)
            gnorm = x.grad.norm(dim=-1).detach()
            share_sum = attribution.sum(0) if share_sum is None else share_sum + attribution.sum(0)
            grad_sum = gnorm.sum(0) if grad_sum is None else grad_sum + gnorm.sum(0)
            n += len(y)
    finally:
        hook.remove()
    # Window index -1 is the cutoff row: flip so that list index = rows back.
    share = (share_sum / n).flip(0).cpu().numpy()
    grad = (grad_sum / n).flip(0).cpu().numpy()
    return {"share": share.tolist(), "grad_norm": grad.tolist(), "n_samples": int(n)}


def attention_by_lag(model, seq, idx: np.ndarray, batch_size: int = 1024) -> Dict[str, List]:
    """Transformer: attention weights of the cutoff row's query over rows back, per layer (mean over heads)."""
    import torch

    from modeling.torch_layers import apply_rope

    net = model.net_
    net.eval()
    captured: List[Tuple[int, tuple]] = []
    hooks = [
        block.attn.register_forward_hook(lambda m, inputs, out, layer=layer: captured.append((layer, inputs)))
        for layer, block in enumerate(net.blocks)
    ]
    sums = [None] * len(net.blocks)
    n = 0
    try:
        with torch.no_grad():
            for start in range(0, len(idx), batch_size):
                captured.clear()
                batch = seq.batch(idx[start : start + batch_size], model.window)
                net(model._to_tensors(batch, model.device_))
                for layer, (x, attn_mask, rope) in captured:
                    m = net.blocks[layer].attn
                    B, W, D = x.shape
                    q, k, _ = m.qkv(x).view(B, W, 3, m.n_heads, D // m.n_heads).permute(2, 0, 3, 1, 4)
                    if rope is not None:
                        q, k = apply_rope(q, *rope), apply_rope(k, *rope)
                    scores = (q[:, :, -1:] @ k.transpose(-1, -2)).squeeze(2) / (D // m.n_heads) ** 0.5  # (B, H, W)
                    if attn_mask.dtype == torch.bool:
                        scores = scores.masked_fill(~attn_mask[:, :, -1], float("-inf"))
                    else:
                        scores = scores + attn_mask[:, :, -1]
                    weights = torch.softmax(scores, dim=-1).sum(0)  # (H, W)
                    sums[layer] = weights if sums[layer] is None else sums[layer] + weights
                n += len(batch["events"])
    finally:
        for hook in hooks:
            hook.remove()
    per_layer = [(s / n).flip(-1).cpu().numpy() for s in sums]  # (H, rows back)
    lags = np.arange(per_layer[0].shape[-1])
    return {
        "mean_over_heads": [p.mean(0).tolist() for p in per_layer],
        "per_head": [p.tolist() for p in per_layer],
        "mean_lag_per_head": [(p * lags).sum(-1).tolist() for p in per_layer],
        "n_samples": int(n),
    }


# --------------------------------------------------------------------- data


def rows_since_last(
    frame: pd.DataFrame,
    seq_col: str,
    event_col: str,
    prefix_range: Tuple[int, int],
    windows: Sequence[int] = (16, 32, 48, 64),
) -> Dict[str, Dict[str, float]]:
    """How many rows back the latest occurrence of each event type lies, at evaluated cutoffs.

    A cutoff is a row with a next row whose prefix length (rows up to and including it)
    lies in `prefix_range`. For each event type: median and 75th/90th percentile of the
    distance (rows; 0 = the cutoff row itself; None if the type had not occurred by
    then in that share of cutoffs), the share of cutoffs whose window of the
    last w rows contains it, and the share where it never occurred. `frame` must be sorted
    by sequence and row order. This is what the time_since features compute (in time, over
    the whole prefix), and what a model reading a w-row window can see.
    """
    lo, hi = prefix_range
    pos = frame.groupby(seq_col, sort=False).cumcount().to_numpy()
    length = frame.groupby(seq_col, sort=False)[seq_col].transform("size").to_numpy()
    cutoff = (pos + 1 >= lo) & (pos + 1 <= hi) & (pos < length - 1)
    row = pd.Series(pos, index=frame.index, dtype=float)
    out: Dict[str, Dict[str, float]] = {}
    for event in sorted(frame[event_col].unique()):
        last = row.where(frame[event_col] == event).groupby(frame[seq_col], sort=False).ffill().to_numpy()
        dist = (pos - last)[cutoff]
        never = np.isnan(dist)
        filled = np.where(never, np.inf, dist)
        def q(level: float):  # None: the type had not occurred yet at that quantile
            value = float(np.quantile(filled, level, method="nearest"))
            return None if np.isinf(value) else value

        out[str(event)] = {
            "median": q(0.5),
            "p75": q(0.75),
            "p90": q(0.9),
            **{f"within_{w}": float((filled < w).mean()) for w in windows},
            "never": float(never.mean()),
        }
    return out


def lagged_mutual_information(
    frame: pd.DataFrame, seq_col: str, event_col: str, prefix_range: Tuple[int, int], max_lag: int = 64
) -> List[Dict[str, float]]:
    """Mutual information (nats) between the next event and the event k rows before it.

    Targets are the next events at evaluated cutoffs (prefix length in `prefix_range`);
    k = 1 is the cutoff row. Plug-in estimate from the joint counts; with 14 classes and
    ~10^6 pairs its upward bias is below 1e-4 nats. `frame` must be sorted by sequence
    and row order.
    """
    lo, hi = prefix_range
    codes, classes = pd.factorize(frame[event_col])
    n_cls = len(classes)
    starts = np.flatnonzero(np.r_[True, frame[seq_col].to_numpy()[1:] != frame[seq_col].to_numpy()[:-1]])
    bounds = np.r_[starts, len(frame)]
    targets = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        cut = np.arange(lo - 1, min(hi, b - a - 1))  # cutoff rows (0-based) with a next row
        targets.append(a + cut + 1)
    target = np.concatenate(targets)
    first = np.repeat(bounds[:-1], [len(t) for t in targets])
    rows = []
    for k in range(1, max_lag + 1):
        ok = target - k >= first
        joint = np.zeros((n_cls, n_cls))
        np.add.at(joint, (codes[target[ok]], codes[target[ok] - k]), 1)
        joint /= joint.sum()
        outer = joint.sum(1, keepdims=True) @ joint.sum(0, keepdims=True)
        nz = joint > 0
        rows.append({"lag": k, "mutual_information": float((joint[nz] * np.log(joint[nz] / outer[nz])).sum())})
    return rows


# --------------------------------------------------------------------- classical


def markov_orders(cfg: Config, prepared: PreparedData, train_ids, val, orders: Sequence[int] = (1, 2, 3, 4)) -> List[Dict]:
    """Holdout log loss of order-k transition tables: what the last k event ids alone are worth."""
    rows = []
    for order in orders:
        for alpha in (0.1, 1.0):
            run_cfg = cfg.with_model("markov", {"order": int(order), "alpha": alpha})
            fitted = fit_on_sequences(run_cfg, prepared, train_ids)
            proba = fitted.predict_proba(val)
            rows.append({"order": int(order), "alpha": alpha, "log_loss": log_loss(val.y, proba)})
            logger.info("markov order %d alpha %.1f: %.4f", order, alpha, rows[-1]["log_loss"])
    return rows


def feature_group(name: str) -> str:
    """The FEATURE_GROUPS entry a LightGBM column comes from (by its name).

    The preprocessing ColumnTransformer prefixes names with "numeric__" or
    "categorical__"; the prefix is dropped first.
    """
    name = name.split("__", 1)[1] if name.startswith(("numeric__", "categorical__")) else name
    if name.startswith("event_lag_"):
        return "lags"
    if name == "dt" or name.startswith("dt_"):
        return "time_gaps"
    if name.startswith("frac_w"):
        return "window_counts" if name.startswith("frac_w20_") else "multi_window_counts"
    if name.startswith("since_"):
        return "time_since"
    if name.endswith("_roll_mean") or name.endswith("_dev"):
        return "sensor_rolling"
    return "current"


def lgbm_importance(fitted, top: int = 20) -> Dict[str, object]:
    model = fitted.model
    gain = model.booster_.feature_importance(importance_type="gain", iteration=model.best_iteration_)
    total = float(gain.sum()) or 1.0
    groups: Dict[str, float] = {}
    for name, g in zip(model.feature_names_, gain):
        groups[feature_group(name)] = groups.get(feature_group(name), 0.0) + float(g) / total
    windows: Dict[str, float] = {}
    for name, g in zip(model.feature_names_, gain):
        m = re.search(r"frac_w(\d+)_", name)
        if m:
            windows[f"w{m.group(1)}"] = windows.get(f"w{m.group(1)}", 0.0) + float(g) / total
    order = np.argsort(-gain)[:top]
    return {
        "gain_share_by_group": dict(sorted(groups.items(), key=lambda kv: -kv[1])),
        "gain_share_by_count_window": dict(sorted(windows.items(), key=lambda kv: int(kv[0][1:]))),
        "top_features": {model.feature_names_[i]: float(gain[i]) / total for i in order},
    }
