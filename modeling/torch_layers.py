"""Building blocks shared by the deep sequence models.

StepEncoder turns every position of a window (event + side columns) into a
d_model vector; GRU, LSTM and Transformer differ only in how they mix positions.
AttentionReadout is an optional way for the recurrent models to summarise a window.
RoPE helpers implement rotary position embeddings for the Transformer.
"""

from typing import Dict, Optional, Tuple

import torch
from torch import nn


def step_encoder_from_params(meta, d_model: int, dropout: float, p: dict) -> "StepEncoder":
    """Build a StepEncoder from a model's params dict (shared by GRU/LSTM/Transformer)."""
    return StepEncoder(
        meta,
        d_model,
        int(p["event_dim"]),
        int(p["cat_dim"]),
        dropout,
        bool(p.get("event_only", False)),
        use_categoricals=bool(p.get("use_categoricals", True)),
        use_sensors=bool(p.get("use_sensors", True)),
        use_time_gap=bool(p.get("use_time_gap", True)),
    )


class StepEncoder(nn.Module):
    """Embed each window position -> (B, W, d_model).

    Inputs per position: event embedding and a real/padding flag; unless
    `event_only`, also one embedding per categorical column, the standardised
    numeric columns, their missing flags and log1p of the time gap.
    `event_only` models see nothing a rollout cannot produce, so they can
    generate event sequences autoregressively.

    `use_categoricals`, `use_sensors` and `use_time_gap` switch single input
    groups off for ablations (ignored when `event_only`).
    """

    def __init__(
        self,
        meta,
        d_model: int,
        event_dim: int,
        cat_dim: int,
        dropout: float,
        event_only: bool,
        use_categoricals: bool = True,
        use_sensors: bool = True,
        use_time_gap: bool = True,
    ):
        super().__init__()
        self.event_only = event_only
        self.use_cats = use_categoricals and not event_only
        self.use_nums = use_sensors and not event_only
        self.use_dt = use_time_gap and not event_only
        self.event_emb = nn.Embedding(meta.n_events, event_dim, padding_idx=0)
        in_dim = event_dim + 1
        if self.use_cats:
            self.cat_embs = nn.ModuleList(
                nn.Embedding(card, cat_dim, padding_idx=0) for card in meta.cat_cardinalities
            )
            in_dim += cat_dim * len(meta.cat_cardinalities)
        if self.use_nums:
            in_dim += 2 * meta.n_numeric
        if self.use_dt:
            in_dim += 1
        self.proj = nn.Sequential(nn.Linear(in_dim, d_model), nn.GELU(), nn.Dropout(dropout))

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        mask = batch["mask"]
        parts = [self.event_emb(batch["events"]), mask.float().unsqueeze(-1)]
        if self.use_cats:
            cats = batch["cats"]
            parts += [emb(cats[..., i]) for i, emb in enumerate(self.cat_embs)]
        if self.use_nums:
            parts += [batch["nums"], batch["num_missing"].float()]
        if self.use_dt:
            parts.append(batch["log_dt"].unsqueeze(-1))
        x = torch.cat(parts, dim=-1) * mask.unsqueeze(-1)  # padded slots carry no content
        return self.proj(x)


READOUTS = ("last", "attn")


class AttentionReadout(nn.Module):
    """Summarise the outputs of all W positions next to the last one -> (B, 2 * dim).

    With the plain `last` readout a recurrent model must carry everything it
    wants to use through its state, step by step. Here one learned scoring
    vector weighs every real position (padding gets weight 0) and the weighted
    mean of the outputs is appended to the last output, so the head can also
    read any earlier position directly.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Linear(dim, 1)

    def forward(self, out: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = self.score(out).squeeze(-1).masked_fill(~mask, float("-inf"))  # the last position is always real
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1)
        pooled = (torch.where(mask.unsqueeze(-1), out, torch.zeros_like(out)) * weights).sum(dim=1)
        return torch.cat([out[:, -1], pooled], dim=-1)


def build_readout(name: str, dim: int) -> Tuple[Optional[nn.Module], int]:
    """(module, width of its output) for a recurrent model; `last` needs no module and no weights."""
    if name == "last":
        return None, dim
    if name == "attn":
        return AttentionReadout(dim), 2 * dim
    raise ValueError(f"Unknown readout '{name}'; choose one of {READOUTS}")


def rope_tables(length: int, head_dim: int, base: float, device) -> Tuple[torch.Tensor, torch.Tensor]:
    """cos/sin tables of shape (length, head_dim) for rotary embeddings.

    Pair i of the head dimension rotates by angle pos * base^(-2i/head_dim).
    """
    if head_dim % 2:
        raise ValueError(f"RoPE needs an even head dimension, got {head_dim}")
    inv_freq = base ** (-torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    angles = torch.arange(length, device=device, dtype=torch.float32)[:, None] * inv_freq[None, :]
    angles = torch.cat([angles, angles], dim=-1)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate (B, H, W, D) queries/keys so q_m . k_n depends only on m - n."""
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + rotated * sin
