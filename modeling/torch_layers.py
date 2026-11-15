"""Building blocks shared by the deep sequence models.

StepEncoder turns every position of a window (event + side columns) into a
d_model vector; GRU and Transformer differ only in how they mix positions.
RoPE helpers implement rotary position embeddings for the Transformer.
"""

from typing import Dict, Tuple

import torch
from torch import nn


class StepEncoder(nn.Module):
    """Embed each window position -> (B, W, d_model).

    Inputs per position: event embedding and a real/padding flag; unless
    `event_only`, also one embedding per categorical column, the standardised
    numeric columns, their missing flags and log1p of the time gap.
    `event_only` models see nothing a rollout cannot produce, so they can
    generate event sequences autoregressively.
    """

    def __init__(self, meta, d_model: int, event_dim: int, cat_dim: int, dropout: float, event_only: bool):
        super().__init__()
        self.event_only = event_only
        self.event_emb = nn.Embedding(meta.n_events, event_dim, padding_idx=0)
        in_dim = event_dim + 1
        if not event_only:
            self.cat_embs = nn.ModuleList(
                nn.Embedding(card, cat_dim, padding_idx=0) for card in meta.cat_cardinalities
            )
            in_dim += cat_dim * len(meta.cat_cardinalities) + 2 * meta.n_numeric + 1
        self.proj = nn.Sequential(nn.Linear(in_dim, d_model), nn.GELU(), nn.Dropout(dropout))

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        mask = batch["mask"]
        parts = [self.event_emb(batch["events"]), mask.float().unsqueeze(-1)]
        if not self.event_only:
            cats = batch["cats"]
            parts += [emb(cats[..., i]) for i, emb in enumerate(self.cat_embs)]
            parts += [batch["nums"], batch["num_missing"].float(), batch["log_dt"].unsqueeze(-1)]
        x = torch.cat(parts, dim=-1) * mask.unsqueeze(-1)  # padded slots carry no content
        return self.proj(x)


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
