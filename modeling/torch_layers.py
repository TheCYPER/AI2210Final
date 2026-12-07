"""Building blocks shared by the deep sequence models.

StepEncoder turns every position of a window (event + side columns) into a
d_model vector; GRU, LSTM and Transformer differ only in how they mix positions.
AttentionReadout is an optional way for the recurrent models to summarise a window.
The position helpers give the Transformer its sense of order: rotary embeddings
over the row index (RoPE, the default) or over elapsed time, positions added to
the input (sinusoidal), and a distance penalty on the attention scores (ALiBi).

Optional encoder inputs, all off by default so the default networks are unchanged:
  time_encoding: "fourier"  sines/cosines (doubling frequencies) of the log gap to the previous
                            row; the log time from the row to the cutoff row, plain and as sines/cosines
  use_position: true        how many rows of its sequence a row has behind it
  sensor_delta: true        change of every numeric column since the previous row
"""

import math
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
        time_encoding=str(p.get("time_encoding", "log")),
        use_position=bool(p.get("use_position", False)),
        sensor_delta=bool(p.get("sensor_delta", False)),
    )


TIME_ENCODINGS = ("log", "fourier")
# How the Transformer learns the order of the rows (modeling/transformer_model.py).
POSITIONS = ("rope", "none", "learned", "sinusoidal", "alibi", "time_rope", "rope_time", "rope_learned")
TIME_POSITIONS = ("time_rope", "rope_time")
# A recurrent model reads the rows in order anyway; `learned` also tells it how far each row is from the cutoff.
RECURRENT_POSITIONS = ("none", "learned")


def rows_back_embedding(p: dict, d_model: int) -> Optional[nn.Embedding]:
    """`position: learned` for a recurrent model: one trained vector per row, counted back from the cutoff."""
    position = str(p.get("position") or "none")
    if position not in RECURRENT_POSITIONS:
        raise ValueError(f"Unknown position '{position}' for a recurrent model; choose one of {RECURRENT_POSITIONS}")
    return nn.Embedding(int(p.get("window", 64)), d_model) if position == "learned" else None


def add_rows_back(x: torch.Tensor, emb: Optional[nn.Embedding], mask: torch.Tensor) -> torch.Tensor:
    """Add the position vectors to the row encodings (B, W, d); padded slots stay as they were."""
    if emb is None:
        return x
    back = torch.arange(x.shape[1] - 1, -1, -1, device=x.device).clamp(max=emb.num_embeddings - 1)
    return x + emb(back) * mask.unsqueeze(-1)
POSITION_SCALE = 5.0  # log1p of a 150-row prefix is about 5: keeps the position input near [0, 1]


def fourier_features(x: torch.Tensor, n_freqs: int) -> torch.Tensor:
    """sin and cos of x at n_freqs doubling frequencies, the slowest with period 4 -> (..., 2 * n_freqs)."""
    freqs = (math.pi / 2) * 2.0 ** torch.arange(n_freqs, device=x.device, dtype=x.dtype)
    angles = x.unsqueeze(-1) * freqs
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


def elapsed_time(log_dt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Time of every row since the window began, (B, W); padded slots stay at 0."""
    return (torch.expm1(log_dt) * mask).cumsum(dim=1)


def log_time_to_cutoff(log_dt: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """log1p of the time from each row to the cutoff row (the last one), (B, W); 0 on padding.

    Summed from the cutoff backwards (the gaps of the rows after this one), so
    the result does not lose precision when timestamps are large.
    """
    later_gaps = torch.roll(torch.expm1(log_dt) * mask, -1, dims=1)
    later_gaps[:, -1] = 0.0  # nothing comes after the cutoff row (roll wrapped the first gap here)
    age = later_gaps.flip(1).cumsum(dim=1).flip(1)
    return torch.log1p(age) * mask


def sensor_deltas(nums: torch.Tensor, missing: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Change of each numeric column since the previous row, (B, W, n_num).

    0 where there is no honest difference: on padding, on the first real row of
    a window, and when the reading or the one before it is missing.
    """
    previous = torch.roll(nums, 1, dims=1)
    known = mask.unsqueeze(-1) & ~missing
    both_known = known & torch.roll(known, 1, dims=1)
    both_known[:, 0] = False  # roll wraps the last row around to the front
    return (nums - previous) * both_known


class StepEncoder(nn.Module):
    """Embed each window position -> (B, W, d_model).

    Inputs per position: event embedding and a real/padding flag; unless
    `event_only`, also one embedding per categorical column, the standardised
    numeric columns, their missing flags and log1p of the time gap.
    `event_only` models see nothing a rollout cannot produce, so they can
    generate event sequences autoregressively.

    `use_categoricals`, `use_sensors` and `use_time_gap` switch single input
    groups off for ablations (ignored when `event_only`). `time_encoding`,
    `use_position` and `sensor_delta` add inputs (module docstring); they are
    side information too, so `event_only` models ignore them.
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
        time_encoding: str = "log",
        use_position: bool = False,
        sensor_delta: bool = False,
        time_freqs: int = 6,
    ):
        super().__init__()
        if time_encoding not in TIME_ENCODINGS:
            raise ValueError(f"Unknown time_encoding '{time_encoding}'; choose one of {TIME_ENCODINGS}")
        if time_encoding == "fourier" and not use_time_gap and not event_only:
            raise ValueError("time_encoding 'fourier' encodes the time gaps: it cannot be combined with use_time_gap=false")
        self.event_only = event_only
        self.use_cats = use_categoricals and not event_only
        self.use_nums = use_sensors and not event_only
        self.use_dt = use_time_gap and not event_only
        self.fourier_time = self.use_dt and time_encoding == "fourier"
        self.use_pos = use_position and not event_only
        self.use_delta = sensor_delta and self.use_nums
        self.time_freqs = time_freqs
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
        if self.fourier_time:  # sines/cosines of the log gap; the log time to the cutoff and its sines/cosines
            in_dim += 4 * time_freqs + 1
        if self.use_pos:
            in_dim += 1
        if self.use_delta:
            in_dim += meta.n_numeric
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
        if self.fourier_time:
            age = log_time_to_cutoff(batch["log_dt"], mask)
            parts += [
                fourier_features(batch["log_dt"], self.time_freqs),
                age.unsqueeze(-1),
                fourier_features(age, self.time_freqs),
            ]
        if self.use_pos:
            parts.append((torch.log1p(batch["pos"].float()) / POSITION_SCALE).unsqueeze(-1))
        if self.use_delta:
            parts.append(sensor_deltas(batch["nums"], batch["num_missing"], mask))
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


def rope_tables_at(
    positions: torch.Tensor, head_dim: int, base: float, index_pairs: bool = False
) -> Tuple[torch.Tensor, torch.Tensor]:
    """cos/sin tables of shape (B, 1, W, head_dim) for rotary embeddings at real-valued positions (B, W).

    Used with elapsed time as the position, so a score depends on how much time
    separates two rows. With `index_pairs`, every second frequency pair rotates
    by the row index instead, so the model keeps the exact row distance as well.
    """
    if head_dim % 2:
        raise ValueError(f"RoPE needs an even head dimension, got {head_dim}")
    inv_freq = base ** (-torch.arange(0, head_dim, 2, device=positions.device, dtype=torch.float32) / head_dim)
    angles = positions.float().unsqueeze(-1) * inv_freq  # (B, W, head_dim / 2)
    if index_pairs:
        index = torch.arange(positions.shape[1], device=positions.device, dtype=torch.float32)
        by_index = (index[:, None] * inv_freq[None, :]).expand_as(angles)
        use_index = (torch.arange(inv_freq.shape[0], device=positions.device) % 2 == 1).expand_as(angles)
        angles = torch.where(use_index, by_index, angles)
    angles = torch.cat([angles, angles], dim=-1).unsqueeze(1)
    return angles.cos(), angles.sin()


def sinusoidal_positions(steps: torch.Tensor, d_model: int, base: float = 10000.0) -> torch.Tensor:
    """Fixed sin/cos position vectors (len(steps), d_model), as in the original Transformer."""
    if d_model % 2:
        raise ValueError(f"Sinusoidal positions need an even d_model, got {d_model}")
    inv_freq = base ** (-torch.arange(0, d_model, 2, device=steps.device, dtype=torch.float32) / d_model)
    angles = steps.float()[:, None] * inv_freq[None, :]
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


def alibi_bias(length: int, n_heads: int, device) -> torch.Tensor:
    """(n_heads, length, length) penalty added to attention scores: -slope_h * (rows back).

    Head h (1..H) uses slope 2^(-8h/H) as in ALiBi, so some heads look only at
    the last few rows and others far back. Entries for future rows are 0; the
    causal mask removes them anyway.
    """
    slopes = 2.0 ** (-8.0 * torch.arange(1, n_heads + 1, device=device, dtype=torch.float32) / n_heads)
    index = torch.arange(length, device=device, dtype=torch.float32)
    rows_back = (index[:, None] - index[None, :]).clamp(min=0)
    return -slopes[:, None, None] * rows_back[None]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate (B, H, W, D) queries/keys so q_m . k_n depends only on m - n."""
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + rotated * sin
