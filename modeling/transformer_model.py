"""Causal (decoder-style) Transformer over the last W events (deep model 2).

Pre-LayerNorm blocks with multi-head self-attention and a GELU MLP. The
attention mask is causal (position i sees positions <= i) and hides padded
slots, so every hidden state is a function of the past only; the state at
the cutoff row predicts the next event. Order comes from rotary position
embeddings (RoPE, `rope: true`) applied to queries and keys, so attention
scores depend on relative distance — the same idea used in modern LLMs.
With `rope: false` the model only sees order through the causal mask and
the time-gap input (a useful ablation).
"""

import torch
import torch.nn.functional as F
from torch import nn

from modeling.torch_base import TorchSequenceModel
from modeling.torch_layers import StepEncoder, apply_rope, rope_tables


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.n_heads, self.dropout = n_heads, dropout
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x, attn_mask, rope):
        B, W, D = x.shape
        q, k, v = self.qkv(x).view(B, W, 3, self.n_heads, D // self.n_heads).permute(2, 0, 3, 1, 4)
        if rope is not None:
            q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0
        )
        return self.out(y.transpose(1, 2).reshape(B, W, D))


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_mult: int, dropout: float):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, ff_mult * d_model), nn.GELU(), nn.Linear(ff_mult * d_model, d_model)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x, attn_mask, rope):
        x = x + self.drop(self.attn(self.ln1(x), attn_mask, rope))
        return x + self.drop(self.mlp(self.ln2(x)))


class TransformerNet(nn.Module):
    def __init__(self, meta, n_classes: int, p: dict):
        super().__init__()
        d_model, n_heads, dropout = int(p["d_model"]), int(p["n_heads"]), float(p["dropout"])
        self.head_dim, self.rope_base = d_model // n_heads, float(p["rope_base"])
        self.use_rope = bool(p["rope"])
        self.encoder = StepEncoder(
            meta, d_model, int(p["event_dim"]), int(p["cat_dim"]), dropout, bool(p.get("event_only", False))
        )
        self.blocks = nn.ModuleList(
            Block(d_model, n_heads, int(p["ff_mult"]), dropout) for _ in range(int(p["n_layers"]))
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    @staticmethod
    def attention_mask(mask: torch.Tensor) -> torch.Tensor:
        """(B, 1, W, W) bool, True = may attend: causal, real keys, plus self.

        Allowing self-attention keeps padded query rows from being all-masked
        (which would give NaNs); padded rows never feed real positions.
        """
        W = mask.shape[1]
        causal = torch.ones(W, W, dtype=torch.bool, device=mask.device).tril()
        eye = torch.eye(W, dtype=torch.bool, device=mask.device)
        return ((causal[None] & mask[:, None, :]) | eye[None])[:, None]

    def encode(self, batch) -> torch.Tensor:
        """Hidden state of every position, (B, W, d_model)."""
        x = self.encoder(batch)
        attn_mask = self.attention_mask(batch["mask"])
        rope = rope_tables(x.shape[1], self.head_dim, self.rope_base, x.device) if self.use_rope else None
        for block in self.blocks:
            x = block(x, attn_mask, rope)
        return self.norm(x)

    def forward(self, batch):
        return self.head(self.encode(batch)[:, -1])


class TransformerModel(TorchSequenceModel):
    DEFAULTS = {
        "d_model": 128,
        "n_heads": 4,
        "n_layers": 3,
        "ff_mult": 4,
        "event_dim": 32,
        "cat_dim": 8,
        "dropout": 0.1,
        "rope": True,
        "rope_base": 10000.0,
    }

    def build_network(self, meta) -> nn.Module:
        p = {**self.DEFAULTS, **self.params}
        d_model, n_heads = int(p["d_model"]), int(p["n_heads"])
        if d_model % n_heads or (d_model // n_heads) % 2:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads} into an even head size")
        return TransformerNet(meta, self.n_classes, p)
