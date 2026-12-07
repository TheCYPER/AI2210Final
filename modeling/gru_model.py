"""GRU over the last W events before the cutoff (deep model 1).

Each position is embedded by StepEncoder (event, categorical columns,
sensors, missing flags, time gap); a stacked GRU reads the window left to
right and the hidden state at the cutoff row predicts the next event.
Windows are left-padded, so the final position is always a real event.
`readout: attn` lets the head also read a learned weighted mean of all
positions (modeling/torch_layers.py AttentionReadout); the default is `last`.
"""

from torch import nn

from modeling.torch_base import TorchSequenceModel
from modeling.torch_layers import add_rows_back, build_readout, rows_back_embedding, step_encoder_from_params


class GRUNet(nn.Module):
    def __init__(self, meta, n_classes: int, p: dict):
        super().__init__()
        d_model, hidden, layers = int(p["d_model"]), int(p["hidden"]), int(p["num_layers"])
        dropout = float(p["dropout"])
        self.encoder = step_encoder_from_params(meta, d_model, dropout, p)
        self.gru = nn.GRU(d_model, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        # `readout: last` (default) adds no weights, so the default network is built exactly as before.
        self.readout, width = build_readout(str(p.get("readout", "last")), hidden)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Dropout(dropout), nn.Linear(width, n_classes))
        # `position: learned` (created last, and only when asked for, so the default network is unchanged).
        self.pos_emb = rows_back_embedding(p, d_model)

    def forward(self, batch):
        out, _ = self.gru(add_rows_back(self.encoder(batch), self.pos_emb, batch["mask"]))
        return self.head(out[:, -1] if self.readout is None else self.readout(out, batch["mask"]))


class GRUModel(TorchSequenceModel):
    DEFAULTS = {"d_model": 128, "hidden": 128, "num_layers": 2, "event_dim": 32, "cat_dim": 8, "dropout": 0.1}

    def build_network(self, meta) -> nn.Module:
        return GRUNet(meta, self.n_classes, {**self.DEFAULTS, **self.params})
