"""GRU over the last W events before the cutoff (deep model 1).

Each position is embedded by StepEncoder (event, categorical columns,
sensors, missing flags, time gap); a stacked GRU reads the window left to
right and the hidden state at the cutoff row predicts the next event.
Windows are left-padded, so the final position is always a real event.
"""

from torch import nn

from modeling.torch_base import TorchSequenceModel
from modeling.torch_layers import StepEncoder


class GRUNet(nn.Module):
    def __init__(self, meta, n_classes: int, p: dict):
        super().__init__()
        d_model, hidden, layers = int(p["d_model"]), int(p["hidden"]), int(p["num_layers"])
        dropout = float(p["dropout"])
        self.encoder = StepEncoder(
            meta, d_model, int(p["event_dim"]), int(p["cat_dim"]), dropout, bool(p.get("event_only", False))
        )
        self.gru = nn.GRU(d_model, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, batch):
        out, _ = self.gru(self.encoder(batch))
        return self.head(out[:, -1])


class GRUModel(TorchSequenceModel):
    DEFAULTS = {"d_model": 128, "hidden": 128, "num_layers": 2, "event_dim": 32, "cat_dim": 8, "dropout": 0.1}

    def build_network(self, meta) -> nn.Module:
        return GRUNet(meta, self.n_classes, {**self.DEFAULTS, **self.params})
