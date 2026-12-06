"""LSTM over the last W events before the cutoff (recurrent control for the GRU).

Identical to `modeling/gru_model.py` except for the recurrent cell: the same
StepEncoder, window, sizes and output head, with `nn.LSTM` in place of
`nn.GRU`. An LSTM keeps a separate cell state next to its hidden state and
has four gate blocks where the GRU has three, so at equal sizes its recurrent
part holds 4/3 as many parameters. Comparing the two on the same split
therefore isolates one question: does the extra cell state help on this data?
"""

from torch import nn

from modeling.torch_base import TorchSequenceModel
from modeling.torch_layers import step_encoder_from_params


class LSTMNet(nn.Module):
    def __init__(self, meta, n_classes: int, p: dict):
        super().__init__()
        d_model, hidden, layers = int(p["d_model"]), int(p["hidden"]), int(p["num_layers"])
        dropout = float(p["dropout"])
        self.encoder = step_encoder_from_params(meta, d_model, dropout, p)
        self.lstm = nn.LSTM(d_model, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def forward(self, batch):
        out, _ = self.lstm(self.encoder(batch))  # (h_n, c_n) unused: the last output is h at the cutoff
        return self.head(out[:, -1])


class LSTMModel(TorchSequenceModel):
    DEFAULTS = {"d_model": 128, "hidden": 128, "num_layers": 2, "event_dim": 32, "cat_dim": 8, "dropout": 0.1}

    def build_network(self, meta) -> nn.Module:
        return LSTMNet(meta, self.n_classes, {**self.DEFAULTS, **self.params})
