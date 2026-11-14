"""
Shared PyTorch training loop for sequence models.

A concrete deep model only implements `build_network(meta)`, returning an
nn.Module whose forward takes the batch dict from `SequenceInput.batch`
(as tensors) and returns logits of shape (batch, n_classes). This base class
owns batching, AdamW, gradient clipping, early stopping on validation log
loss, device placement and seeding.

Batch tensors seen by `forward` (B = batch, W = params["window"]):
  events (B, W) int64      vocab id + 1, 0 = padding (use padding_idx=0)
  cats (B, W, n_cat) int64 category id + 2, 0 = padding, 1 = unseen
  nums (B, W, n_num) float32, standardised, NaN -> 0
  num_missing (B, W, n_num) bool  -> cast with .float() before concatenating
  log_dt (B, W) float32    log1p gap to the previous event
  mask (B, W) bool         True = real event; nn.MultiheadAttention's
                           key_padding_mask expects the inverse (~mask)
The last position (index -1) is always the cutoff row.
"""

import copy
import logging
from abc import abstractmethod
from typing import Any, Dict, List

import numpy as np

from modeling.base_model import BaseModel
from utils.io import set_seed
from utils.metrics import log_loss

logger = logging.getLogger("modeling.torch_base")


def resolve_device(name: str):
    import torch

    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class TorchSequenceModel(BaseModel):
    input_kind = "sequence"
    uses_validation = True

    TENSOR_KEYS = ("events", "cats", "nums", "num_missing", "log_dt", "mask")

    @abstractmethod
    def build_network(self, meta):
        """Return an nn.Module: forward(batch_dict) -> logits (B, n_classes)."""

    def _hp(self, name: str) -> Any:
        """Model params override the shared TrainingConfig defaults."""
        return self.params.get(name, getattr(self.training, name))

    @property
    def window(self) -> int:
        return int(self.params.get("window", 64))

    def _to_tensors(self, batch: Dict[str, np.ndarray], device) -> Dict[str, Any]:
        import torch

        tensors = {}
        for key in self.TENSOR_KEYS:
            value = torch.from_numpy(np.ascontiguousarray(batch[key]))
            if value.dtype == torch.float64:
                value = value.float()
            tensors[key] = value.to(device)
        return tensors

    def _iterate(self, data, order: np.ndarray, batch_size: int):
        for start in range(0, len(order), batch_size):
            yield data.batch(order[start : start + batch_size], self.window)

    def _train_epoch(self, net, optimizer, data, rng, device) -> float:
        import torch
        import torch.nn.functional as F

        net.train()
        losses: List[float] = []
        for batch in self._iterate(data, rng.permutation(len(data)), int(self._hp("batch_size"))):
            logits = net(self._to_tensors(batch, device))
            loss = F.cross_entropy(logits, torch.from_numpy(batch["y"]).to(device))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), float(self._hp("grad_clip")))
            optimizer.step()
            losses.append(float(loss.item()))
        return float(np.mean(losses)) if losses else float("nan")

    def fit(self, train, val=None) -> "TorchSequenceModel":
        import torch

        if train.y is None:
            raise ValueError(f"{type(self).__name__}.fit needs labelled samples")
        seed = int(self._hp("seed"))
        set_seed(seed)
        device = resolve_device(str(self._hp("device")))
        net = self.build_network(train.meta).to(device)
        optimizer = torch.optim.AdamW(
            net.parameters(), lr=float(self._hp("lr")), weight_decay=float(self._hp("weight_decay"))
        )
        self.net_, self.device_ = net, device
        rng = np.random.default_rng(seed)
        if val is None:
            logger.warning("No early-stopping set: training all %d epochs", int(self._hp("max_epochs")))
        best, best_state, bad_epochs, history = np.inf, None, 0, []
        for epoch in range(int(self._hp("max_epochs"))):
            train_loss = self._train_epoch(net, optimizer, train, rng, device)
            if not np.isfinite(train_loss):
                raise RuntimeError(f"Training diverged at epoch {epoch + 1} (loss={train_loss}); lower lr")
            val_loss = log_loss(val.y, self._predict(val)) if val is not None else float("nan")
            history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_log_loss": val_loss})
            logger.info("epoch %d train_loss=%.4f val_log_loss=%.4f", epoch + 1, train_loss, val_loss)
            if val is None:
                continue
            if val_loss < best - 1e-4:
                best, best_state, bad_epochs = val_loss, copy.deepcopy(net.state_dict()), 0
            else:
                bad_epochs += 1
                if bad_epochs >= int(self._hp("patience")):
                    break
        if best_state is not None:
            net.load_state_dict(best_state)
        self.history_ = history
        self.is_fitted_ = True
        return self

    def _predict(self, data) -> np.ndarray:
        import torch

        self.net_.eval()
        parts = []
        with torch.no_grad():
            for batch in self._iterate(data, np.arange(len(data)), int(self._hp("batch_size")) * 4):
                logits = self.net_(self._to_tensors(batch, self.device_))
                parts.append(torch.softmax(logits.float(), dim=-1).cpu().numpy().astype(np.float64))
        return np.concatenate(parts) if parts else np.zeros((0, self.n_classes))

    def predict_proba(self, data) -> np.ndarray:
        self._check_fitted()
        return self._predict(data)

    def __getstate__(self) -> Dict[str, Any]:
        """Pickle (joblib.dump) a CPU copy so artefacts load on any machine."""
        state = self.__dict__.copy()
        if state.get("net_") is not None:
            import torch

            state["net_"] = copy.deepcopy(self.net_).to("cpu")
            state["device_"] = torch.device("cpu")
        return state
