"""
Shared PyTorch training loop for sequence models.

A concrete deep model only implements `build_network(meta)`, returning an
nn.Module whose forward takes the batch dict from `SequenceInput.batch`
(as tensors) and returns logits of shape (batch, n_classes). This base class
owns batching, AdamW, gradient clipping, early stopping on validation log
loss, device placement and seeding. `lr_schedule` (TrainingConfig, or per
model in its params) can lower the learning rate during training: `cosine`
follows half a cosine over `max_epochs`, `plateau` halves it when the
stopping-set loss has not improved for two epochs. The default `constant`
keeps one rate for the whole run.

Batch tensors seen by `forward` (B = batch, W = params["window"]):
  events (B, W) int64      vocab id + 1, 0 = padding (use padding_idx=0)
  cats (B, W, n_cat) int64 category id + 2, 0 = padding, 1 = unseen
  nums (B, W, n_num) float32, standardised, NaN -> 0
  num_missing (B, W, n_num) bool  -> cast with .float() before concatenating
  log_dt (B, W) float32    log1p gap to the previous event
  pos (B, W) int64         1-based position of the row in its sequence, 0 = padding
  mask (B, W) bool         True = real event; nn.MultiheadAttention's
                           key_padding_mask expects the inverse (~mask)
The last position (index -1) is always the cutoff row.

Models built with `params["event_only"] = True` must ignore everything but
`events` and `mask`; they can then drive autoregressive generation through
`next_event_proba`, which builds the same left-padded event windows.
"""

import copy
import logging
from abc import abstractmethod
from typing import Any, Dict, Iterable, List

import numpy as np

from modeling.base_model import BaseModel
from utils.io import set_seed
from utils.metrics import log_loss

logger = logging.getLogger("modeling.torch_base")


LR_SCHEDULES = ("constant", "cosine", "plateau")


def build_lr_scheduler(optimizer, name: str, max_epochs: int):
    """Scheduler stepped once per epoch (`plateau` with the stopping-set loss), or None for `constant`."""
    import torch

    if name == "constant":
        return None
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=1)
    raise ValueError(f"Unknown lr_schedule '{name}'; choose one of {LR_SCHEDULES}")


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

    TENSOR_KEYS = ("events", "cats", "nums", "num_missing", "log_dt", "pos", "mask")

    @abstractmethod
    def build_network(self, meta):
        """Return an nn.Module: forward(batch_dict) -> logits (B, n_classes)."""

    def _hp(self, name: str) -> Any:
        """Model params override the shared TrainingConfig defaults."""
        return self.params.get(name, getattr(self.training, name))

    @property
    def window(self) -> int:
        return int(self.params.get("window", 64))

    @classmethod
    def can_generate(cls, params: Dict[str, Any]) -> bool:
        return bool(params.get("event_only", False))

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
        self.meta_ = train.meta
        optimizer = torch.optim.AdamW(
            net.parameters(), lr=float(self._hp("lr")), weight_decay=float(self._hp("weight_decay"))
        )
        schedule = str(self._hp("lr_schedule"))
        scheduler = build_lr_scheduler(optimizer, schedule, int(self._hp("max_epochs")))
        if schedule == "plateau" and val is None:
            raise ValueError("lr_schedule 'plateau' follows the stopping-set loss, so it needs an early-stopping set")
        self.net_, self.device_ = net, device
        rng = np.random.default_rng(seed)
        if val is None:
            logger.warning("No early-stopping set: training all %d epochs", int(self._hp("max_epochs")))
        best, best_state, bad_epochs, history = np.inf, None, 0, []
        for epoch in range(int(self._hp("max_epochs"))):
            # The rate this epoch trains with is logged only under a schedule: default runs keep their file shape.
            rate = {} if scheduler is None else {"lr": float(optimizer.param_groups[0]["lr"])}
            train_loss = self._train_epoch(net, optimizer, train, rng, device)
            if not np.isfinite(train_loss):
                raise RuntimeError(f"Training diverged at epoch {epoch + 1} (loss={train_loss}); lower lr")
            if val is None:  # None (not NaN) keeps the saved run JSON strict
                history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_log_loss": None, **rate})
                logger.info("epoch %d train_loss=%.4f", epoch + 1, train_loss)
                if scheduler is not None:
                    scheduler.step()
                continue
            val_loss = log_loss(val.y, self._predict(val))
            history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_log_loss": val_loss, **rate})
            logger.info("epoch %d train_loss=%.4f val_log_loss=%.4f", epoch + 1, train_loss, val_loss)
            if schedule == "plateau":
                scheduler.step(val_loss)
            elif scheduler is not None:
                scheduler.step()
            if self.epoch_callback is not None:
                self.epoch_callback(epoch + 1, val_loss)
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

    def _predict_batches(self, batches: Iterable[Dict[str, np.ndarray]]) -> np.ndarray:
        import torch

        self.net_.eval()
        parts = []
        with torch.no_grad():
            for batch in batches:
                logits = self.net_(self._to_tensors(batch, self.device_))
                parts.append(torch.softmax(logits.float(), dim=-1).cpu().numpy().astype(np.float64))
        return np.concatenate(parts) if parts else np.zeros((0, self.n_classes))

    def _predict(self, data) -> np.ndarray:
        return self._predict_batches(self._iterate(data, np.arange(len(data)), int(self._hp("batch_size")) * 4))

    def _event_window_batch(self, history: np.ndarray) -> Dict[str, np.ndarray]:
        """Left-padded event-only window, identical to SequenceInput.batch for events/mask."""
        n, length = history.shape
        W, meta = self.window, self.meta_
        take = min(length, W)
        events = np.zeros((n, W), dtype=np.int64)
        events[:, W - take :] = history[:, length - take :] + 1
        n_cat = len(meta.cat_cardinalities)
        return {
            "events": events,
            "mask": events > 0,
            "cats": np.zeros((n, W, n_cat), dtype=np.int64),
            "nums": np.zeros((n, W, meta.n_numeric), dtype=np.float32),
            "num_missing": np.zeros((n, W, meta.n_numeric), dtype=bool),
            "log_dt": np.zeros((n, W), dtype=np.float32),
            "pos": np.zeros((n, W), dtype=np.int64),
        }

    def next_event_proba(self, history: np.ndarray) -> np.ndarray:
        self._check_fitted()
        if not self.can_generate(self.params):
            raise NotImplementedError(
                f"{type(self).__name__} uses side columns a rollout cannot produce; train with event_only=true"
            )
        history = np.asarray(history, dtype=np.int64)
        if history.ndim != 2 or history.shape[1] == 0:
            raise ValueError(f"history must be a non-empty (n, T) array, got shape {history.shape}")
        if history.size and (history.min() < 0 or history.max() >= self.meta_.n_events - 1):
            raise ValueError(f"history holds ids outside 0..{self.meta_.n_events - 2} (vocab ids, not +1 shifted)")
        chunk = int(self._hp("batch_size")) * 4
        return self._predict_batches(
            self._event_window_batch(history[i : i + chunk]) for i in range(0, len(history), chunk)
        )

    def report(self) -> Dict[str, Any]:
        self._check_fitted()
        scores = [h["val_log_loss"] for h in self.history_]
        has_val = bool(scores) and all(s is not None for s in scores)
        best = int(np.argmin(scores)) if has_val else len(self.history_) - 1
        return {
            "epochs_run": len(self.history_),
            "best_epoch": best + 1,
            "best_stop_log_loss": round(float(scores[best]), 4) if has_val else None,
            "n_parameters": int(sum(p.numel() for p in self.net_.parameters())),
            "history": self.history_,
        }

    def predict_proba(self, data) -> np.ndarray:
        self._check_fitted()
        return self._predict(data)

    def __getstate__(self) -> Dict[str, Any]:
        """Pickle (joblib.dump) a CPU copy so artefacts load on any machine."""
        state = self.__dict__.copy()
        state["epoch_callback"] = None  # a live callback (e.g. an Optuna trial) is not part of the model
        if state.get("net_") is not None:
            import torch

            state["net_"] = copy.deepcopy(self.net_).to("cpu")
            state["device_"] = torch.device("cpu")
        return state
