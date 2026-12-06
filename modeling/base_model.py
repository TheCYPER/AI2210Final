"""Abstract base class shared by every model."""

from abc import ABC, abstractmethod
from typing import Any, Callable, ClassVar, Dict, Optional

import numpy as np

from configs.config import TrainingConfig


def expand_proba(proba: np.ndarray, classes: np.ndarray, n_classes: int) -> np.ndarray:
    """Place columns for `classes` into a full (n, n_classes) matrix.

    Needed when a fold happens to miss a rare class during training.
    """
    full = np.zeros((proba.shape[0], n_classes), dtype=np.float64)
    full[:, np.asarray(classes, dtype=np.int64)] = proba
    return full


class BaseModel(ABC):
    """
    Consistent interface for all models.

    Class attributes tell the pipeline how to drive the model:
      input_kind          which representation it consumes ("tabular" / "sequence")
      uses_validation     whether fit() needs a validation split (early stopping)
      supports_generation whether next_event_proba() works on event-only histories
                          (models whose answer depends on params override
                          `can_generate` instead)

    To add a model: subclass BaseModel (or TorchSequenceModel), implement
    fit / predict_proba, register it in modeling/__init__.py MODEL_REGISTRY,
    and add default params to configs/config.py ModelConfig.params.
    """

    input_kind: ClassVar[str] = "tabular"
    uses_validation: ClassVar[bool] = False
    supports_generation: ClassVar[bool] = False

    def __init__(
        self,
        params: Dict[str, Any],
        n_classes: int,
        training: Optional[TrainingConfig] = None,
    ):
        if n_classes < 2:
            raise ValueError(f"n_classes must be >= 2, got {n_classes}")
        self.params = dict(params)
        self.n_classes = n_classes
        self.training = training or TrainingConfig()
        self.is_fitted_ = False
        # Iterative models call this after every epoch with (epoch, early-stopping-set log loss).
        # It may raise to abort the fit; the tuner uses it to prune a trial between epochs.
        self.epoch_callback: Optional[Callable[[int, float], None]] = None

    @abstractmethod
    def fit(self, train, val=None) -> "BaseModel":
        """Train on a representation output; `val` is optional."""

    @abstractmethod
    def predict_proba(self, data) -> np.ndarray:
        """Return an (n_samples, n_classes) matrix whose rows sum to 1."""

    @classmethod
    def can_generate(cls, params: Dict[str, Any]) -> bool:
        """Whether a model built with `params` can drive `--mode generate`."""
        return cls.supports_generation

    def report(self) -> Dict[str, Any]:
        """Model-specific facts worth saving with a run (best epoch, importances, ...)."""
        return {}

    def next_event_proba(self, history: np.ndarray) -> np.ndarray:
        """Next-event distribution from event-only histories.

        `history` is an (n, T) int array of vocab ids 0..C-1, most recent
        event last. Only generative (event-only) models implement this.
        """
        raise NotImplementedError(f"{type(self).__name__} cannot generate event sequences")

    def _check_fitted(self) -> None:
        if not self.is_fitted_:
            raise RuntimeError(f"{type(self).__name__} must be fitted before predicting")
