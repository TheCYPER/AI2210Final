"""
Model factory — the single point for model selection.

To add a new model:
  1. Create modeling/my_model.py with MyModel(BaseModel) — or
     MyNet(TorchSequenceModel) for a deep sequence model
  2. Register it below: light models in MODEL_REGISTRY directly, models with
     heavy dependencies in LAZY_MODELS ("module:Class", required package)
  3. Add default params to configs/config.py ModelConfig.params
     (and optionally a tuning search space)

Lazy models are imported only when selected. Besides keeping the classical
path free of torch, this keeps LightGBM and PyTorch out of the same process:
on macOS they load two different OpenMP runtimes, and a process that runs
both crashes or deadlocks. Combine their predictions through saved files
(e.g. outputs/oof/*.npz), never by fitting both in one run.
"""

import importlib
import importlib.util
from typing import Dict, Optional, Tuple, Type, Union

from configs.config import Config
from modeling.base_model import BaseModel
from modeling.logreg_model import LogRegModel
from modeling.markov_model import MarkovModel
from modeling.prior_model import PriorModel, UniformModel

# name -> ("module:Class", package that must be installed)
LAZY_MODELS: Dict[str, Tuple[str, str]] = {
    "lgbm": ("modeling.lgbm_model:LGBMModel", "lightgbm"),
    "gru": ("modeling.gru_model:GRUModel", "torch"),
    "lstm": ("modeling.lstm_model:LSTMModel", "torch"),
    "transformer": ("modeling.transformer_model:TransformerModel", "torch"),
}

MODEL_REGISTRY: Dict[str, Union[Type[BaseModel], str]] = {
    "uniform": UniformModel,
    "prior": PriorModel,
    "markov": MarkovModel,
    "logreg": LogRegModel,
    # find_spec checks installation without importing (no OpenMP runtime loaded).
    **{name: path for name, (path, package) in LAZY_MODELS.items() if importlib.util.find_spec(package)},
}


def model_class(model_type: str) -> Type[BaseModel]:
    if model_type not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{model_type}'. Available: {', '.join(sorted(MODEL_REGISTRY))}")
    entry = MODEL_REGISTRY[model_type]
    if isinstance(entry, str):
        module_name, class_name = entry.split(":")
        return getattr(importlib.import_module(module_name), class_name)
    return entry


def model_factory(config: Config, n_classes: int, model_type: Optional[str] = None) -> BaseModel:
    """Instantiate the configured (or explicitly named) model."""
    name = model_type or config.models.model_type
    return model_class(name)(params=config.model_params(name), n_classes=n_classes, training=config.training)


__all__ = ["BaseModel", "LAZY_MODELS", "MODEL_REGISTRY", "model_class", "model_factory"]
