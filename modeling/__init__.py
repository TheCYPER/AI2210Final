"""
Model factory — the single point for model selection.

To add a new model:
  1. Create modeling/my_model.py with MyModel(BaseModel) — or
     MyNet(TorchSequenceModel) for a deep sequence model
  2. Add "my_model": MyModel to MODEL_REGISTRY below
  3. Add default params to configs/config.py ModelConfig.params
     (and optionally a tuning search space)
"""

from typing import Dict, Optional, Type

from configs.config import Config
from modeling.base_model import BaseModel
from modeling.logreg_model import LogRegModel
from modeling.markov_model import MarkovModel
from modeling.prior_model import PriorModel, UniformModel

MODEL_REGISTRY: Dict[str, Type[BaseModel]] = {
    "uniform": UniformModel,
    "prior": PriorModel,
    "markov": MarkovModel,
    "logreg": LogRegModel,
}

# Deep models pull in torch; register them import-guarded so a missing
# dependency never breaks the classical pipeline, e.g.:
# try:
#     from modeling.gru_model import GRUModel
#     MODEL_REGISTRY["gru"] = GRUModel
# except ImportError:
#     pass


def model_class(model_type: str) -> Type[BaseModel]:
    if model_type not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{model_type}'. Available: {', '.join(sorted(MODEL_REGISTRY))}")
    return MODEL_REGISTRY[model_type]


def model_factory(config: Config, n_classes: int, model_type: Optional[str] = None) -> BaseModel:
    """Instantiate the configured (or explicitly named) model."""
    name = model_type or config.models.model_type
    return model_class(name)(params=config.model_params(name), n_classes=n_classes, training=config.training)


__all__ = ["BaseModel", "MODEL_REGISTRY", "model_class", "model_factory"]
