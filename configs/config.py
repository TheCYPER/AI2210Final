"""
Centralized configuration for the EventFlow pipeline.

All paths, column definitions, sample construction, features, model
hyperparameters, tuning spaces and generation settings live here. Change a
value in this file (or override it from the CLI) and the whole pipeline
follows — no other module hard-codes these choices.

Configs are frozen dataclasses: use `Config.with_model(...)` /
`dataclasses.replace(...)` to derive a modified copy instead of mutating.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Optional, Tuple

SENSOR_COLUMNS: Tuple[str, ...] = (
    "load_reading",
    "temperature_reading",
    "temp_probe_b",
    "vibration_reading",
    "vibration_probe_b",
    "pressure_reading",
    "power_draw",
    "coolant_flow",
    "control_signal",
    "ambient_index",
    "efficiency_estimate",
    "acoustic_level",
    "telemetry_ch_1",
    "telemetry_ch_2",
    "telemetry_ch_3",
    "telemetry_ch_4",
)


@dataclass(frozen=True)
class PathConfig:
    """File locations. Data CSVs are not committed (see README)."""

    train_csv: str = "data/eventflow_train.csv"
    test_csv: str = "data/eventflow_test.csv"
    test_labels_csv: str = "data/eventflow_test_labels.csv"
    output_dir: str = "outputs"

    @property
    def models_dir(self) -> str:
        return f"{self.output_dir}/models"

    @property
    def metrics_dir(self) -> str:
        return f"{self.output_dir}/metrics"

    @property
    def predictions_dir(self) -> str:
        return f"{self.output_dir}/predictions"

    @property
    def logs_dir(self) -> str:
        return f"{self.output_dir}/logs"

    @property
    def eda_dir(self) -> str:
        return f"{self.output_dir}/eda"

    @property
    def generation_dir(self) -> str:
        return f"{self.output_dir}/generation"

    @property
    def analysis_dir(self) -> str:
        return f"{self.output_dir}/analysis"

    def all_output_dirs(self) -> Tuple[str, ...]:
        return (
            self.output_dir,
            self.models_dir,
            self.metrics_dir,
            self.predictions_dir,
            self.logs_dir,
            self.eda_dir,
            self.generation_dir,
            self.analysis_dir,
        )


@dataclass(frozen=True)
class ColumnConfig:
    """Raw column roles. `categorical`/`numeric` mirror the course template."""

    sequence_id: str = "sequence_id"
    event_index: str = "event_index"
    timestamp: str = "timestamp"
    event: str = "event_type"
    test_label: str = "next_event"
    categorical: Tuple[str, ...] = (
        "event_type",
        "subsystem",
        "shift_code",
        "operator_group",
        "device_family",
        "firmware_channel",
    )
    numeric: Tuple[str, ...] = ("severity",) + SENSOR_COLUMNS
    # Columns removed from every representation (fill after EDA, e.g. redundant ones).
    drop: Tuple[str, ...] = ()


@dataclass(frozen=True)
class SampleConfig:
    """How (history, next-event) samples are cut out of the sequences.

    A sample is a cutoff row t inside one sequence: rows 0..t are observed,
    the target is the event at row t+1. `prefix_len = t + 1`.
    """

    train_min_prefix_len: int = 1
    # None = every position; an int subsamples positions per training sequence.
    train_max_samples_per_seq: Optional[int] = None
    # Validation cutoffs mimic the test set: observed prefixes of 90–220 events.
    eval_prefix_len_range: Tuple[int, int] = (90, 220)
    eval_max_samples_per_seq: Optional[int] = None
    seed: int = 2210


@dataclass(frozen=True)
class ValidationConfig:
    """Local validation: splits are always grouped by sequence_id."""

    holdout_fraction: float = 0.2
    n_folds: int = 5
    seed: int = 2210


@dataclass(frozen=True)
class FeatureConfig:
    """Causal row-level feature groups (feature_engineering/row_features.py).

    Every group only looks at rows <= t inside the same sequence, so the
    features of a test prefix's last row equal those of the same row inside
    a full training sequence. "current" = the template baseline (current row).
    """

    groups: Tuple[str, ...] = ("current",)
    lag_k: int = 3
    window: int = 20


@dataclass(frozen=True)
class SequenceConfig:
    """Settings for the sequence representation used by temporal models.

    The window length is a model hyperparameter (`params["window"]`), so
    different models can look back different distances.
    """

    include_numeric: bool = True


@dataclass(frozen=True)
class TrainingConfig:
    """Shared settings for iterative (torch) models."""

    device: str = "auto"  # auto -> cuda > mps > cpu
    batch_size: int = 512
    max_epochs: int = 30
    patience: int = 5
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    # Models that early-stop hold out this fraction of their *training*
    # sequences as a stopping set, so the reported validation set is untouched.
    early_stopping_fraction: float = 0.1
    seed: int = 2210


def _default_model_params() -> Dict[str, Dict[str, Any]]:
    return {
        "uniform": {},
        "prior": {"smoothing": 1.0},
        "markov": {"order": 1, "alpha": 1.0},
        "logreg": {"C": 1.0, "max_iter": 400},
    }


@dataclass(frozen=True)
class ModelConfig:
    """Which model runs, and the hyperparameters of every registered model.

    To add a model: implement it in modeling/, register it in
    modeling/__init__.py, then add its default params here.
    """

    model_type: str = "logreg"
    params: Dict[str, Dict[str, Any]] = field(default_factory=_default_model_params)


def _default_search_spaces() -> Dict[str, Dict[str, Tuple[Any, ...]]]:
    # (kind, low, high) with kind in {"int", "float", "log_float"} or
    # ("categorical", [choices]).
    return {
        "logreg": {"C": ("log_float", 1e-3, 10.0)},
        "markov": {"order": ("int", 1, 4), "alpha": ("log_float", 1e-3, 10.0)},
        "prior": {"smoothing": ("log_float", 1e-2, 100.0)},
    }


@dataclass(frozen=True)
class TuningConfig:
    n_trials: int = 30
    timeout: Optional[int] = None
    use_cv: bool = False  # False = single grouped holdout (faster)
    search_spaces: Dict[str, Dict[str, Tuple[Any, ...]]] = field(
        default_factory=_default_search_spaces
    )


@dataclass(frozen=True)
class GenerationConfig:
    """Autoregressive rollout analysis (project section 4.4)."""

    model_type: str = "markov"
    prefix_len: int = 150
    horizon: int = 30
    n_prefixes: int = 200
    samples_per_prefix: int = 10
    temperature: float = 1.0
    top_k: Optional[int] = None
    ngram_orders: Tuple[int, ...] = (2, 3)
    nn_ngram: int = 4
    nn_reference_size: int = 2000
    seed: int = 2210


@dataclass(frozen=True)
class Config:
    """Top-level configuration aggregating all sub-configs."""

    paths: PathConfig = field(default_factory=PathConfig)
    columns: ColumnConfig = field(default_factory=ColumnConfig)
    samples: SampleConfig = field(default_factory=SampleConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    sequence: SequenceConfig = field(default_factory=SequenceConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    tuning: TuningConfig = field(default_factory=TuningConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)

    def model_params(self, model_type: Optional[str] = None) -> Dict[str, Any]:
        """Return a copy of a model's params (default: the active model)."""
        name = model_type or self.models.model_type
        if name not in self.models.params:
            known = ", ".join(sorted(self.models.params))
            raise ValueError(f"No params configured for model '{name}'. Known: {known}")
        return deepcopy(self.models.params[name])

    def with_model(
        self, model_type: str, overrides: Optional[Dict[str, Any]] = None
    ) -> "Config":
        """Derive a config that runs `model_type` with optional param overrides."""
        params = deepcopy(self.models.params)
        params[model_type] = {**params.get(model_type, {}), **(overrides or {})}
        return replace(self, models=replace(self.models, model_type=model_type, params=params))

    def with_feature_groups(self, groups: Tuple[str, ...]) -> "Config":
        return replace(self, features=replace(self.features, groups=tuple(groups)))
