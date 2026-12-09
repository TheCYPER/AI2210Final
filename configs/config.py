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
    # Windows of the "multi_window_counts" group: class shares over a short and a long
    # stretch of history next to the 20 rows of "window_counts".
    count_windows: Tuple[int, ...] = (5, 10, 40)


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
    # constant | cosine (half a cosine over max_epochs) | plateau (halve after two epochs without improvement)
    lr_schedule: str = "constant"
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
        # LightGBM booster params + fit-loop keys (n_estimators, early_stopping_rounds, log_every).
        "lgbm": {
            "learning_rate": 0.05,
            "num_leaves": 63,
            "min_child_samples": 200,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l2": 1.0,
            "n_estimators": 3000,
            "early_stopping_rounds": 50,
            "log_every": 50,
        },
        # Deep models: any TrainingConfig field (lr, batch_size, max_epochs, ...)
        # can be overridden here per model. event_only=True -> can generate.
        "gru": {
            "window": 64,
            "d_model": 128,
            "hidden": 128,
            "num_layers": 2,
            "event_dim": 32,
            "cat_dim": 8,
            "dropout": 0.1,
            "event_only": False,
        },
        # Same sizes as the GRU on purpose: the pair differs only in the recurrent cell.
        "lstm": {
            "window": 64,
            "d_model": 128,
            "hidden": 128,
            "num_layers": 2,
            "event_dim": 32,
            "cat_dim": 8,
            "dropout": 0.1,
            "event_only": False,
        },
        "transformer": {
            "window": 64,
            "d_model": 128,
            "n_heads": 4,
            "n_layers": 3,
            "ff_mult": 4,
            "event_dim": 32,
            "cat_dim": 8,
            "dropout": 0.1,
            "rope": True,
            "rope_base": 10000.0,
            "event_only": False,
        },
    }


@dataclass(frozen=True)
class ModelConfig:
    """Which model runs, and the hyperparameters of every registered model.

    To add a model: implement it in modeling/, register it in
    modeling/__init__.py, then add its default params here.
    """

    model_type: str = "logreg"
    params: Dict[str, Dict[str, Any]] = field(default_factory=_default_model_params)


def _recurrent_search_space() -> Dict[str, Tuple[Any, ...]]:
    """Shared by GRU and LSTM, so the two are tuned over the same choices.

    The batch size is left out on purpose: it changes how much one epoch learns, and
    pruning compares trials epoch by epoch.
    """
    return {
        "hidden": ("categorical", [96, 128, 192, 256, 384]),
        "num_layers": ("int", 1, 3),
        "dropout": ("float", 0.0, 0.4),
        "lr": ("log_float", 3e-4, 3e-3),
        "weight_decay": ("log_float", 1e-5, 1e-2),
        "readout": ("categorical", ["last", "attn"]),
    }


def _default_search_spaces() -> Dict[str, Dict[str, Tuple[Any, ...]]]:
    # (kind, low, high) with kind in {"int", "float", "log_float"} or
    # ("categorical", [choices]).
    return {
        "logreg": {"C": ("log_float", 1e-3, 10.0)},
        "markov": {"order": ("int", 1, 4), "alpha": ("log_float", 1e-3, 10.0)},
        "prior": {"smoothing": ("log_float", 1e-2, 100.0)},
        "lgbm": {
            "learning_rate": ("log_float", 0.02, 0.2),
            "num_leaves": ("int", 15, 255),
            "min_child_samples": ("int", 20, 1000),
            "feature_fraction": ("float", 0.4, 1.0),
            "lambda_l2": ("log_float", 1e-3, 10.0),
        },
        # Deep models: the window stays at 64 (experiments.md rows 50-60: 128 and 220 rows gain
        # nothing and cost more), so the budget goes to capacity, regularisation and the optimiser.
        "gru": _recurrent_search_space(),
        "lstm": _recurrent_search_space(),
        "transformer": {
            "d_model": ("categorical", [96, 128, 192]),  # every size splits into 4 or 8 heads of even width
            "n_heads": ("categorical", [4, 8]),
            "n_layers": ("int", 2, 4),
            "ff_mult": ("categorical", [2, 4]),
            "dropout": ("float", 0.0, 0.3),
            "lr": ("log_float", 3e-4, 2e-3),
            "weight_decay": ("log_float", 1e-5, 1e-2),
        },
    }


TUNING_SAMPLERS: Tuple[str, ...] = ("tpe", "random", "gp")
TUNING_PRUNERS: Tuple[str, ...] = ("none", "median", "hyperband")


@dataclass(frozen=True)
class TuningConfig:
    n_trials: int = 30
    timeout: Optional[int] = None
    use_cv: bool = False  # False = single grouped holdout (faster)
    sampler: str = "tpe"  # tpe | random | gp  (hyperparameter_tuning/tuner.py)
    pruner: str = "median"  # none | median | hyperband
    # Steps every trial is granted before it can be pruned: epochs of a deep model on a
    # single split, folds with use_cv. Too few and pruning keeps whatever learns fastest
    # (a high learning rate), not what ends best.
    pruner_min_steps: int = 5
    name: Optional[str] = None  # results go to tune_<name>.json (default: the model name)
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
class EDAConfig:
    """Detailed data exploration (data_exploration/).

    It reads the training rows and the test *prefixes* only, never the test
    labels. Information estimates are plug-in conditional mutual information in
    nats, each reported next to a shuffled baseline.
    """

    position_bucket: int = 10  # rows per bucket of the position profile
    early_rows: int = 30  # "start of a log" in the early-vs-late transition comparison
    # How far back a single past event still helps; lags reaching before the first
    # row of the shortest evaluated prefix are skipped.
    lags: Tuple[int, ...] = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 80)
    seen_windows: Tuple[int, ...] = (4, 8, 16, 32, 64, 128)
    n_bins: int = 10  # quantile bins for continuous columns
    shuffle_reps: int = 3  # shuffled baselines averaged per information estimate
    spike_std: float = 6.0  # a reading further than this from its column mean is a spike
    autocorr_lags: Tuple[int, ...] = (1, 5, 20)
    # Per-sequence tendencies: class share in rows [a, b) vs rows >= b of the same log.
    half_split: Tuple[int, int] = (30, 110)
    half_min_rows: int = 30
    gap_bin_width: float = 0.25
    top_pairs: int = 12  # most correlated numeric column pairs kept in the report
    max_levels: int = 20  # category values listed per column (most common first)
    seed: int = 2210


@dataclass(frozen=True)
class EnsembleConfig:
    """Blend of saved prediction files (ensembling/).

    `models` are prediction-file names: holdout_<name>.npz from --mode train and
    test_<name>.csv from --mode evaluate. A name is the model type unless the
    run set `member_name` (CLI --tag), which lets several runs of one model
    type (other seeds, other windows) be blended.
    """

    models: Tuple[str, ...] = ("transformer", "gru", "lgbm")
    member_name: Optional[str] = None
    # Grouped folds over validation sequences for the cross-fitted blend score.
    n_folds: int = 5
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
    ensemble: EnsembleConfig = field(default_factory=EnsembleConfig)
    eda: EDAConfig = field(default_factory=EDAConfig)

    def prediction_name(self) -> str:
        """Name under which this run's prediction files are saved."""
        return self.ensemble.member_name or self.models.model_type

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

    def changed_feature_params(self) -> Dict[str, Any]:
        """Feature settings other than the groups, only where they differ from the defaults.

        Run files and prediction files record this instead of every setting, so the
        ones saved before these settings could be changed still describe a default run.
        """
        defaults = FeatureConfig()
        return {
            name: getattr(self.features, name)
            for name in ("lag_k", "window", "count_windows")
            if getattr(self.features, name) != getattr(defaults, name)
        }
