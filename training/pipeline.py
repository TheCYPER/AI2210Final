"""
Shared building blocks for every run mode (holdout, CV, final test, tuning,
generation): prepare frames once, cut samples, then
model.input_kind -> representation -> fit on train samples -> predict.
"""

import logging
from dataclasses import dataclass
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd

from configs.config import Config
from data_loading import (
    EventVocab,
    SampleSet,
    annotate_positions,
    load_test,
    load_test_labels,
    load_train,
    make_last_row_samples,
    make_next_event_samples,
)
from feature_engineering import FeatureContext, FeatureSpec, build_row_features
from modeling import BaseModel, model_factory
from representations import RepresentationContext, build_representation
from utils.metrics import normalize_proba

logger = logging.getLogger("training.pipeline")


@dataclass(frozen=True)
class PreparedData:
    frame: pd.DataFrame  # sorted rows + positions + causal row features
    vocab: EventVocab
    spec: FeatureSpec

    def sequence_ids(self, seq_col: str = "sequence_id") -> np.ndarray:
        return self.frame[seq_col].unique()


@dataclass(frozen=True)
class FittedPipeline:
    representation: Any
    model: BaseModel

    def predict_proba(self, samples: SampleSet) -> np.ndarray:
        return normalize_proba(self.model.predict_proba(self.representation.transform(samples)))


def _featurize(raw: pd.DataFrame, config: Config, vocab: EventVocab):
    positioned = annotate_positions(raw, config.columns)
    ctx = FeatureContext(columns=config.columns, features=config.features, vocab=vocab)
    return build_row_features(positioned, ctx)


def prepare_train(config: Config) -> PreparedData:
    raw = load_train(config.paths, config.columns)
    vocab = EventVocab.from_events(raw[config.columns.event])
    frame, spec = _featurize(raw, config, vocab)
    logger.info("Feature groups %s -> %d numeric, %d categorical", config.features.groups, len(spec.numeric), len(spec.categorical))
    return PreparedData(frame=frame, vocab=vocab, spec=spec)


def prepare_test(config: Config, vocab: EventVocab) -> SampleSet:
    """Last observed row of every test prefix, labelled from the label file."""
    raw = load_test(config.paths, config.columns)
    frame, _ = _featurize(raw, config, vocab)
    labels = load_test_labels(config.paths, config.columns)
    return make_last_row_samples(frame, vocab, config.columns, labels)


def train_samples(prepared: PreparedData, config: Config, sequence_ids: Iterable) -> SampleSet:
    s = config.samples
    return make_next_event_samples(
        prepared.frame,
        prepared.vocab,
        config.columns,
        prefix_len_range=(s.train_min_prefix_len, None),
        max_per_sequence=s.train_max_samples_per_seq,
        sequence_ids=sequence_ids,
        seed=s.seed,
    )


def eval_samples(
    prepared: PreparedData, config: Config, sequence_ids: Iterable, max_per_sequence: Optional[int] = None
) -> SampleSet:
    """Test-like validation samples (prefix lengths in eval_prefix_len_range)."""
    s = config.samples
    return make_next_event_samples(
        prepared.frame,
        prepared.vocab,
        config.columns,
        prefix_len_range=s.eval_prefix_len_range,
        max_per_sequence=max_per_sequence if max_per_sequence is not None else s.eval_max_samples_per_seq,
        sequence_ids=sequence_ids,
        seed=s.seed,
    )


def fit_pipeline(
    config: Config,
    prepared: PreparedData,
    train: SampleSet,
    val: Optional[SampleSet] = None,
) -> FittedPipeline:
    """Fit representation + model on `train`; `val` only feeds early stopping."""
    model = model_factory(config, prepared.vocab.size)
    ctx = RepresentationContext(prepared.spec, config.columns, prepared.vocab, config.sequence)
    representation = build_representation(model.input_kind, ctx).fit(train)
    train_input = representation.transform(train)
    val_input = representation.transform(val) if (val is not None and model.uses_validation) else None
    logger.info(
        "Fitting %s on %d samples (%s input)", config.models.model_type, len(train), model.input_kind
    )
    model.fit(train_input, val_input)
    return FittedPipeline(representation=representation, model=model)
