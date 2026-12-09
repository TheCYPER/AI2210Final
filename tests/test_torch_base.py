"""The shared torch loop works with a tiny throwaway network."""

import pickle

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from configs.config import ColumnConfig, FeatureConfig, SequenceConfig, TrainingConfig  # noqa: E402
from data_loading import EventVocab, annotate_positions, holdout_split, make_next_event_samples  # noqa: E402
from feature_engineering import FeatureContext, build_row_features  # noqa: E402
from modeling.torch_base import TorchSequenceModel  # noqa: E402
from representations import RepresentationContext, build_representation  # noqa: E402
from utils.metrics import log_loss  # noqa: E402

COLS = ColumnConfig()


class _LastEventNet(torch.nn.Module):
    def __init__(self, n_events: int, n_classes: int):
        super().__init__()
        self.emb = torch.nn.Embedding(n_events, 16)
        self.out = torch.nn.Linear(16, n_classes)

    def forward(self, batch):
        return self.out(self.emb(batch["events"][:, -1]))


class _TinyModel(TorchSequenceModel):
    def build_network(self, meta):
        return _LastEventNet(meta.n_events, self.n_classes)


def test_torch_loop_learns_and_early_stops(events):
    vocab = EventVocab.from_events(events["event_type"])
    frame, spec = build_row_features(
        annotate_positions(events, COLS), FeatureContext(COLS, FeatureConfig(), vocab)
    )
    train_ids, val_ids = holdout_split(frame["sequence_id"].unique(), 0.25, seed=0)
    train = make_next_event_samples(frame, vocab, COLS, sequence_ids=train_ids)
    val = make_next_event_samples(frame, vocab, COLS, sequence_ids=val_ids)
    rep = build_representation("sequence", RepresentationContext(spec, COLS, vocab, SequenceConfig())).fit(train)
    training = TrainingConfig(device="cpu", batch_size=64, max_epochs=15, patience=3, lr=1e-2)
    model = _TinyModel({"window": 4}, vocab.size, training).fit(rep.transform(train), rep.transform(val))
    proba = model.predict_proba(rep.transform(val))
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    assert log_loss(val.y, proba) < np.log(vocab.size) - 0.5
    assert 1 <= len(model.history_) <= 15

    # Pickled models are CPU-bound and predict identically after reload.
    restored = pickle.loads(pickle.dumps(model))
    assert restored.device_.type == "cpu"
    assert np.allclose(restored.predict_proba(rep.transform(val)), proba, atol=1e-5)


def test_torch_loop_raises_on_divergence(events, monkeypatch):
    vocab = EventVocab.from_events(events["event_type"])
    frame, spec = build_row_features(annotate_positions(events, COLS), FeatureContext(COLS, FeatureConfig(), vocab))
    train = make_next_event_samples(frame, vocab, COLS)
    rep = build_representation("sequence", RepresentationContext(spec, COLS, vocab, SequenceConfig())).fit(train)
    monkeypatch.setattr(_TinyModel, "_train_epoch", lambda *args, **kwargs: float("nan"))
    training = TrainingConfig(device="cpu", batch_size=64, max_epochs=2)
    with pytest.raises(RuntimeError, match="diverged"):
        _TinyModel({"window": 4}, vocab.size, training).fit(rep.transform(train))


def test_epoch_callback_sees_every_epoch_and_can_abort_training(events):
    vocab = EventVocab.from_events(events["event_type"])
    frame, spec = build_row_features(annotate_positions(events, COLS), FeatureContext(COLS, FeatureConfig(), vocab))
    train_ids, val_ids = holdout_split(frame["sequence_id"].unique(), 0.25, seed=0)
    rep = build_representation("sequence", RepresentationContext(spec, COLS, vocab, SequenceConfig()))
    train_samples = make_next_event_samples(frame, vocab, COLS, sequence_ids=train_ids)
    train = rep.fit(train_samples).transform(train_samples)
    val = rep.transform(make_next_event_samples(frame, vocab, COLS, sequence_ids=val_ids))
    training = TrainingConfig(device="cpu", batch_size=64, max_epochs=4, patience=4, lr=1e-2)

    seen = []
    model = _TinyModel({"window": 4}, vocab.size, training)
    model.epoch_callback = lambda epoch, stop_loss: seen.append((epoch, stop_loss))
    model.fit(train, val)
    assert seen == [(h["epoch"], h["val_log_loss"]) for h in model.history_] and len(seen) == 4
    assert pickle.loads(pickle.dumps(model)).epoch_callback is None  # a saved model carries no live callback

    class Abort(Exception):
        pass

    def abort_at_second_epoch(epoch, stop_loss):
        if epoch == 2:
            raise Abort

    stopped = _TinyModel({"window": 4}, vocab.size, training)
    stopped.epoch_callback = abort_at_second_epoch
    with pytest.raises(Abort):
        stopped.fit(train, val)
