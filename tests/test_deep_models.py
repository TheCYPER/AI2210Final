"""GRU, LSTM and causal Transformer: learning, causality, RoPE and event-only generation."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from configs.config import ColumnConfig, Config, FeatureConfig, SequenceConfig, TrainingConfig  # noqa: E402
from data_loading import EventVocab, annotate_positions, holdout_split, make_next_event_samples  # noqa: E402
from feature_engineering import FeatureContext, build_row_features  # noqa: E402
from generation.rollout import sample_continuations  # noqa: E402
from modeling import MODEL_REGISTRY, model_class  # noqa: E402
from modeling.gru_model import GRUModel  # noqa: E402
from modeling.lstm_model import LSTMModel  # noqa: E402
from modeling.torch_layers import apply_rope, rope_tables  # noqa: E402
from modeling.transformer_model import TransformerModel  # noqa: E402
from representations import RepresentationContext, build_representation  # noqa: E402
from utils.metrics import log_loss  # noqa: E402

COLS = ColumnConfig()
TRAINING = TrainingConfig(device="cpu", batch_size=64, max_epochs=12, patience=3, lr=3e-3)
SMALL = {"window": 8, "d_model": 32, "event_dim": 16, "cat_dim": 4, "dropout": 0.0}
GRU_PARAMS = {**SMALL, "hidden": 32, "num_layers": 1}
TRANSFORMER_PARAMS = {**SMALL, "n_heads": 4, "n_layers": 2}
MODELS = [(GRUModel, GRU_PARAMS), (LSTMModel, GRU_PARAMS), (TransformerModel, TRANSFORMER_PARAMS)]


@pytest.fixture
def seq_data(events):
    vocab = EventVocab.from_events(events["event_type"])
    frame, spec = build_row_features(annotate_positions(events, COLS), FeatureContext(COLS, FeatureConfig(), vocab))
    train_ids, val_ids = holdout_split(frame["sequence_id"].unique(), 0.25, seed=0)
    train = make_next_event_samples(frame, vocab, COLS, sequence_ids=train_ids)
    val = make_next_event_samples(frame, vocab, COLS, sequence_ids=val_ids)
    rep = build_representation("sequence", RepresentationContext(spec, COLS, vocab, SequenceConfig())).fit(train)
    return vocab, rep.transform(train), rep.transform(val), val


@pytest.mark.parametrize("cls,params", MODELS)
def test_deep_model_learns_structured_chain(seq_data, cls, params):
    vocab, train, val, _ = seq_data
    model = cls(params, vocab.size, TRAINING).fit(train, val)
    proba = model.predict_proba(val)
    assert proba.shape == (len(val), vocab.size)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    assert log_loss(val.y, proba) < np.log(vocab.size) - 0.5
    report = model.report()
    assert report["epochs_run"] == len(model.history_) and report["best_epoch"] >= 1


@pytest.mark.parametrize("cls,params", MODELS)
def test_event_only_generation_matches_predict_proba(seq_data, cls, params):
    vocab, train, val, val_samples = seq_data
    model = cls({**params, "event_only": True}, vocab.size, TRAINING).fit(train, val)
    assert cls.can_generate(model.params)
    window = params["window"]
    idx = np.flatnonzero(val_samples.prefix_lengths >= window + 3)[:16]
    full = val.batch(idx, window + 3)["events"] - 1  # longer history: only the last `window` events count
    assert np.allclose(model.next_event_proba(full), model.predict_proba(val)[idx], atol=1e-5)
    # Short histories are left-padded exactly like the sequence representation.
    short_idx = np.flatnonzero(val_samples.prefix_lengths == 3)[:4]
    short = val.batch(short_idx, 3)["events"] - 1
    assert np.allclose(model.next_event_proba(short), model.predict_proba(val)[short_idx], atol=1e-5)
    rollouts = sample_continuations(model, full[:2], 3, 5, np.random.default_rng(0))
    assert rollouts.shape == (2, 3, 5) and rollouts.min() >= 0 and rollouts.max() < vocab.size


@pytest.mark.parametrize("cls,params", MODELS)
def test_models_using_side_columns_refuse_generation(seq_data, cls, params):
    vocab, train, val, _ = seq_data
    assert not cls.can_generate(params)
    model = cls({**params}, vocab.size, TrainingConfig(device="cpu", max_epochs=1)).fit(train)
    with pytest.raises(NotImplementedError):
        model.next_event_proba(np.zeros((2, 5), dtype=np.int64))


def test_transformer_is_causal(seq_data):
    vocab, train, val, _ = seq_data
    model = TransformerModel(TRANSFORMER_PARAMS, vocab.size, TrainingConfig(device="cpu", max_epochs=1)).fit(train)
    batch = model._to_tensors(val.batch(np.arange(6), TRANSFORMER_PARAMS["window"]), model.device_)
    changed = {k: v.clone() for k, v in batch.items()}
    changed["events"][:, -1] = (changed["events"][:, -1] % vocab.size) + 1  # different real event at the cutoff
    changed["nums"][:, -1] += 5.0
    model.net_.eval()
    with torch.no_grad():
        before, after = model.net_.encode(batch), model.net_.encode(changed)
    assert torch.allclose(before[:, :-1], after[:, :-1], atol=1e-6)  # earlier positions never see the cutoff row
    assert not torch.allclose(before[:, -1], after[:, -1])


def test_transformer_output_ignores_amount_of_padding(seq_data):
    """Same short prefix, 5 vs 13 padded slots -> same logits.

    Holds only if real positions never attend to padded keys (RoPE makes the
    shifted positions irrelevant); removing the key-padding mask breaks it.
    """
    vocab, train, val, val_samples = seq_data
    model = TransformerModel(TRANSFORMER_PARAMS, vocab.size, TrainingConfig(device="cpu", max_epochs=1)).fit(train)
    idx = np.flatnonzero(val_samples.prefix_lengths == 3)[:4]
    model.net_.eval()
    with torch.no_grad():
        short = model.net_(model._to_tensors(val.batch(idx, 8), model.device_))
        long = model.net_(model._to_tensors(val.batch(idx, 16), model.device_))
    assert torch.allclose(short, long, atol=1e-5)


@pytest.mark.parametrize("cls,params", MODELS)
def test_fitted_deep_model_survives_joblib_round_trip(seq_data, tmp_path, cls, params):
    import joblib

    vocab, train, val, _ = seq_data
    model = cls(params, vocab.size, TrainingConfig(device="cpu", max_epochs=1)).fit(train)
    joblib.dump(model, tmp_path / "model.joblib")
    restored = joblib.load(tmp_path / "model.joblib")
    assert np.allclose(restored.predict_proba(val), model.predict_proba(val), atol=1e-6)
    assert restored.report()["best_stop_log_loss"] is None  # no stopping set -> JSON-safe None


def test_generation_rejects_out_of_range_history(seq_data):
    vocab, train, val, _ = seq_data
    model = GRUModel({**GRU_PARAMS, "event_only": True}, vocab.size, TrainingConfig(device="cpu", max_epochs=1))
    model.fit(train)
    for bad in (np.full((2, 4), -1), np.full((2, 4), vocab.size)):
        with pytest.raises(ValueError, match="outside"):
            model.next_event_proba(bad)


def test_rope_scores_depend_only_on_relative_offset():
    torch.manual_seed(0)
    head_dim, length = 8, 12
    cos, sin = rope_tables(length, head_dim, base=10000.0, device=torch.device("cpu"))
    q = torch.randn(1, 1, 1, head_dim).expand(1, 1, length, head_dim)
    k = torch.randn(1, 1, 1, head_dim).expand(1, 1, length, head_dim)
    rq, rk = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    assert torch.allclose(rq.norm(dim=-1), q.norm(dim=-1), atol=1e-5)  # rotation keeps length
    score = lambda m, n: float((rq[0, 0, m] * rk[0, 0, n]).sum())  # noqa: E731
    assert score(5, 2) == pytest.approx(score(9, 6), abs=1e-5)  # same offset 3 -> same score
    assert score(5, 2) != pytest.approx(score(5, 4), abs=1e-3)


def test_deep_models_registered_with_config_defaults():
    config = Config()
    for name in ("gru", "lstm", "transformer"):
        assert name in MODEL_REGISTRY
        cls = model_class(name)
        assert cls.input_kind == "sequence" and cls.uses_validation
        assert not cls.can_generate(config.model_params(name))


def test_transformer_rejects_bad_heads():
    with pytest.raises(ValueError, match="divisible"):
        TransformerModel({**TRANSFORMER_PARAMS, "d_model": 30}, 5, TRAINING).build_network(None)


@pytest.mark.parametrize(
    "switch", [{"use_sensors": False}, {"use_time_gap": False}, {"use_categoricals": False}]
)
def test_ablation_switch_ignores_its_input_group(seq_data, switch):
    """With an input group switched off, perturbing that group leaves predictions unchanged."""
    vocab, train, val, _ = seq_data
    training = TrainingConfig(device="cpu", batch_size=64, max_epochs=1)
    model = GRUModel({**GRU_PARAMS, **switch}, vocab.size, training).fit(train, val)
    batch = val.batch(np.arange(min(32, len(val))), GRU_PARAMS["window"])
    perturbed = {k: v.copy() for k, v in batch.items()}
    if "use_sensors" in switch:
        perturbed["nums"] = perturbed["nums"] + 5.0
    elif "use_time_gap" in switch:
        perturbed["log_dt"] = perturbed["log_dt"] + 5.0
    else:
        perturbed["cats"] = np.where(perturbed["cats"] > 0, 1, 0)
    base = model._predict_batches([batch])
    assert np.allclose(base, model._predict_batches([perturbed]), atol=1e-6)


def test_lstm_is_the_gru_with_only_the_recurrent_cell_swapped(seq_data):
    """Same encoder and head as the GRU, so a GRU-vs-LSTM comparison isolates the cell."""
    vocab, train, _, _ = seq_data
    training = TrainingConfig(device="cpu", max_epochs=1)
    gru = GRUModel(GRU_PARAMS, vocab.size, training).build_network(train.meta)
    lstm = LSTMModel(GRU_PARAMS, vocab.size, training).build_network(train.meta)
    assert isinstance(lstm.lstm, torch.nn.LSTM) and isinstance(gru.gru, torch.nn.GRU)
    count = lambda module: sum(p.numel() for p in module.parameters())  # noqa: E731
    assert count(lstm.encoder) == count(gru.encoder) and count(lstm.head) == count(gru.head)
    assert count(lstm.lstm) * 3 == count(gru.gru) * 4  # 4 gate blocks vs 3, same sizes
