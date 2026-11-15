import numpy as np
import pytest

from configs.config import ColumnConfig, Config, FeatureConfig, SequenceConfig
from data_loading import EventVocab, annotate_positions, holdout_split, make_next_event_samples
from feature_engineering import FeatureContext, build_row_features
from modeling import MODEL_REGISTRY, model_factory
from modeling.markov_model import MarkovModel
from representations import RepresentationContext, build_representation
from utils.metrics import log_loss

COLS = ColumnConfig()


@pytest.fixture
def data(events):
    vocab = EventVocab.from_events(events["event_type"])
    ctx = FeatureContext(COLS, FeatureConfig(groups=("current", "lags", "time_gaps")), vocab)
    frame, spec = build_row_features(annotate_positions(events, COLS), ctx)
    train_ids, val_ids = holdout_split(frame["sequence_id"].unique(), 0.25, seed=0)
    train = make_next_event_samples(frame, vocab, COLS, sequence_ids=train_ids)
    val = make_next_event_samples(frame, vocab, COLS, sequence_ids=val_ids)
    rep_ctx = RepresentationContext(spec, COLS, vocab, SequenceConfig())
    return vocab, rep_ctx, train, val


def test_sequence_windows_are_left_padded_within_sequence(data):
    vocab, ctx, train, _ = data
    seq_in = build_representation("sequence", ctx).fit(train).transform(train)
    first = np.flatnonzero(train.prefix_lengths == 1)[0]
    batch = seq_in.batch(np.array([first]), window=4)
    assert batch["mask"].tolist() == [[False, False, False, True]]
    assert batch["events"][0, :3].tolist() == [0, 0, 0]
    assert batch["events"][0, 3] == vocab.encode([train.frame["event_type"].iloc[train.rows[first]]])[0] + 1
    assert batch["cats"].shape == (1, 4, len(seq_in.meta.cat_cardinalities))


def test_tabular_representation_shapes(data):
    _, ctx, train, val = data
    rep = build_representation("tabular", ctx).fit(train)
    X_train, X_val = rep.transform(train), rep.transform(val)
    assert X_train.X.shape[1] == X_val.X.shape[1]
    assert np.isfinite(X_val.X).all()


# LightGBM must not train in the pytest process (see tests/isolation.py);
# tests/test_lgbm_model.py covers it in a child process.
IN_PROCESS_MODELS = [name for name in sorted(MODEL_REGISTRY) if name != "lgbm"]


@pytest.mark.parametrize("name", IN_PROCESS_MODELS)
def test_every_registered_model_returns_valid_probabilities(data, name):
    vocab, ctx, train, val = data
    model = model_factory(Config(), vocab.size, model_type=name)
    rep = build_representation(model.input_kind, ctx).fit(train)
    model.fit(rep.transform(train), rep.transform(val))
    proba = model.predict_proba(rep.transform(val))
    assert proba.shape == (len(val), vocab.size)
    assert np.all(proba >= 0) and np.allclose(proba.sum(axis=1), 1.0)


def test_markov_beats_prior_on_structured_chain(data):
    vocab, ctx, train, val = data
    scores = {}
    for name in ("prior", "markov"):
        model = model_factory(Config(), vocab.size, model_type=name)
        rep = build_representation(model.input_kind, ctx).fit(train)
        model.fit(rep.transform(train))
        scores[name] = log_loss(val.y, model.predict_proba(rep.transform(val)))
    assert scores["markov"] < scores["prior"] - 0.3


def test_markov_generation_interface_matches_predict_proba(data):
    vocab, ctx, train, val = data
    model = MarkovModel({"order": 2, "alpha": 1.0}, vocab.size)
    seq_in = build_representation("sequence", ctx).fit(train).transform(val)
    model.fit(build_representation("sequence", ctx).fit(train).transform(train))
    idx = np.flatnonzero(val.prefix_lengths >= 3)[:10]
    history = seq_in.batch(idx, window=2)["events"] - 1  # back to vocab ids
    assert np.allclose(model.next_event_proba(history), model.predict_proba(seq_in)[idx])


@pytest.mark.parametrize("params", [{"order": 0}, {"order": 9}, {"alpha": 0}])
def test_markov_rejects_bad_params(params):
    with pytest.raises(ValueError):
        MarkovModel(params, n_classes=5).order and MarkovModel(params, n_classes=5).alpha


def test_unknown_model_raises():
    with pytest.raises(ValueError, match="Unknown model"):
        model_factory(Config().with_model("nope"), 5)
