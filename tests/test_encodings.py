"""Optional encodings of the deep models: position schemes, time features, sequence position,
sensor deltas, hand-made feature groups as inputs, and learning-rate schedules.

Every option is off by default, and the default networks must stay exactly as they were."""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from configs.config import ColumnConfig, FeatureConfig, SequenceConfig, TrainingConfig  # noqa: E402
from data_loading import EventVocab, annotate_positions, holdout_split, make_next_event_samples  # noqa: E402
from feature_engineering import FeatureContext, build_row_features  # noqa: E402
from modeling.gru_model import GRUModel  # noqa: E402
from modeling.torch_base import build_lr_scheduler  # noqa: E402
from modeling.torch_layers import (  # noqa: E402
    POSITIONS,
    alibi_bias,
    apply_rope,
    fourier_features,
    log_time_to_cutoff,
    rope_tables_at,
    sensor_deltas,
    step_encoder_from_params,
)
from modeling.transformer_model import Block, TransformerModel  # noqa: E402
from representations import RepresentationContext, build_representation  # noqa: E402

COLS = ColumnConfig()
ONE_EPOCH = TrainingConfig(device="cpu", batch_size=64, max_epochs=1)
SMALL = {"window": 8, "d_model": 32, "event_dim": 16, "cat_dim": 4, "dropout": 0.0}
TF = {**SMALL, "n_heads": 4, "n_layers": 2}
GRU = {**SMALL, "hidden": 32, "num_layers": 1}
ORDER_AWARE = [p for p in POSITIONS if p != "none"]
ROW_KEYS = ("events", "cats", "nums", "num_missing", "log_dt", "pos")


def _sequence_data(events, groups=("current",)):
    vocab = EventVocab.from_events(events["event_type"])
    features = FeatureConfig(groups=groups)
    frame, spec = build_row_features(annotate_positions(events, COLS), FeatureContext(COLS, features, vocab))
    train_ids, val_ids = holdout_split(frame["sequence_id"].unique(), 0.25, seed=0)
    train = make_next_event_samples(frame, vocab, COLS, sequence_ids=train_ids)
    val = make_next_event_samples(frame, vocab, COLS, sequence_ids=val_ids)
    rep = build_representation("sequence", RepresentationContext(spec, COLS, vocab, SequenceConfig())).fit(train)
    return vocab, rep.transform(train), rep.transform(val), val


@pytest.fixture
def seq_data(events):
    return _sequence_data(events)


def _network(seq_data, params, cls=TransformerModel, seed=0):
    vocab, train, _, _ = seq_data
    torch.manual_seed(seed)
    return cls(params, vocab.size, ONE_EPOCH).build_network(train.meta).eval()


def _tensors(batch):
    return {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in batch.items() if k != "y"}


def _full_windows(seq_data, window, n=12):
    _, _, val, val_samples = seq_data
    return val.batch(np.flatnonzero(val_samples.prefix_lengths >= window)[:n], window)


# ---------------------------------------------------------------- position schemes (Transformer)


def test_default_transformer_is_built_exactly_as_before_the_options_existed(seq_data):
    """Logged runs must stay reproducible: same modules, in the same order, from the same random draws."""
    vocab, train, _, _ = seq_data
    p = {**TransformerModel.DEFAULTS, **TF, "dropout": 0.1}

    torch.manual_seed(0)  # the network as it was written before `position` and the encoder options were added
    old_encoder = step_encoder_from_params(train.meta, p["d_model"], p["dropout"], p)
    old_blocks = torch.nn.ModuleList(
        Block(p["d_model"], p["n_heads"], p["ff_mult"], p["dropout"]) for _ in range(p["n_layers"])
    )
    old_norm, old_head = torch.nn.LayerNorm(p["d_model"]), torch.nn.Linear(p["d_model"], vocab.size)
    expected = {
        **{f"encoder.{k}": v for k, v in old_encoder.state_dict().items()},
        **{f"blocks.{k}": v for k, v in old_blocks.state_dict().items()},
        **{f"norm.{k}": v for k, v in old_norm.state_dict().items()},
        **{f"head.{k}": v for k, v in old_head.state_dict().items()},
    }
    explicit = {"position": "rope", "time_encoding": "log", "use_position": False, "sensor_delta": False}
    for params in (p, {**p, **explicit}):
        built = _network(seq_data, params).state_dict()
        assert built.keys() == expected.keys()
        assert all(torch.equal(built[k], expected[k]) for k in expected)


def test_position_none_is_the_old_rope_switch(seq_data):
    batch = _tensors(_full_windows(seq_data, TF["window"]))
    with torch.no_grad():
        old_off = _network(seq_data, {**TF, "rope": False})(batch)
        new_off = _network(seq_data, {**TF, "position": "none"})(batch)
        old_on = _network(seq_data, TF)(batch)
        new_on = _network(seq_data, {**TF, "position": "rope"})(batch)
    assert torch.equal(old_off, new_off) and torch.equal(old_on, new_on)
    assert not torch.allclose(old_off, old_on)


@pytest.mark.parametrize("position", ORDER_AWARE)
def test_position_scheme_trains_and_ignores_the_amount_of_padding(seq_data, position):
    """Same short prefix under 5 or 13 padded slots -> same logits, so a window never changes what a row means."""
    vocab, train, val, val_samples = seq_data
    model = TransformerModel({**TF, "position": position}, vocab.size, ONE_EPOCH).fit(train)
    proba = model.predict_proba(val)
    assert proba.shape == (len(val), vocab.size) and np.isfinite(proba).all()
    idx = np.flatnonzero(val_samples.prefix_lengths == 3)[:4]
    assert len(idx) == 4
    model.net_.eval()
    with torch.no_grad():
        short = model.net_(model._to_tensors(val.batch(idx, 8), model.device_))
        long = model.net_(model._to_tensors(val.batch(idx, 16), model.device_))
    assert torch.allclose(short, long, atol=1e-5)


@pytest.mark.parametrize("extra", [{"time_encoding": "fourier"}, {"use_position": True}, {"sensor_delta": True}])
def test_encoder_options_ignore_the_amount_of_padding(seq_data, extra):
    _, _, val, val_samples = seq_data
    net = _network(seq_data, {**TF, **extra})
    idx = np.flatnonzero(val_samples.prefix_lengths == 3)[:4]
    assert len(idx) == 4
    with torch.no_grad():
        assert torch.allclose(net(_tensors(val.batch(idx, 8))), net(_tensors(val.batch(idx, 16))), atol=1e-5)


@pytest.mark.parametrize("position", ["rope", "learned", "sinusoidal", "alibi"])
def test_event_only_models_generate_under_every_index_based_position_scheme(seq_data, position):
    """A rollout's left-padded event window gives the same probabilities as the sequence representation."""
    vocab, train, val, val_samples = seq_data
    extras = {"time_encoding": "fourier", "use_position": True, "sensor_delta": True}  # ignored: event_only
    model = TransformerModel({**TF, "event_only": True, "position": position, **extras}, vocab.size, ONE_EPOCH)
    model.fit(train)
    window = TF["window"]
    idx = np.flatnonzero(val_samples.prefix_lengths >= window + 3)[:8]
    short_idx = np.flatnonzero(val_samples.prefix_lengths == 3)[:4]
    assert len(idx) == 8 and len(short_idx) == 4
    expected = model.predict_proba(val)
    full = val.batch(idx, window + 3)["events"] - 1
    short = val.batch(short_idx, 3)["events"] - 1
    assert np.allclose(model.next_event_proba(full), expected[idx], atol=1e-5)
    assert np.allclose(model.next_event_proba(short), expected[short_idx], atol=1e-5)


@pytest.mark.parametrize("position", POSITIONS)
def test_only_schemes_with_position_information_see_the_order_of_earlier_rows(seq_data, position):
    """One attention layer without position information reads the earlier rows as an unordered set."""
    batch = _full_windows(seq_data, TF["window"], n=40)
    keep = batch["events"][:, 2] != batch["events"][:, 5]
    batch = {k: v[keep] for k, v in batch.items()}
    assert len(batch["events"]) >= 4
    swapped = {k: v.copy() for k, v in batch.items()}
    for key in ROW_KEYS:
        swapped[key][:, [2, 5]] = batch[key][:, [5, 2]]
    net = _network(seq_data, {**TF, "n_layers": 1, "position": position})
    with torch.no_grad():
        before, after = net(_tensors(batch)), net(_tensors(swapped))
    assert torch.allclose(before, after, atol=1e-5) == (position == "none")


def test_unknown_position_is_rejected(seq_data):
    with pytest.raises(ValueError, match="position"):
        _network(seq_data, {**TF, "position": "absolute"})


@pytest.mark.parametrize("position", ["time_rope", "rope_time"])
def test_time_based_position_needs_the_time_gaps(seq_data, position):
    """A rollout produces events only, so a model that reads positions from timestamps cannot generate."""
    for off in ({"event_only": True}, {"use_time_gap": False}):
        with pytest.raises(ValueError, match="time"):
            _network(seq_data, {**TF, "position": position, **off})


def test_learned_position_counts_steps_back_from_the_cutoff(seq_data):
    net = _network(seq_data, {**TF, "position": "learned"})
    assert net.pos_emb.num_embeddings == TF["window"]
    _, _, val, val_samples = seq_data
    idx = np.flatnonzero(val_samples.prefix_lengths == 3)[:4]
    assert len(idx) == 4
    batch = _tensors(val.batch(idx, TF["window"]))  # 3 real rows at the end of the window, 5 padded slots before

    def moves_the_output(row: int) -> bool:
        with torch.no_grad():
            before = net(batch)
            net.pos_emb.weight[row, 0] += 1.0  # one coordinate: LayerNorm removes a shift of all coordinates
            after = net(batch)
            net.pos_emb.weight[row, 0] -= 1.0
        return not torch.allclose(before, after)

    # Vector k belongs to the row k steps before the cutoff: only 0, 1 and 2 are real rows here.
    assert [moves_the_output(row) for row in range(TF["window"])] == [True, True, True] + [False] * 5


def test_alibi_bias_is_causal_distance_times_a_head_specific_slope():
    bias = alibi_bias(6, 4, torch.device("cpu"))
    assert bias.shape == (4, 6, 6)
    assert torch.all(torch.diagonal(bias, dim1=1, dim2=2) == 0)  # a row is never penalised for itself
    assert torch.all(bias[:, 5, 0] < bias[:, 5, 4])  # further back -> larger penalty
    assert torch.allclose(bias[:, 5, 1], 2 * bias[:, 5, 3])  # linear in the distance
    slopes = -bias[:, 1, 0]
    assert torch.all(slopes[:-1] > slopes[1:]) and slopes[0] == pytest.approx(0.25)  # 2^(-8h/H), h = 1..H


def test_time_rope_scores_depend_only_on_the_time_difference():
    torch.manual_seed(0)
    head_dim = 8
    times = torch.tensor([[0.0, 0.5, 2.0, 2.5], [10.0, 10.5, 12.0, 12.5]])  # same gaps, shifted start
    cos, sin = rope_tables_at(times, head_dim, 10000.0)
    assert cos.shape == (2, 1, 4, head_dim)
    q = torch.randn(1, 1, 1, head_dim).expand(2, 1, 4, head_dim)
    k = torch.randn(1, 1, 1, head_dim).expand(2, 1, 4, head_dim)
    rq, rk = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    score = lambda b, m, n: float((rq[b, 0, m] * rk[b, 0, n]).sum())  # noqa: E731
    assert score(0, 3, 1) == pytest.approx(score(1, 3, 1), abs=1e-4)  # same time difference, other start
    assert score(0, 1, 0) == pytest.approx(score(0, 3, 2), abs=1e-4)  # 0.5 apart in both pairs
    assert score(0, 2, 1) != pytest.approx(score(0, 1, 0), abs=1e-3)  # 1.5 apart vs 0.5 apart, one row apart each


def test_rope_time_keeps_the_row_index_on_every_second_frequency_pair():
    head_dim, half = 8, 4
    times = torch.tensor([[0.0, 0.5, 2.0, 2.5], [0.0, 3.0, 3.5, 9.0]])
    by_time_cos, _ = rope_tables_at(times, head_dim, 10000.0)
    mixed_cos, mixed_sin = rope_tables_at(times, head_dim, 10000.0, index_pairs=True)
    index = torch.arange(4.0).expand(2, 4)
    by_index_cos, by_index_sin = rope_tables_at(index, head_dim, 10000.0)
    for pair in range(half):  # pair i sits at columns i and i + half
        source_cos = by_index_cos if pair % 2 else by_time_cos
        assert torch.equal(mixed_cos[..., pair], source_cos[..., pair])
        assert torch.equal(mixed_cos[..., pair + half], source_cos[..., pair + half])
    assert torch.equal(mixed_sin[..., 1], by_index_sin[..., 1])
    assert not torch.equal(mixed_cos[0], mixed_cos[1])  # the time pairs differ between the two samples


@pytest.mark.parametrize("position,follows_time", [("rope", False), ("time_rope", True), ("rope_time", True)])
def test_time_schemes_rotate_by_elapsed_time(seq_data, position, follows_time):
    """Stretching the gaps moves the rotation angles of the time schemes and leaves plain RoPE alone."""
    net = _network(seq_data, {**TF, "position": position})
    batch = _tensors(_full_windows(seq_data, TF["window"]))
    slower = {**batch, "log_dt": batch["log_dt"] + 1.0}
    cos, _ = net._rotations(batch, TF["window"], torch.device("cpu"))
    cos_slower, _ = net._rotations(slower, TF["window"], torch.device("cpu"))
    assert torch.equal(cos, cos_slower) != follows_time


# ---------------------------------------------------------------- inputs of the step encoder


def test_batches_carry_the_position_of_every_row_in_its_sequence(seq_data):
    _, _, val, val_samples = seq_data
    idx = np.flatnonzero(val_samples.prefix_lengths == 5)[:3]
    batch = val.batch(idx, 8)
    assert len(idx) == 3
    assert batch["pos"].tolist() == [[0, 0, 0, 1, 2, 3, 4, 5]] * len(idx)  # 0 = padding, the cutoff row = prefix length
    # A window that starts in the middle of a sequence keeps counting from the start of the sequence.
    deep = np.flatnonzero(val_samples.prefix_lengths == 20)[:3]
    assert len(deep) == 3
    assert val.batch(deep, 4)["pos"].tolist() == [[17, 18, 19, 20]] * 3


def test_default_step_encoder_ignores_the_new_inputs(seq_data):
    vocab, train, val, _ = seq_data
    p = {**GRUModel.DEFAULTS, **GRU}
    torch.manual_seed(0)
    encoder = step_encoder_from_params(train.meta, p["d_model"], 0.0, p).eval()
    n_cat, n_num = len(train.meta.cat_cardinalities), train.meta.n_numeric
    assert encoder.proj[0].in_features == p["event_dim"] + 1 + p["cat_dim"] * n_cat + 2 * n_num + 1
    batch = _tensors(_full_windows(seq_data, GRU["window"]))
    moved = {**batch, "pos": batch["pos"] + 7}
    with torch.no_grad():
        assert torch.equal(encoder(batch), encoder(moved))
        # The forward pass written out as it was before the options: these seven inputs, in this order.
        mask = batch["mask"]
        parts = [encoder.event_emb(batch["events"]), mask.float().unsqueeze(-1)]
        parts += [emb(batch["cats"][..., i]) for i, emb in enumerate(encoder.cat_embs)]
        parts += [batch["nums"], batch["num_missing"].float(), batch["log_dt"].unsqueeze(-1)]
        expected = encoder.proj(torch.cat(parts, dim=-1) * mask.unsqueeze(-1))
        assert torch.equal(encoder(batch), expected)


def test_fourier_features_are_sines_and_cosines_at_doubling_frequencies():
    x = torch.tensor([0.0, 0.25, 1.0])
    out = fourier_features(x, 3)
    assert out.shape == (3, 6)
    base = math.pi / 2
    expected = [f(base * 2**k * 0.25) for f in (math.sin, math.cos) for k in range(3)]
    assert out[1].tolist() == pytest.approx(expected, abs=1e-6)
    assert out[0].tolist() == pytest.approx([0.0] * 3 + [1.0] * 3, abs=1e-6)


def test_time_to_cutoff_is_the_sum_of_the_later_gaps():
    gaps = torch.tensor([[0.0, 0.0, 1.0, 2.0], [5.0, 1.0, 0.5, 0.5]])
    mask = torch.tensor([[False, True, True, True], [True, True, True, True]])
    age = torch.expm1(log_time_to_cutoff(torch.log1p(gaps), mask))
    assert torch.allclose(age, torch.tensor([[0.0, 3.0, 2.0, 0.0], [2.0, 1.0, 0.5, 0.0]]), atol=1e-5)


def test_fourier_time_encoding_adds_gap_and_age_features(seq_data):
    vocab, train, _, _ = seq_data
    p = {**GRUModel.DEFAULTS, **GRU}
    plain = step_encoder_from_params(train.meta, p["d_model"], 0.0, p)
    fourier = step_encoder_from_params(train.meta, p["d_model"], 0.0, {**p, "time_encoding": "fourier"}).eval()
    k = fourier.time_freqs
    # the gap and the time to the cutoff, each as one number plus k sines and k cosines; the plain encoder has the gap
    assert fourier.proj[0].in_features - plain.proj[0].in_features == 4 * k + 1
    batch = _tensors(_full_windows(seq_data, GRU["window"]))
    later = {**batch, "log_dt": batch["log_dt"].clone()}
    later["log_dt"][:, -1] += 1.0  # the cutoff row comes later: every earlier row is now further in the past
    with torch.no_grad():
        assert not torch.allclose(fourier(batch)[:, 0], fourier(later)[:, 0])
    with pytest.raises(ValueError, match="time_encoding"):
        step_encoder_from_params(train.meta, p["d_model"], 0.0, {**p, "time_encoding": "bins"})
    with pytest.raises(ValueError, match="use_time_gap"):  # otherwise an ablation would compare two equal models
        step_encoder_from_params(train.meta, p["d_model"], 0.0, {**p, "time_encoding": "fourier", "use_time_gap": False})


def test_sequence_position_input_changes_the_encoding_only_when_switched_on(seq_data):
    vocab, train, _, _ = seq_data
    p = {**GRUModel.DEFAULTS, **GRU}
    plain = step_encoder_from_params(train.meta, p["d_model"], 0.0, p)
    encoder = step_encoder_from_params(train.meta, p["d_model"], 0.0, {**p, "use_position": True}).eval()
    assert encoder.proj[0].in_features - plain.proj[0].in_features == 1
    batch = _tensors(_full_windows(seq_data, GRU["window"]))
    moved = {**batch, "pos": batch["pos"] + 50}
    with torch.no_grad():
        assert not torch.allclose(encoder(batch), encoder(moved))


def test_sensor_deltas_are_changes_from_the_previous_real_row():
    nums = torch.tensor([[[0.0], [1.0], [4.0], [0.0], [6.0]]])
    missing = torch.tensor([[[False], [False], [False], [True], [False]]])
    mask = torch.tensor([[False, True, True, True, True]])
    deltas = sensor_deltas(nums, missing, mask)
    # padding, first real row, a real change, a missing reading, and a reading that follows a missing one
    assert deltas[0, :, 0].tolist() == [0.0, 0.0, 3.0, 0.0, 0.0]
    # A full window: its first row has no row before it (and must not borrow the last row of the window).
    full = torch.tensor([[[2.0], [5.0], [5.0], [9.0], [1.0]]])
    none_missing, all_real = torch.zeros(1, 5, 1, dtype=torch.bool), torch.ones(1, 5, dtype=torch.bool)
    assert sensor_deltas(full, none_missing, all_real)[0, :, 0].tolist() == [0.0, 3.0, 0.0, 4.0, -8.0]


def test_sensor_delta_switch_adds_one_input_per_numeric_column(seq_data):
    vocab, train, _, _ = seq_data
    p = {**GRUModel.DEFAULTS, **GRU}
    plain = step_encoder_from_params(train.meta, p["d_model"], 0.0, p)
    encoder = step_encoder_from_params(train.meta, p["d_model"], 0.0, {**p, "sensor_delta": True}).eval()
    assert encoder.proj[0].in_features - plain.proj[0].in_features == train.meta.n_numeric
    batch = _tensors(_full_windows(seq_data, GRU["window"]))
    changed = {**batch, "nums": batch["nums"].clone()}
    changed["nums"][:, -1] += 3.0  # only the cutoff row moves: earlier rows keep their encoding
    with torch.no_grad():
        before, after = encoder(batch), encoder(changed)
    assert torch.equal(before[:, :-1], after[:, :-1]) and not torch.allclose(before[:, -1], after[:, -1])


def test_event_only_models_ignore_every_side_input_option(seq_data):
    extras = {"time_encoding": "fourier", "use_position": True, "sensor_delta": True}
    plain = _network(seq_data, {**GRU, "event_only": True}, cls=GRUModel).state_dict()
    with_extras = _network(seq_data, {**GRU, "event_only": True, **extras}, cls=GRUModel).state_dict()
    assert plain.keys() == with_extras.keys() and all(torch.equal(plain[k], with_extras[k]) for k in plain)
    assert GRUModel.can_generate({**GRU, "event_only": True, **extras})


@pytest.mark.parametrize("extra", [{"time_encoding": "fourier"}, {"use_position": True}, {"sensor_delta": True}])
def test_models_train_with_each_encoder_option(seq_data, extra):
    vocab, train, val, _ = seq_data
    for cls, params in ((GRUModel, GRU), (TransformerModel, TF)):
        proba = cls({**params, **extra}, vocab.size, ONE_EPOCH).fit(train, val).predict_proba(val)
        assert np.isfinite(proba).all() and np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)


def test_deep_model_reads_hand_made_feature_groups_as_extra_row_inputs(events):
    """`--features current,window_counts,time_since` hands the tree model's history summaries to a deep model."""
    base = _sequence_data(events)
    vocab, train, val, _ = _sequence_data(events, groups=("current", "window_counts", "time_since"))
    assert train.meta.n_numeric >= base[1].meta.n_numeric + 2 * vocab.size
    proba = GRUModel(GRU, vocab.size, ONE_EPOCH).fit(train, val).predict_proba(val)
    assert np.isfinite(proba).all() and proba.shape == (len(val), vocab.size)


# ---------------------------------------------------------------- learning-rate schedules


def _optimizer(lr=1.0):
    return torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=lr)


def test_constant_schedule_is_the_default_and_builds_nothing(seq_data):
    assert TrainingConfig().lr_schedule == "constant"
    assert build_lr_scheduler(_optimizer(), "constant", 10) is None
    vocab, train, val, _ = seq_data
    model = GRUModel(GRU, vocab.size, ONE_EPOCH).fit(train, val)
    assert set(model.history_[0]) == {"epoch", "train_loss", "val_log_loss"}  # saved run files keep their shape


def test_cosine_schedule_follows_half_a_cosine_over_the_epoch_budget(seq_data):
    vocab, train, val, _ = seq_data
    training = TrainingConfig(device="cpu", batch_size=64, max_epochs=4, patience=10, lr=2e-3, lr_schedule="cosine")
    model = GRUModel(GRU, vocab.size, training).fit(train, val)
    expected = [2e-3 * 0.5 * (1 + math.cos(math.pi * e / 4)) for e in range(4)]
    assert [h["lr"] for h in model.history_] == pytest.approx(expected, rel=1e-6)


def test_plateau_schedule_halves_the_rate_after_two_epochs_without_improvement():
    optimizer = _optimizer(1.0)
    scheduler = build_lr_scheduler(optimizer, "plateau", 10)
    rates = []
    for loss in (1.0, 0.9, 0.9, 0.9, 0.9, 0.9):
        scheduler.step(loss)
        rates.append(optimizer.param_groups[0]["lr"])
    assert rates == [1.0, 1.0, 1.0, 0.5, 0.5, 0.25]


def test_plateau_lowers_the_rate_inside_fit_when_the_stopping_loss_stalls(seq_data, monkeypatch):
    import modeling.torch_base as torch_base

    monkeypatch.setattr(torch_base, "log_loss", lambda y, proba: 1.5)  # the stopping loss never improves
    vocab, train, val, _ = seq_data
    training = TrainingConfig(device="cpu", batch_size=64, max_epochs=4, patience=10, lr=2e-3, lr_schedule="plateau")
    model = GRUModel(GRU, vocab.size, training).fit(train, val)
    assert [h["lr"] for h in model.history_] == pytest.approx([2e-3, 2e-3, 2e-3, 1e-3])


def test_schedule_can_be_set_per_model_and_bad_names_are_rejected(seq_data):
    vocab, train, val, _ = seq_data
    two_epochs = TrainingConfig(device="cpu", batch_size=64, max_epochs=2, patience=10)
    model = GRUModel({**GRU, "lr_schedule": "plateau"}, vocab.size, two_epochs).fit(train, val)
    assert "lr" in model.history_[0]
    with pytest.raises(ValueError, match="lr_schedule"):
        GRUModel({**GRU, "lr_schedule": "step"}, vocab.size, two_epochs).fit(train, val)
    with pytest.raises(ValueError, match="stopping"):
        GRUModel({**GRU, "lr_schedule": "plateau"}, vocab.size, two_epochs).fit(train)


# ---------------------------------------------------------------- learned positions for the recurrent models


@pytest.mark.parametrize("cls_name", ["gru", "lstm"])
def test_recurrent_models_can_add_a_learned_vector_per_row_counted_back_from_the_cutoff(seq_data, cls_name):
    from modeling import model_class

    cls = model_class(cls_name)
    _, _, val, val_samples = seq_data
    plain = _network(seq_data, GRU, cls=cls)
    assert plain.pos_emb is None  # default: no extra weights, the network is built as before
    net = _network(seq_data, {**GRU, "position": "learned"}, cls=cls)
    assert net.pos_emb.num_embeddings == GRU["window"]
    idx = np.flatnonzero(val_samples.prefix_lengths == 3)[:4]
    assert len(idx) == 4
    batch = _tensors(val.batch(idx, GRU["window"]))  # 3 real rows at the end, 5 padded slots before

    def moves_the_output(row: int) -> bool:
        with torch.no_grad():
            before = net(batch)
            net.pos_emb.weight[row, 0] += 1.0
            after = net(batch)
            net.pos_emb.weight[row, 0] -= 1.0
        return not torch.allclose(before, after)

    # Padded slots get no position vector: only the three real rows (0, 1 and 2 steps back) react.
    assert [moves_the_output(row) for row in range(GRU["window"])] == [True, True, True] + [False] * 5


def test_recurrent_models_reject_position_schemes_they_do_not_have(seq_data):
    with pytest.raises(ValueError, match="position"):
        _network(seq_data, {**GRU, "position": "rope"}, cls=GRUModel)


def test_recurrent_model_with_learned_positions_trains_and_generates(seq_data):
    vocab, train, val, val_samples = seq_data
    model = GRUModel({**GRU, "position": "learned", "event_only": True}, vocab.size, ONE_EPOCH).fit(train, val)
    expected = model.predict_proba(val)
    idx = np.flatnonzero(val_samples.prefix_lengths >= GRU["window"] + 3)[:8]
    assert len(idx) == 8
    full = val.batch(idx, GRU["window"] + 3)["events"] - 1
    assert np.allclose(model.next_event_proba(full), expected[idx], atol=1e-5)


def test_rope_learned_uses_both_the_rotation_and_the_learned_vectors(seq_data):
    net = _network(seq_data, {**TF, "position": "rope_learned"})
    assert net.pos_emb is not None
    batch = _tensors(_full_windows(seq_data, TF["window"]))
    cos, _ = net._rotations(batch, TF["window"], torch.device("cpu"))
    plain_cos, _ = _network(seq_data, TF)._rotations(batch, TF["window"], torch.device("cpu"))
    assert torch.equal(cos, plain_cos)  # the same rotation as plain RoPE
    with torch.no_grad():
        before = net(batch)
        net.pos_emb.weight[1, 0] += 1.0
        assert not torch.allclose(before, net(batch))  # and the learned vectors reach the output
