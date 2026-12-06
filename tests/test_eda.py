"""Detailed EDA: information measures, the event table, and the report on synthetic data."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from configs.config import Config
from data_exploration import run_eda
from data_exploration import columns, history, shift, structure
from data_exploration.eda import build_detail
from data_exploration.info import conditional_entropy, conditional_mi, entropy, mi_report, quantile_bins
from data_exploration.table import build_event_table
from data_loading import EventVocab, load_test, load_train


def _strict_json(path: Path) -> dict:
    def reject(token):  # NaN / Infinity are not JSON
        raise ValueError(f"non-JSON constant {token} in {path}")

    return json.loads(path.read_text(), parse_constant=reject)


def test_entropy_and_conditional_entropy_on_known_cases():
    assert entropy(np.array([5, 5, 5, 5])) == pytest.approx(np.log(4))
    assert entropy(np.array([7, 0, 0])) == 0.0
    y = np.array([0, 1, 0, 1, 1, 0])
    assert conditional_entropy(y, y, n_y=2) == 0.0  # knowing y leaves nothing to guess
    assert conditional_entropy(y, np.zeros(6, dtype=np.int64), n_y=2) == pytest.approx(np.log(2))


def test_conditional_information_separates_a_useful_column_from_noise():
    rng = np.random.default_rng(0)
    n = 20_000
    z = rng.integers(0, 3, n)
    x = rng.integers(0, 4, n)
    noise = rng.integers(0, 4, n)
    y = (x + z) % 4  # y is fully decided by (x, z); z alone says nothing
    assert conditional_mi(y, x, z, n_y=4) == pytest.approx(np.log(4), abs=0.01)
    useful = mi_report(y, x, z, n_y=4, seed=1, reps=2)
    useless = mi_report(y, noise, z, n_y=4, seed=1, reps=2)
    assert useful["net"] > 1.3 and useful["shuffled"] < 0.01
    assert abs(useless["net"]) < 0.005  # the shuffled baseline removes the estimator's bias


def test_quantile_bins_give_missing_values_their_own_bin():
    values = np.concatenate([np.arange(100, dtype=float), [np.nan, np.nan]])
    bins = quantile_bins(values, n_bins=4)
    assert bins[-1] == 4 and bins[-2] == 4
    assert np.bincount(bins[:100]).tolist() == [25, 25, 25, 25]


@pytest.fixture
def tiny_table():
    """Two hand-made logs: A A B A and B B B."""
    frame = pd.DataFrame(
        {
            "sequence_id": ["S1"] * 4 + ["S2"] * 3,
            "event_index": [0, 1, 2, 3, 0, 1, 2],
            "timestamp": [1.0, 2.0, 4.0, 5.0, 1.0, 1.5, 3.5],
            "event_type": ["A", "A", "B", "A", "B", "B", "B"],
        }
    )
    config = Config()
    config = replace(config, samples=replace(config.samples, eval_prefix_len_range=(2, 3)))
    return build_event_table(frame, EventVocab.from_events(frame["event_type"]), config), config


def test_event_table_knows_the_next_event_and_never_crosses_logs(tiny_table):
    table, _ = tiny_table
    assert table.classes == ("A", "B")
    assert table.next_event.tolist() == [0, 1, 0, -1, 1, 1, -1]  # -1 on the last row of each log
    assert np.isnan(table.gap[[0, 4]]).all() and table.gap[[1, 2, 5]].tolist() == [1.0, 2.0, 0.5]
    assert table.eval_mask.tolist() == [False, True, True, False, False, True, False]  # prefix length 2..3


def test_transitions_and_runs_on_the_hand_made_logs(tiny_table):
    table, config = tiny_table
    trans = structure.transitions(table, config.eda)
    assert trans["matrix"] == [[0.5, 0.5], [pytest.approx(1 / 3, abs=1e-4), pytest.approx(2 / 3, abs=1e-4)]]
    assert trans["self"] == [0.5, pytest.approx(2 / 3, abs=1e-4)]
    runs = structure.runs(table)
    assert runs["A"]["n_runs"] == 2 and runs["A"]["max"] == 2 and runs["A"]["mean"] == 1.5
    assert runs["B"]["n_runs"] == 2 and runs["B"]["max"] == 3
    assert structure.position_profile(table, config.eda)["first_event_share"] == [0.5, 0.5]


def test_seen_recently_counts_only_rows_of_the_same_log(tiny_table):
    table, _ = tiny_table
    seen = {row["window"]: row for row in history.seen_recently(table, windows=(1, 8))}
    # cutoffs: S1 row 1 (cur A, next B), S1 row 2 (cur B, next A), S2 row 1 (cur B, next B)
    assert seen[1]["p_next_class_in_window"] == pytest.approx(1 / 3, abs=1e-4)  # only B -> B repeats the current row
    assert seen[8]["p_next_class_in_window"] == pytest.approx(2 / 3, abs=1e-4)  # S1 row 1 has not seen a B yet


def test_run_eda_writes_a_json_safe_detail_report(config_on_disk):
    summary = run_eda(config_on_disk)
    out = Path(config_on_disk.paths.eda_dir)
    assert "subsystem" in summary["columns_determined_by_event"]  # the short summary is unchanged
    detail = _strict_json(out / "eda_detail.json")
    k = len(detail["classes"])
    assert {"overview", "lengths", "class_share", "position", "transition", "runs", "history", "gap", "categorical",
            "numeric", "train_vs_test"} <= set(detail)
    assert sum(detail["class_share"]["all_rows"]) == pytest.approx(1.0, abs=1e-3)
    assert all(sum(row) == pytest.approx(1.0, abs=1e-3) for row in detail["transition"]["matrix"])
    assert sum(detail["lengths"]["train"]) == detail["overview"]["train_sequences"]
    assert len(detail["numeric"]["z_by_event"]) == k
    # Lags that could reach before the first row of an evaluated prefix are left out.
    eval_lo = config_on_disk.samples.eval_prefix_len_range[0]
    assert detail["history"]["lag_information"] and all(r["lag"] < eval_lo for r in detail["history"]["lag_information"])
    # The synthetic generator makes `subsystem` a function of the event and nothing else informative.
    cats = detail["categorical"]["columns"]
    assert cats["subsystem"]["determined_by_event"] and cats["subsystem"]["info_next_given_current"]["net"] <= 1e-6
    assert cats["device_family"]["constant_within_sequence"] == 1.0
    # ...and the previous event is what the next one depends on.
    assert detail["transition"]["h_next_given_cur"] < detail["transition"]["h_next"] - 0.3
    for name in ("position_profile.png", "history_reach.png", "numeric_by_event.png", "time_gaps.png",
                 "column_information.png", "transition_matrix.png"):
        assert (out / name).exists(), name


def test_detail_report_uses_no_test_labels(config_on_disk):
    """Deleting the label file changes nothing: the whole report is rebuilt identically without it."""
    run_eda(config_on_disk)
    first = _strict_json(Path(config_on_disk.paths.eda_dir) / "eda_detail.json")
    train = load_train(config_on_disk.paths, config_on_disk.columns)
    test = load_test(config_on_disk.paths, config_on_disk.columns)
    Path(config_on_disk.paths.test_labels_csv).unlink()
    vocab = EventVocab.from_events(train[config_on_disk.columns.event])
    assert json.loads(json.dumps(build_detail(train, test, vocab, config_on_disk), allow_nan=False)) == first


def test_shuffled_baseline_does_not_punish_a_column_tied_to_the_conditioning_variable():
    """A column that only repeats (or depends on) the conditioning variable adds nothing: net must be ~0, not negative."""
    rng = np.random.default_rng(3)
    n = 30_000
    z = rng.integers(0, 6, n)
    y = (z + rng.integers(0, 2, n)) % 5
    copy_of_z = z * 2  # a deterministic relabelling of z, like `subsystem` of the event
    assert mi_report(y, copy_of_z, z, n_y=5, seed=0)["net"] == 0.0
    tied = (z + rng.integers(0, 3, n)) % 9  # depends on z, independent of y given z; only 18 of 54 (z, x) cells occur
    assert abs(mi_report(y, tied, z, n_y=5, seed=0, reps=4)["net"]) < 0.002


def _periodic_logs(n_seq: int = 60, length: int = 40) -> pd.DataFrame:
    """Logs that repeat A A B B: the next event is decided by the current and the previous one."""
    rng = np.random.default_rng(1)
    rows = []
    for s_id in range(n_seq):
        phase = int(rng.integers(0, 4))
        for i in range(length):
            rows.append({"sequence_id": f"P{s_id:03d}", "event_index": i, "timestamp": float(i + 1),
                         "event_type": "AABB"[(i + phase) % 4]})
    return pd.DataFrame(rows)


def test_lag_information_reads_the_right_row_of_the_same_log():
    frame = _periodic_logs()
    config = replace(Config(), samples=replace(Config().samples, eval_prefix_len_range=(10, 30)),
                     eda=replace(Config().eda, lags=(1, 2, 3, 12)))
    table = build_event_table(frame, EventVocab.from_events(frame["event_type"]), config)
    by_lag = {r["lag"]: r["net"] for r in history.lag_information(table, config.eda, min_prefix_len=10)}
    assert set(by_lag) == {1, 2, 3}  # lag 12 could reach before the first row of a 10-row prefix
    assert by_lag[1] == pytest.approx(np.log(2), abs=0.02)  # previous event settles the next one
    assert by_lag[2] == 0.0  # two rows back is always the opposite of the current event: nothing new
    assert by_lag[3] == pytest.approx(np.log(2), abs=0.02)  # three back equals the next event (period 4)


def test_class_never_current_at_the_cutoffs_gets_no_made_up_transition_row():
    frame = pd.DataFrame({
        "sequence_id": ["S1"] * 4 + ["S2"] * 4, "event_index": [0, 1, 2, 3] * 2,
        "timestamp": [1.0, 2.0, 3.0, 4.0] * 2, "event_type": ["C", "A", "B", "A", "C", "B", "B", "A"],
    })
    config = replace(Config(), samples=replace(Config().samples, eval_prefix_len_range=(2, 3)))
    table = build_event_table(frame, EventVocab.from_events(frame["event_type"]), config)
    trans = structure.transitions(table, config.eda)
    c = table.class_id("C")  # C is only ever the first row, never a cutoff row
    assert trans["row_entropy_eval"][c] is None and trans["top_next_eval"][c] is None and trans["top_next_p_eval"][c] is None
    assert trans["top_next_eval"][table.class_id("A")] == "B"


def test_event_table_rejects_rows_that_are_not_grouped_and_sorted(tiny_table):
    table, config = tiny_table
    vocab = EventVocab.from_events(table.frame["event_type"])
    interleaved = table.frame.iloc[[0, 4, 1, 5, 2, 6, 3]].reset_index(drop=True)
    with pytest.raises(ValueError, match="contiguous"):
        build_event_table(interleaved, vocab, config)
    backwards = table.frame.iloc[[1, 0, 2, 3, 4, 5, 6]].reset_index(drop=True)
    with pytest.raises(ValueError, match="sorted"):
        build_event_table(backwards, vocab, config)


def test_train_test_comparison_matches_row_positions():
    """Logs are A for 5 rows, then B. Test prefixes show only the first 5 rows: same process, so no shift."""
    def logs(prefix: str, n: int, length: int) -> pd.DataFrame:
        return pd.DataFrame([
            {"sequence_id": f"{prefix}{s}", "event_index": i, "timestamp": float(i + 1), "event_type": "A" if i < 5 else "B"}
            for s in range(n) for i in range(length)
        ])

    train, test = logs("TR", 8, 10), logs("TE", 4, 5)
    config = replace(Config(), samples=replace(Config().samples, eval_prefix_len_range=(2, 8)))
    vocab = EventVocab.from_events(train["event_type"])
    report = shift.train_vs_test(build_event_table(train, vocab, config), test, vocab, config.columns)
    assert report["event_share_train_position_matched"] == [1.0, 0.0]  # raw training share would be 0.5 / 0.5
    assert report["max_event_share_diff"] == 0.0 and report["unknown_event_rows_in_test"] == 0
    stranger = test.assign(event_type=test["event_type"].where(test["event_index"] != 4, "Z"))
    assert shift.train_vs_test(build_event_table(train, vocab, config), stranger, vocab, config.columns)["unknown_event_rows_in_test"] == 4


def test_report_stays_strict_json_with_empty_and_class_specific_missing_columns(config_on_disk):
    cols = config_on_disk.columns
    train = load_train(config_on_disk.paths, cols).copy()
    test = load_test(config_on_disk.paths, cols).copy()
    sensors = [c for c in cols.numeric if c in train.columns and c != "severity"]
    train[sensors[0]] = np.nan  # a column with no reading at all
    test[sensors[0]] = np.nan
    one_class = train[cols.event] == train[cols.event].iloc[0]
    train.loc[one_class, sensors[1]] = np.nan  # a sensor that is never read during one kind of event
    vocab = EventVocab.from_events(train[cols.event])
    detail = build_detail(train, test, vocab, config_on_disk)
    json.dumps(detail, allow_nan=False)  # raises on NaN / inf
    assert detail["numeric"]["columns"][sensors[0]] == {"missing": 1.0, "all_missing": True}
    row = vocab.classes.index(train[cols.event].iloc[0])
    assert detail["numeric"]["z_by_event"][row][detail["numeric"]["names"].index(sensors[1])] is None
    assert detail["train_vs_test"]["numeric_mean_diff_in_std"][sensors[0]] is None


def test_time_gaps_and_columns_report_what_the_synthetic_generator_built_in(config_on_disk):
    cols = config_on_disk.columns
    train = load_train(config_on_disk.paths, cols)
    table = build_event_table(train, EventVocab.from_events(train[cols.event]), config_on_disk)
    gaps = columns.time_gaps(table, config_on_disk.eda)
    assert sum(gaps["hist"]) == int((~np.isnan(table.gap)).sum())  # no gap falls outside the histogram
    assert 0.1 <= gaps["stats"]["min"] and gaps["stats"]["max"] <= 2.0  # generator draws gaps from U(0.1, 2.0)
    numeric = columns.numeric_columns(table, cols, config_on_disk.eda)
    sensor = next(n for n in numeric["names"] if n != "severity")
    # Sensors are N(state, 1): they follow the current event closely and miss about 5% of readings.
    assert numeric["columns"][sensor]["info_current"]["net"] > 0.3
    assert 0.02 < numeric["columns"][sensor]["missing"] < 0.09
    assert numeric["columns"]["severity"]["discrete"] and not numeric["columns"][sensor]["discrete"]
