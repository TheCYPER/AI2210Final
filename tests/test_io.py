"""JSON results are written whole or not at all."""

import json

import numpy as np

from utils.io import load_json, save_json


def test_save_json_replaces_the_file_in_one_step(tmp_path):
    path = tmp_path / "metrics" / "run.json"
    save_json({"score": np.float64(1.5), "trials": [1, 2]}, str(path))
    save_json({"score": 2.5, "trials": [1, 2, 3]}, str(path))  # overwrite, as the tuner does after every trial
    assert load_json(str(path)) == {"score": 2.5, "trials": [1, 2, 3]}
    assert json.loads(path.read_text())["score"] == 2.5
    assert [p.name for p in path.parent.iterdir()] == ["run.json"]  # no half-written leftovers
