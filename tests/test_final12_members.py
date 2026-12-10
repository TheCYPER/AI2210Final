"""scripts/final12_members.py: the lines run_all.sh's final12 stage turns into main.py runs."""
import importlib.util
import json
from pathlib import Path

import pytest

import main
from training.predictions import run_fingerprint

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "final12_members.py"
WEIGHTS = ROOT / "results" / "blend_final_weights.json"


def load_script():
    spec = importlib.util.spec_from_file_location("final12_members", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_one_line_per_member_in_blend_order():
    saved = json.loads(WEIGHTS.read_text())
    lines = load_script().member_lines(WEIGHTS)
    assert [line.split("\t")[0] for line in lines] == saved["members"]
    assert len(lines) == 12


@pytest.mark.parametrize("line", load_script().member_lines(WEIGHTS) if WEIGHTS.exists() else [])
def test_generated_run_reproduces_the_saved_member_configuration(line):
    """The main.py arguments of each line must give exactly the fingerprint the blend was fitted with."""
    tag, model, features, params = line.split("\t")
    args = main.parse_args(["--mode", "train", "--model", model, "--features", features, "--params", params, "--tag", tag])
    expected = json.loads(WEIGHTS.read_text())["member_configs"][tag]
    assert run_fingerprint(main.build_config(args)) == expected
