"""scripts/final_analysis.py command line: output folders default to the four-member layout."""
import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "final_analysis.py"


def load_script():
    spec = importlib.util.spec_from_file_location("final_analysis_script", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_default_output_folders_are_unchanged():
    script = load_script()
    args = script.parse_args([])
    assert args.out == script.ROOT / "results" / "final"
    assert args.figures == script.ROOT / "results" / "figures"


def test_output_folders_can_be_redirected(tmp_path):
    script = load_script()
    args = script.parse_args(["--members", "a,b", "--out", str(tmp_path / "f12"), "--figures", str(tmp_path / "f12" / "figures")])
    assert args.out == tmp_path / "f12"
    assert args.figures == tmp_path / "f12" / "figures"
    assert args.members == "a,b"
