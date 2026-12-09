"""scripts/summarize_results.py: run records become table rows; other JSON in results/ is skipped."""
import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "summarize_results.py"


def load_summarizer():
    spec = importlib.util.spec_from_file_location("summarize_results", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_skips_json_that_is_not_a_run_record(tmp_path, monkeypatch):
    summarizer = load_summarizer()
    monkeypatch.setattr(summarizer, "RESULTS", tmp_path)
    run = {"mode": "test", "model": "gru", "test": {"log_loss": 1.4321, "accuracy": 0.57}}
    (tmp_path / "gru_test.json").write_text(json.dumps(run))
    (tmp_path / "blend_weights.json").write_text(json.dumps({"members": ["a", "b"], "weights": {"a": 0.5, "b": 0.5}}))

    summarizer.main()

    summary = (tmp_path / "summary.md").read_text()
    assert "| gru_test | gru | test | 1.4321 |" in summary
    assert "blend_weights" not in summary
