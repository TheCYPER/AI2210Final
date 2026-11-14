"""Persist run results so every reported number is traceable."""

from datetime import datetime
from typing import Any, Dict

from configs.config import Config
from utils.io import save_json


def run_header(config: Config, mode: str) -> Dict[str, Any]:
    model = config.models.model_type
    return {
        "run_id": datetime.now().strftime("%Y%m%d-%H%M%S"),
        "mode": mode,
        "model": model,
        "params": config.model_params(model),
        "feature_groups": list(config.features.groups),
        "eval_prefix_len_range": list(config.samples.eval_prefix_len_range),
        "train_max_samples_per_seq": config.samples.train_max_samples_per_seq,
    }


def save_run(config: Config, result: Dict[str, Any]) -> str:
    """Write <mode>_<model>.json and latest.json (read by scripts/log_experiment.py)."""
    metrics_dir = config.paths.metrics_dir
    path = save_json(result, f"{metrics_dir}/{result['mode']}_{result['model']}.json")
    save_json(result, f"{metrics_dir}/latest.json")
    return path
