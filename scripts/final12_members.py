#!/usr/bin/env python3
"""Print the members of the final 12-member blend, one per line, for scripts/run_all.sh.

Each line is   tag <TAB> model <TAB> feature groups <TAB> params (JSON)
taken from member_configs in results/blend_final_weights.json, i.e. the exact
settings (seed included) the blend weights were fitted with. Passing them to
main.py as --model, --features, --params and --tag rebuilds the same
configuration; tests/test_final12_members.py checks every fingerprint.

    python scripts/final12_members.py
"""

import json
import sys
from pathlib import Path
from typing import List

WEIGHTS = Path(__file__).resolve().parents[1] / "results" / "blend_final_weights.json"


def member_lines(weights_file: Path = WEIGHTS) -> List[str]:
    saved = json.loads(Path(weights_file).read_text())
    lines = []
    for tag in saved["members"]:
        cfg = saved["member_configs"][tag]
        if cfg.get("train_max_samples_per_seq") is not None or cfg.get("feature_params") or cfg.get("dropped_columns"):
            raise SystemExit(f"{tag}: settings outside --model/--features/--params are not supported here")
        params = json.dumps(cfg["params"], sort_keys=True)
        lines.append("\t".join([tag, cfg["model"], ",".join(cfg["feature_groups"]), params]))
    return lines


if __name__ == "__main__":
    print("\n".join(member_lines(Path(sys.argv[1]) if len(sys.argv) > 1 else WEIGHTS)))
