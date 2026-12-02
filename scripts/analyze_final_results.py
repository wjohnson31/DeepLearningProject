"""Read a saved registry and write split-specific tables. This does not score data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.final_analysis import analyze
from scripts.final_study import collect_registry, load_plan, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default="configs/final/study.yaml")
    parser.add_argument("--registry", default="artifacts/final/run_registry.json")
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--logs", help="Optional directory of collected run_id.jsonl files")
    parser.add_argument("--refresh-registry", action="store_true",
                        help="Reread run directories before analysis. Does not score the test split.")
    parser.add_argument("--allow-partial", action="store_true",
                        help="Write a labeled analysis while cells are still missing. This does not shrink the matrix.")
    args = parser.parse_args()
    plan = load_plan(args.plan)
    if args.refresh_registry:
        registry, logs = collect_registry(plan)
    else:
        registry = read_json(args.registry)
        logs = None
    if args.logs:
        logs = {}
        for path in sorted(Path(args.logs).glob("*.jsonl")):
            logs[path.stem] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    print(json.dumps({"matrix_complete": analyze(registry, plan, args.split, args.output, logs, args.allow_partial)["matrix_complete"]}, indent=2))


if __name__ == "__main__":
    main()
