"""Check that a final evidence packet is traceable. Missing cells stay missing."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from moe_transformer.runtime import source_identity
from scripts.final_qualitative import load_prompts
from scripts.final_study import load_plan, read_json


REQUIRED = (
    "results.csv", "paired_comparisons.csv", "comparisons.json", "test_results.csv",
    "hypotheses.json", "test_hypotheses.json", "findings.md", "routing_metrics.json",
    "profiling.csv", "profiling.json", "qualitative.json", "error_analysis.csv",
    "data_summary.json", "contributions.json", "reproducibility.json", "artifact_manifest.json",
)


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_code(plan):
    root = plan["root"]
    required = [
        "scripts/analyze_final_results.py", "scripts/profile_final_models.py",
        "scripts/final_qualitative.py", "scripts/run_final_evaluation.py",
        "scripts/export_final_evidence.py", "scripts/validate_final_packet.py",
        "configs/final/qualitative_prompts.json",
    ]
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError("Part B scripts are missing: " + ", ".join(missing))
    load_prompts(root / "configs/final/qualitative_prompts.json")
    protocol = read_json(plan["artifacts"] / "protocol.json")
    if protocol["code_identity"] != source_identity()["sha256"]:
        raise ValueError("Working source differs from the frozen training package")
    return {"stage": "code", "status": "passed", "experiments": "pending until the T4 cells and test evaluation exist",
            "real_test_scored": False}


def validate_complete(plan, release):
    release = Path(release)
    problems = []
    for name in REQUIRED:
        if not (release / name).is_file():
            problems.append(f"missing {name}")
    registry = read_json(plan["artifacts"] / "run_registry.json")
    seen = set()
    for row in registry["runs"]:
        key = (row["model_id"], row["seed"])
        if key in seen:
            problems.append(f"duplicate {row['run_id']}")
        seen.add(key)
        if row.get("status") != "complete" or row.get("completed_steps") != row.get("planned_steps"):
            problems.append(f"incomplete {row['run_id']}")
        for role, checkpoint in (row.get("checkpoints") or {}).items():
            path = plan["root"] / checkpoint["path"]
            if not path.is_file() or _sha256(path) != checkpoint["sha256"]:
                problems.append(f"untraceable checkpoint {row['run_id']} {role}")
        test_rows = [item for item in row.get("test_evaluations") or [] if item.get("split") == "test"]
        if {item.get("role") for item in test_rows} != {"endpoint", "best_dev"}:
            problems.append(f"missing test roles {row['run_id']}")
        for item in test_rows:
            if item.get("ce") == row.get("endpoint_dev_ce") and item.get("checkpoint_sha256") not in {
                    checkpoint["sha256"] for checkpoint in row.get("checkpoints", {}).values()}:
                problems.append(f"test record is not tied to a frozen checkpoint {row['run_id']}")
    if (release / "hypotheses.json").is_file():
        hypotheses = read_json(release / "hypotheses.json")
        if hypotheses.get("split") != "dev" or not hypotheses.get("matrix_complete"):
            problems.append("dev hypotheses are partial or unlabeled")
    if (release / "test_hypotheses.json").is_file():
        test = read_json(release / "test_hypotheses.json")
        if test.get("split") != "test" or not test.get("matrix_complete"):
            problems.append("test hypotheses are partial or use the wrong split")
    if (release / "profiling.json").is_file():
        profiling = read_json(release / "profiling.json")
        if not profiling.get("counts_as_study_evidence") or profiling.get("device") != "cuda":
            problems.append("profiling is not the CUDA study benchmark")
    manifest = read_json(release / "artifact_manifest.json") if (release / "artifact_manifest.json").is_file() else {}
    for name, digest in (manifest.get("files") or {}).items():
        path = release / name
        if name == "artifact_manifest.json":
            continue
        if not path.is_file() or _sha256(path) != digest:
            problems.append(f"manifest mismatch {name}")
    if problems:
        raise ValueError("Final packet is not complete:\n- " + "\n- ".join(problems))
    return {"stage": "complete", "status": "passed", "runs": len(registry["runs"])}


def validate(plan, stage, release):
    if stage == "code":
        return validate_code(plan)
    if stage == "complete":
        return validate_complete(plan, release)
    raise ValueError("stage must be code or complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default="configs/final/study.yaml")
    parser.add_argument("--root", default=".")
    parser.add_argument("--stage", choices=("code", "complete"), default="complete")
    parser.add_argument("--release", default="artifacts/final/evidence/release_v1")
    args = parser.parse_args()
    print(json.dumps(validate(load_plan(args.plan), args.stage, args.release), indent=2))


if __name__ == "__main__":
    main()
