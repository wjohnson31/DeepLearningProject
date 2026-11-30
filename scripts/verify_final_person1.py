"""Verify Part A readiness without running training or scoring real test targets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from moe_transformer.data import sha256_file, validate_processed_data
from moe_transformer.runtime import source_identity, write_json
from scripts.build_bundle import verify_bundle
from scripts.final_study import collect_registry, comparison_audit, load_plan, read_json


def verify(plan, require_experiments=False, bundle=None):
    root, artifacts = plan["root"], plan["artifacts"]
    for name in ("scripts/run_final_study.py", "scripts/collect_final_results.py",
                 "scripts/build_bundle.py", "notebooks/Final_Colab.ipynb", "docs/final_protocol.md",
                 "docs/final_handoff.md", "MoE_Final_Roadmap.md"):
        if not (root / name).is_file():
            raise FileNotFoundError(f"Missing Part A deliverable: {name}")
    protocol = read_json(artifacts / "protocol.json")
    if protocol["code_identity"] != source_identity()["sha256"]:
        raise ValueError("Working source differs from frozen implementation")
    local_tests = ET.parse(artifacts / "validation/local_tests.xml").getroot()
    if not list(local_tests.iter("testcase")) or list(local_tests.iter("failure")) or list(local_tests.iter("error")):
        raise ValueError("Local verification suite is missing or failed")
    config = next(iter(plan["configs"].values()))
    validate_processed_data(config.data.output_dir)
    if sha256_file(Path(config.data.output_dir) / "metadata.json") != protocol["data_identity"]:
        raise ValueError("Frozen input identity changed")
    notebook = read_json(root / "notebooks/Final_Colab.ipynb")
    for index, cell in enumerate(notebook["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"notebook_cell_{index}", "exec")
    registry, _ = collect_registry(plan)
    audit = comparison_audit(registry)
    if any(row["issues"] for row in audit):
        raise ValueError("Comparison protocol mismatch")
    assigned = [row for row in registry["runs"] if row["owner"] == "person1"]
    completion_path = artifacts / "person1/completion.json"
    completion = read_json(completion_path) if completion_path.exists() else {}
    experimental = (all(row["status"] == "complete" for row in assigned)
                    and completion.get("experimental_acceptance") == "passed")
    if experimental:
        collection = root / completion["collection"]
        reproduction = read_json(collection / "dev_reproduction.json")
        verified = {(row["run_id"], row["role"]): row for row in reproduction if row["passed"]}
        for row in assigned:
            for role, checkpoint in row["checkpoints"].items():
                record = verified.get((row["run_id"], role))
                if not record or record["actual"]["checkpoint_sha256"] != checkpoint["sha256"]:
                    raise ValueError("Missing or stale checkpoint reproduction")
        tests = artifacts / "validation/colab_tests.xml"
        suites = ET.parse(tests).getroot()
        cases = list(suites.iter("testcase"))
        if not cases or any(list(case.iter("failure")) or list(case.iter("error")) for case in cases):
            raise ValueError("Colab tests are missing or failed")
        cuda = [case for case in cases if case.attrib.get("name") == "test_cuda_fp16_experts_preserve_fp32_routing"]
        if not cuda or any(list(case.iter("skipped")) for case in cuda):
            raise ValueError("CUDA FP16 coverage was skipped")
        checks = read_json(artifacts / "validation/real_m1_cuda.json")
        if (checks["status"] != "passed" or checks["device"] != "cuda"
                or checks["code_identity"]["sha256"] != protocol["code_identity"]
                or checks["data_identity"] != protocol["data_identity"]):
            raise ValueError("Real-data CUDA check is missing")
    bundle_result = None
    if bundle:
        bundle_result = verify_bundle(bundle)
        for row in assigned:
            for checkpoint in row["checkpoints"].values():
                if checkpoint["path"] not in bundle_result["manifest"]:
                    raise ValueError("Portable bundle omits a required checkpoint")
    report = {"schema_version": 1, "owner": "person1", "implementation_acceptance": "passed",
              "experimental_acceptance": "passed" if experimental else "pending",
              "status": "passed" if experimental else "implementation_ready_experiments_pending",
              "complete_assigned_cells": sum(row["status"] == "complete" for row in assigned),
              "assigned_cells": len(assigned), "total_scope_cells": len(registry["runs"]),
              "remaining_assigned_cells": [row["run_id"] for row in assigned if row["status"] != "complete"],
              "real_test_scored_by_this_command": False, "automatic_scope_reduction": False,
              "bundle_verified_files": bundle_result["files"] if bundle_result else None}
    write_json(artifacts / "validation/person1_acceptance.json", report)
    if require_experiments and not experimental:
        raise ValueError("Part A GPU experiments/reproduction remain pending; no cells were removed")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default="configs/final/study.yaml")
    parser.add_argument("--require-experiments", action="store_true")
    parser.add_argument("--bundle")
    args = parser.parse_args()
    print(json.dumps(verify(load_plan(args.plan), args.require_experiments, args.bundle), indent=2))


if __name__ == "__main__":
    main()
