"""Freeze endpoint and best-development checkpoints, then score the real test split."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from moe_transformer.data import TokenWindows, sha256_file
from moe_transformer.evaluate import evaluate_checkpoint, model_state_sha256
from moe_transformer.runtime import load_checkpoint, source_identity, write_json
from scripts.final_study import inside, load_plan, read_json


SELECTION_POLICY = "endpoint primary at the planned horizon; best-dev secondary; neither role is chosen with test scores"


def build_freeze(plan, registry, destination):
    destination = Path(destination)
    incomplete = [row["run_id"] for row in registry["runs"] if row.get("status") != "complete"]
    if incomplete:
        raise ValueError("Test freeze waits for every activated cell: " + ", ".join(incomplete))
    if destination.exists():
        raise FileExistsError(f"Test freeze already exists: {destination}")
    config = next(iter(plan["configs"].values()))
    data_dir = Path(config.data.output_dir)
    windows = TokenWindows(data_dir / "test.npy", config.data.context_length)
    protocol = read_json(plan["artifacts"] / "protocol.json")
    entries = []
    for row in registry["runs"]:
        for role in ("endpoint", "best_dev"):
            checkpoint = row["checkpoints"][role]
            path = inside(plan["root"], checkpoint["path"])
            saved = load_checkpoint(path)
            entries.append({"run_id": row["run_id"], "model_id": row["model_id"], "seed": row["seed"],
                            "role": role, "step": checkpoint["step"], "path": checkpoint["path"],
                            "sha256": sha256_file(path), "model_state_sha256": model_state_sha256(saved["model"])})
            if entries[-1]["sha256"] != checkpoint["sha256"]:
                raise ValueError(f"Checkpoint hash changed before freeze: {row['run_id']} {role}")
    manifest = {"schema_version": 1, "protocol_id": protocol["protocol_id"], "root": "../..",
                "split": "test", "selection_policy": SELECTION_POLICY, "precision": config.training.precision,
                "target_tokens": len(windows) * config.data.context_length,
                "data_identity": protocol["data_identity"], "code_identity": source_identity()["sha256"],
                "checkpoints": entries, "real_test_scored": False}
    if manifest["root"] != "../.." or destination.resolve().parent != (plan["artifacts"]).resolve():
        raise ValueError("Write the freeze manifest at artifacts/final/evaluation_freeze.json")
    write_json(destination, manifest)
    return manifest


def _record_path(output, entry):
    return Path(output) / entry["run_id"] / f"{entry['role']}.json"


def evaluate_frozen(plan, freeze_path, output, device):
    freeze_path = Path(freeze_path)
    manifest = read_json(freeze_path)
    if manifest.get("split") != "test" or not manifest.get("checkpoints"):
        raise ValueError("Freeze manifest does not declare test checkpoints")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    registry_path = plan["artifacts"] / "run_registry.json"
    registry = read_json(registry_path)
    by_id = {row["run_id"]: row for row in registry["runs"]}
    records = []
    for entry in manifest["checkpoints"]:
        destination = _record_path(output, entry)
        checkpoint = inside(plan["root"], entry["path"])
        if destination.exists():
            existing = read_json(destination)
            if (existing.get("checkpoint_sha256") != entry["sha256"] or existing.get("split") != "test"
                    or existing.get("role") != entry["role"]):
                raise ValueError(f"Existing test record does not match the freeze: {destination}")
            records.append(existing)
            continue
        result = evaluate_checkpoint(checkpoint, device=device, precision=manifest["precision"],
                                     split="test", freeze_manifest=freeze_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        write_json(destination, result)
        records.append(result)
    for row in registry["runs"]:
        attached = [record for record in records if record["run_id"] == row["run_id"]]
        if attached:
            row["test_evaluations"] = [{
                "split": "test", "role": record["role"], "ce": record["ce"], "perplexity": record["perplexity"],
                "step": record["step"], "target_tokens": record["target_tokens"],
                "checkpoint_sha256": record["checkpoint_sha256"],
                "model_state_sha256": record["model_state_sha256"],
                "routing_metrics": record.get("routing_metrics"),
            } for record in attached]
    write_json(registry_path, registry)
    write_json(output / "coverage.json", {"records": len(records), "runs": sorted(by_id),
                                          "real_test_scored": True, "device": device})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default="configs/final/study.yaml")
    parser.add_argument("--freeze", default="artifacts/final/evaluation_freeze.json")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output")
    parser.add_argument("--write-freeze", action="store_true",
                        help="Write the checkpoint list without scoring test targets")
    args = parser.parse_args()
    plan = load_plan(args.plan)
    registry = read_json(plan["artifacts"] / "run_registry.json")
    if args.write_freeze:
        manifest = build_freeze(plan, registry, args.freeze)
        print(json.dumps({"wrote": args.freeze, "checkpoints": len(manifest["checkpoints"]),
                          "real_test_scored": False}, indent=2))
        return
    if not args.output:
        raise SystemExit("Test scoring requires --output")
    if not Path(args.freeze).exists():
        raise SystemExit("Freeze manifest is missing. Write it with --write-freeze after every cell is complete.")
    records = evaluate_frozen(plan, args.freeze, args.output, args.device)
    print(json.dumps({"records": len(records), "real_test_scored": True}, indent=2))


if __name__ == "__main__":
    main()
