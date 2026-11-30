"""Collect traceable development results; never evaluate or select on real test data."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from moe_transformer.evaluate import evaluate_checkpoint
from moe_transformer.runtime import write_json
from scripts.final_study import (CORE, collect_registry, comparison_audit, digest,
                                 inside, load_plan, read_json, write_csv)


def resource_report(registry):
    observations = [row for row in registry["runs"] if row["completed_steps"] > 0
                    and row.get("elapsed_seconds")]
    rates = {}
    for model in {row["model_id"] for row in observations}:
        rates[model] = statistics.median(row["elapsed_seconds"] / row["completed_steps"]
                                        for row in observations if row["model_id"] == model)
    # Historical T4 internal elapsed times; excludes installation/transfers and
    # some startup/final-save costs. This is an estimate, never a stopping rule.
    historical = {"D1": 134.278246 / 5000, "M1": 262.295430 / 5000}
    remaining = []
    for row in registry["runs"]:
        rate = rates.get(row["model_id"], rates.get("M1", historical["M1"]))
        if row["model_id"] == "D1":
            rate = rates.get("D1", historical["D1"])
        remaining.append({"run_id": row["run_id"], "owner": row["owner"],
                          "remaining_updates": row["planned_steps"] - row["completed_steps"],
                          "estimated_internal_seconds": max(0, row["planned_steps"] - row["completed_steps"])*rate,
                          "rate_source": "observed" if row["model_id"] in rates else "historical_or_reference_proxy"})
    return {"scope_cells": len(registry["runs"]), "automatic_scope_reduction": False,
            "estimate_only": True, "observed_seconds_per_update": rates, "remaining": remaining,
            "remaining_internal_seconds_with_25_percent_margin": 1.25*sum(row["estimated_internal_seconds"] for row in remaining),
            "excluded_or_unmeasured": ["installation", "uploads/downloads", "initial evaluation",
                                       "some checkpoint overhead", "debugging", "analysis/profiling"],
            "warning": "Eight-expert/top-2 runtime may exceed the reference proxy. No work is cut automatically."}


def flat_results(registry):
    keys = ("run_id", "model_id", "seed", "owner", "status", "planned_steps", "completed_steps",
            "token_exposures", "endpoint_dev_ce", "endpoint_dev_perplexity", "best_dev_ce",
            "best_dev_perplexity", "selected_checkpoint_step", "evaluated_target_tokens",
            "parameters", "forward_matmul_flops_per_token", "training_seconds", "elapsed_seconds",
            "session_profile_tokens_per_second", "peak_allocated_cuda_memory_bytes")
    return [{key: row.get(key) for key in keys} for row in registry["runs"]]


def preliminary_hypotheses(registry, audit):
    rows = []
    for first, second in (("M1", "D1"), ("M1", "M4"), ("M6", "M1"), ("M6", "M5")):
        pairs = [row for row in audit if row["first"] == first and row["second"] == second
                 and row["controlled_completed_pair"]]
        values = [row["first_minus_second_endpoint_dev_ce"] for row in pairs]
        if values:
            rows.append({"first": first, "second": second, "split": "dev", "policy": "endpoint",
                         "paired_seeds": [row["seed"] for row in pairs], "n": len(values),
                         "mean_ce_difference": statistics.mean(values),
                         "sample_sd_ce_difference": statistics.stdev(values) if len(values) > 1 else None,
                         "per_seed_ce_differences": values})
    return rows


def make_figures(registry, logs, output):
    from moe_transformer.plotting import plt, _save_figure
    output.mkdir(parents=True, exist_ok=True)
    observed = [row for row in registry["runs"] if row.get("evaluations")]
    if not observed:
        return
    figure, axis = plt.subplots(figsize=(8, 4.6), layout="constrained")
    for row in observed:
        points = row["evaluations"]
        axis.plot([p["token_exposures"]/1e6 for p in points], [p["ce"] for p in points],
                  label=f"{row['run_id']} ({row['status']})", linewidth=1.2)
    axis.set(xlabel="Training target-token exposures (millions)", ylabel="Development CE (nats/token)")
    axis.grid(alpha=.2)
    axis.legend(fontsize=7, ncol=2)
    _save_figure(figure, output / "development_learning")
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for row in observed:
        if row["model_id"] not in ("M1", "M4", "M5", "M6") or row["seed"] != 0:
            continue
        entries = logs.get(row["run_id"], [])
        if entries:
            axes[0].plot([p["step"] for p in entries], [p["alpha"] for p in entries], label=row["model_id"])
        for layer in ("layer_2", "layer_4"):
            points = [p for p in row["evaluations"] if p["step"] > 0 and layer in p.get("routing_metrics", {})]
            if points:
                axes[1].plot([p["step"] for p in points],
                             [p["routing_metrics"][layer]["normalized_entropy"] for p in points],
                             label=f"{row['model_id']} {layer}")
    axes[0].set(xlabel="Completed optimizer updates", ylabel="Applied balancing coefficient")
    axes[1].set(xlabel="Completed optimizer updates", ylabel="Normalized aggregate assignment entropy", ylim=(0, 1.02))
    for axis in axes:
        if axis.lines:
            axis.legend(fontsize=7)
        axis.grid(alpha=.2)
    _save_figure(figure, output / "balancing_and_routing")


def reusable_dev_verification(plan, owner, selected):
    """Re-exporting tables must not erase a valid prior GPU acceptance record."""
    previous_path = plan["artifacts"] / owner / "completion.json"
    if not previous_path.exists() or not all(row["status"] == "complete" for row in selected):
        return []
    previous = read_json(previous_path)
    if previous.get("experimental_acceptance") != "passed":
        return []
    collection = inside(plan["root"], previous["collection"])
    manifest_path, records_path = collection / "artifact_manifest.json", collection / "dev_reproduction.json"
    if not manifest_path.exists() or not records_path.exists():
        return []
    expected_hash = read_json(manifest_path).get("dev_reproduction.json")
    if hashlib.sha256(records_path.read_bytes()).hexdigest() != expected_hash:
        return []
    records = read_json(records_path)
    by_key = {(row["run_id"], row["role"]): row for row in records if row["passed"]}
    chosen = []
    for row in selected:
        for role, checkpoint in row["checkpoints"].items():
            record = by_key.get((row["run_id"], role))
            if (not record or record["actual"]["checkpoint_sha256"] != checkpoint["sha256"]
                    or record["actual"]["step"] != checkpoint["step"]):
                return []
            chosen.append(record)
    return chosen


def collect(plan, output, owner="person1", verify_dev=False, device="cpu"):
    registry, logs = collect_registry(plan)
    output = Path(output).resolve()
    inputs = {"registry_sha256": digest(registry), "source_logs_sha256": digest(logs),
              "verify_dev": verify_dev, "verification_owner": owner if verify_dev else None,
              "verification_device": device if verify_dev else None}
    if output.exists():
        previous = output / "inputs.json"
        manifest_path = output / "artifact_manifest.json"
        if previous.exists() and read_json(previous) == inputs and manifest_path.exists():
            manifest = read_json(manifest_path)
            if all((output / name).is_file() and hashlib.sha256((output / name).read_bytes()).hexdigest() == value
                   for name, value in manifest.items()):
                print(f"Verified identical collection already exists: {output}")
                return registry
        raise FileExistsError(f"Use a new collection output directory; evidence is preserved: {output}")
    output.mkdir(parents=True)
    write_json(output / "inputs.json", inputs)
    audit = comparison_audit(registry)
    write_json(output / "runs.json", registry)
    write_json(output / "comparisons.json", audit)
    if any(row["issues"] for row in audit):
        raise ValueError("Unexpected comparison differences; inspect comparisons.json")
    write_json(output / "resource_report.json", resource_report(registry))
    write_json(output / "preliminary_hypotheses.json", preliminary_hypotheses(registry, audit))
    write_csv(output / "results.csv", flat_results(registry))
    for run_id, entries in logs.items():
        directory = output / "merged_logs"
        directory.mkdir(exist_ok=True)
        (directory / f"{run_id}.jsonl").write_text("".join(json.dumps(p)+"\n" for p in entries), encoding="utf-8")
    selected = [row for row in registry["runs"] if row["owner"] == owner]
    verification = [] if verify_dev else reusable_dev_verification(plan, owner, selected)
    if verify_dev:
        for row in registry["runs"]:
            if row["owner"] != owner or row["status"] != "complete":
                continue
            config = plan["configs"][row["run_id"]]
            for role, checkpoint in row["checkpoints"].items():
                result = evaluate_checkpoint(plan["root"] / checkpoint["path"], config.data.output_dir,
                                             device=device, precision=config.training.precision)
                expected = row["endpoint_dev_ce"] if role == "endpoint" else row["best_dev_ce"]
                passed = (abs(result["ce"] - expected) <= 1e-5
                          and result["step"] == checkpoint["step"]
                          and result["seed"] == row["seed"]
                          and result["model_id"] == row["model_id"]
                          and result["role"] == role
                          and result["checkpoint_sha256"] == checkpoint["sha256"])
                verification.append({"run_id": row["run_id"], "role": role, "passed": passed,
                                     "expected_ce": expected, "actual": result})
                if not passed:
                    write_json(output / "dev_reproduction.json", verification)
                    raise ValueError(f"Development reproduction failed: {row['run_id']} {role}")
    write_json(output / "dev_reproduction.json", verification)
    make_figures(registry, logs, output / "figures")
    complete = all(row["status"] == "complete" for row in selected)
    reproduced = complete and len(verification) == 2*len(selected)
    completion = {"owner": owner, "implementation_ready": True,
                  "experimental_acceptance": "passed" if reproduced else "pending",
                  "complete_assigned_cells": sum(row["status"] == "complete" for row in selected),
                  "assigned_cells": len(selected), "real_test_scored": False,
                  "remaining_cells": [row["run_id"] for row in selected if row["status"] != "complete"],
                  "automatic_scope_reduction": False,
                  "dev_reproduction_mode": "fresh" if verify_dev else "reused_hash_verified" if verification else "pending",
                  "collection": output.relative_to(plan["root"]).as_posix() if output.is_relative_to(plan["root"]) else str(output)}
    write_json(output / "completion.json", completion)
    write_json(plan["artifacts"] / owner / "completion.json", completion)
    write_json(plan["artifacts"] / owner / "resource_plan.json", resource_report(registry))
    lines = ["# Development evidence", "", "Primary policy: fixed training endpoint; best-development metrics are separate.",
             "No real test targets were scored by this workflow.", "", f"{completion['complete_assigned_cells']}/{len(selected)} assigned cells complete.",
             "", "See results.csv, preliminary_hypotheses.json, comparisons.json, raw merged logs and figures.",
             "Single-seed balancing comparisons are preliminary. Full multi-seed/final-test conclusions belong to Part B."]
    (output / "findings.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    manifest = {p.relative_to(output).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(output.rglob("*")) if p.is_file()}
    write_json(output / "artifact_manifest.json", manifest)
    print(json.dumps(completion, indent=2))
    return registry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default="configs/final/study.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--owner", choices=("person1", "person2"), default="person1")
    parser.add_argument("--verify-dev", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    collect(load_plan(args.plan), args.output, args.owner, args.verify_dev, args.device)


if __name__ == "__main__":
    main()
