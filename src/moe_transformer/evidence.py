"""Export traceable milestone figures/tables and audit paired-run protocols."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from .config import load_config
from .plotting import plot_architecture, plot_runs
from .runtime import write_json


def read_run(directory):
    directory = Path(directory)
    return {
        "directory": str(directory.resolve()),
        "config": load_config(directory / "config.yaml").to_dict(),
        "results": json.loads((directory / "results.json").read_text(encoding="utf-8")),
        "evaluations": json.loads((directory / "evaluations.json").read_text(encoding="utf-8")),
    }


def compare_runs(dense, moe):
    """Select only checkpoints available within the common exposure prefix."""
    left, right = dense["results"], moe["results"]
    dc, mc = dense["config"], moe["config"]
    mismatches = []

    def compare(name, a, b):
        if a != b:
            mismatches.append({"field": name, "dense": a, "moe": b})

    compare("data_identity", left["data_identity"], right["data_identity"])
    compare("seed", dc["seed"], mc["seed"])
    for key in ("context_length", "vocab_size"):
        compare("data." + key, dc["data"][key], mc["data"][key])
    for key in ("d_model", "n_heads", "n_layers", "d_ff", "dropout"):
        compare("model." + key, dc["model"][key], mc["model"][key])
    for key in dc["training"]:
        if key != "output_dir":
            compare("training." + key, dc["training"][key], mc["training"][key])
    for key in ("device", "device_name", "precision"):
        compare("environment." + key, left["environment"].get(key), right["environment"].get(key))
    compare("source", left["source"], right["source"])

    common_budget = min(left["token_exposures"], right["token_exposures"])
    candidates = [
        [row for row in run["evaluations"] if 0 < row["token_exposures"] <= common_budget]
        for run in (dense, moe)
    ]
    compare("trained_evaluation_exposures_within_prefix",
            [row["token_exposures"] for row in candidates[0]],
            [row["token_exposures"] for row in candidates[1]])
    relative_flops = abs(right["forward_matmul_flops_per_token"]
                         / left["forward_matmul_flops_per_token"] - 1)
    prefix = None
    if all(candidates):
        best_dense, best_moe = [min(rows, key=lambda row: row["ce"]) for rows in candidates]
        prefix = {
            "token_exposure_budget": common_budget,
            "dense_selected_step": best_dense["step"], "dense_ce": best_dense["ce"],
            "moe_selected_step": best_moe["step"], "moe_ce": best_moe["ce"],
            "moe_minus_dense_ce": best_moe["ce"] - best_dense["ce"],
            "selection": "lowest trained development CE within the common prefix; step 0 excluded",
        }
    controlled_prefix = not mismatches and prefix is not None and relative_flops <= .05
    return {
        "dense_run": dense["directory"], "moe_run": moe["directory"],
        "protocol_mismatches": mismatches,
        "relative_forward_flops_difference": relative_flops,
        "forward_flops_within_five_percent": relative_flops <= .05,
        "matched_prefix": prefix,
        "controlled_prefix_available": controlled_prefix,
        "controlled_completed_endpoint": controlled_prefix
        and left["token_exposures"] == right["token_exposures"]
        and left["status"] == right["status"] == "complete",
    }


def model_id(config):
    if config["model"]["model_type"] == "dense":
        return "D1"
    if (config["model"]["num_experts"], config["model"]["top_k"]) != (4, 1):
        return f"MoE E{config['model']['num_experts']} top-{config['model']['top_k']}"
    if config["moe"]["balance_policy"] == "scheduled":
        return "M6"
    if config["moe"]["balance_policy"] == "zero":
        return "M4"
    return "M1" if config["moe"]["alpha_start"] == .01 else "MoE fixed"


def export_evidence(run_dirs, output, purpose="experiment"):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    runs = [read_run(path) for path in run_dirs]
    plot_runs(run_dirs, output)
    plot_architecture(runs[0]["config"], output)
    comparisons = [compare_runs(dense, moe) for dense in runs for moe in runs
                   if dense["config"]["model"]["model_type"] == "dense"
                   and moe["config"]["model"]["model_type"] == "moe"]
    write_json(output / "runs.json", {"purpose": purpose, "runs": runs})
    write_json(output / "comparisons.json", comparisons)
    rows = []
    for run in runs:
        result, config = run["results"], run["config"]
        rows.append({
            "model_id": model_id(config), "status": result["status"], "purpose": purpose,
            "seed": result["seed"], "parameters": result["parameters"],
            "planned_steps": result["planned_steps"], "completed_steps": result["completed_steps"],
            "token_exposures": result["token_exposures"],
            "selected_checkpoint_step": result["selected_checkpoint_step"],
            "dev_ce": result["dev_ce"], "dev_perplexity": result["dev_perplexity"],
            "forward_flops_per_token": result["forward_matmul_flops_per_token"],
            "tokens_per_second": result["session_profile_tokens_per_second"],
            "peak_cuda_memory_bytes": result["peak_training_cuda_memory_bytes"],
            "training_seconds": result["training_seconds"],
            "device": result["environment"]["device"],
            "device_name": result["environment"]["device_name"],
            "precision": result["environment"]["precision"],
            "data_identity": result["data_identity"], "code_identity": result["code_identity"],
            "run_directory": run["directory"],
        })
    with (output / "results.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Milestone evidence", "", f"Packet purpose: **{purpose}**.", "",
             "| Model | Status | Parameters | Exposures | Dev CE | Dev PPL | FLOPs/token | Tokens/s | GPU MiB |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        throughput = row["tokens_per_second"]
        memory = row["peak_cuda_memory_bytes"]
        speed = f"{throughput:.1f}" if throughput is not None else "unmeasured"
        gpu = f"{memory / 2**20:.1f}" if memory is not None else "unmeasured"
        lines.append(f"| {row['model_id']} | {row['status']} | {row['parameters']:,} | "
                     f"{row['token_exposures']:,} | {row['dev_ce']:.6f} | {row['dev_perplexity']:.6f} | "
                     f"{row['forward_flops_per_token']:,} | {speed} | {gpu} |")
    lines += ["", "The CSV and runs.json retain unrounded values and run/configuration identities. "
              "CE/PPL exclude routing penalties. Null timing/memory values are unmeasured.", "",
              "## Comparison interpretation", ""]
    if purpose == "implementation-check":
        lines += ["Partial/synthetic runs in this packet demonstrate implementation behavior; "
                  "they do not establish MoE or scheduling improvements.", ""]
    for comparison in comparisons:
        if comparison["controlled_completed_endpoint"] and purpose == "experiment":
            delta = comparison["matched_prefix"]["moe_minus_dense_ce"]
            lines.append(f"Matched completed-budget MoE minus D1 CE: {delta:+.6f}. "
                         "This is single-seed evidence, not a robustness claim.")
        else:
            fields = ", ".join(item["field"] for item in comparison["protocol_mismatches"])
            lines.append("No controlled completed-endpoint claim for this pair. "
                         f"Protocol differences: {fields or 'none'}; "
                         "budget/status and any matched-prefix metrics are in comparisons.json.")
    if not comparisons:
        lines.append("No dense/MoE pair is present; comparative conclusions remain pending.")
    lines += ["", "Expert-use figures summarize development assignments at the labeled checkpoints. "
              "Step 0 on learning curves is diagnostic initialization. The final-test split is unevaluated.", ""]
    (output / "findings.md").write_text("\n".join(lines), encoding="utf-8")
    manifest = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(output.iterdir()) if path.is_file()}
    write_json(output / "artifact_manifest.json", manifest)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--output", required=True, help="New evidence directory")
    parser.add_argument("--purpose", choices=("experiment", "implementation-check"), default="experiment")
    args = parser.parse_args()
    print(export_evidence(args.runs, args.output, args.purpose))


if __name__ == "__main__":
    main()
