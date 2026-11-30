"""Small final-study manifest and evidence helpers, outside the frozen package.

No function in this module changes the experiment scope in response to a clock,
estimate, hardware error, or missing run. Only an explicitly amended plan can do so.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import socket

import yaml

from moe_transformer.config import load_config, save_config
from moe_transformer.data import sha256_file, validate_processed_data
from moe_transformer.model import build_model
from moe_transformer.runtime import environment, forward_flops, source_identity, write_json
from moe_transformer.train import comparable_config


CORE = ("D1", "M1", "M4", "M5", "M6")
ALL_CELLS = {(model, seed) for model in CORE for seed in (0, 1, 2)} | {
    (model, 0) for model in ("D2", "M2", "M3")}
PAIRS = (("M1", "D1"), ("M1", "M4"), ("M6", "M1"),
         ("M6", "M5"), ("M2", "M1"), ("M3", "M1"), ("M3", "D2"))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def inside(root, path):
    root = Path(root).resolve()
    result = (root / path).resolve()
    if not result.is_relative_to(root):
        raise ValueError(f"Path escapes project root: {path}")
    return result


def relative(root, path):
    return inside(root, path).relative_to(Path(root).resolve()).as_posix()


def relocated_path(root, value):
    """Resolve exported relative paths or an old run path after ZIP transfer."""
    value = str(value).replace("\\", "/")
    candidate = Path(value)
    if candidate.is_absolute() and candidate.is_relative_to(Path(root).resolve()):
        return inside(root, candidate)
    if "/runs/" in value:
        value = "runs/" + value.rsplit("/runs/", 1)[1]
    return inside(root, value)


def expected_owner(model, seed):
    return "person1" if model in ("D1", "M1") or (model in CORE and seed == 0) else "person2"


def load_plan(path="configs/final/study.yaml"):
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = (path.parent / raw.get("project_root", "../..")).resolve()
    if raw.get("schema_version") != 1 or not raw.get("protocol_id"):
        raise ValueError("Study requires schema_version 1 and protocol_id")
    cells = raw.get("runs", [])
    keys = [(row["model_id"], row["seed"]) for row in cells]
    ids = [row["run_id"] for row in cells]
    if len(set(keys)) != len(keys) or len(set(ids)) != len(ids):
        raise ValueError("Duplicate model/seed or run_id in study")
    amendment = raw.get("human_scope_decision")
    if set(keys) != ALL_CELLS:
        if not (isinstance(amendment, dict) and amendment.get("approved_by")
                and amendment.get("instruction") and set(keys) < ALL_CELLS):
            raise ValueError("Full 18-cell scope required; reductions need an explicit recorded human decision")
    configs = {}
    for row in cells:
        model, seed = row["model_id"], row["seed"]
        if row["owner"] != expected_owner(model, seed) or row["run_id"] != f"{model}_seed{seed}":
            raise ValueError(f"Incorrect owner or run_id: {row}")
        if not row["group"].replace("_", "").isalnum():
            raise ValueError("Group must be a simple directory name")
        config = load_config(inside(root, row["config"]))
        config.seed = seed
        config.data.output_dir = str(inside(root, config.data.output_dir))
        config.training.output_dir = str(inside(root, config.training.output_dir))
        config.validate()
        if not 0 < raw["pilot_steps"] < config.training.max_steps:
            raise ValueError("Pilot must be a prefix of the unchanged horizon")
        if raw.get("study_kind", "final") == "final":
            if (config.training.max_steps != 5000 or config.training.micro_batch_size != 16
                    or config.training.gradient_accumulation_steps != 2
                    or config.training.eval_interval != 500 or config.training.precision != "fp16"
                    or config.data.context_length != 128 or raw["pilot_steps"] != 200):
                raise ValueError("Final budget, batch, precision, or evaluation protocol changed")
        elif raw.get("study_kind") != "implementation-check" or config.data.dataset_id != "synthetic":
            raise ValueError("Implementation-check plans must use synthetic data")
        configs[row["run_id"]] = config
    common_reference = None
    for config in configs.values():
        common = copy.deepcopy(comparable_config(config))
        common.pop("seed")
        for field in ("model_type", "num_experts", "top_k", "dense_ffn_widths"):
            common["model"].pop(field)
        for field in ("balance_policy", "alpha_start", "alpha_end"):
            common["moe"].pop(field)
        if common_reference is None:
            common_reference = common
        elif common != common_reference:
            raise ValueError("An undeclared common training/data/backbone setting differs between cells")
    # A typo must not turn an intended ablation into a different experiment.
    for row in cells:
        config, model = configs[row["run_id"]], row["model_id"]
        m, moe = config.model, config.moe
        if m.model_type != ("dense" if model.startswith("D") else "moe"):
            raise ValueError(f"Wrong model type for {model}")
        if model == "D2":
            if m.dense_ffn_widths != [m.d_ff, 2*m.d_ff, m.d_ff, 2*m.d_ff]:
                raise ValueError("D2 must widen only blocks 2 and 4")
        elif m.dense_ffn_widths is not None:
            raise ValueError(f"Unexpected dense width override for {model}")
        if m.num_experts != (8 if model == "M2" else 4) or m.top_k != (2 if model == "M3" else 1):
            raise ValueError(f"Wrong E/k for {model}")
        if model.startswith("M"):
            policy = "zero" if model == "M4" else "scheduled" if model == "M6" else "fixed"
            alpha = 0.001 if model == "M5" else 0.0 if model == "M4" else 0.01
            if (moe.balance_policy != policy or moe.alpha_start != alpha
                    or moe.alpha_end != .001 or moe.z_loss_coefficient != .001):
                raise ValueError(f"Wrong balancing/z-loss specification for {model}")
    return {"path": path, "root": root, "raw": raw, "cells": cells, "configs": configs,
            "artifacts": inside(root, raw["artifacts_dir"]),
            "runs_root": inside(root, raw["runs_dir"])}


def portable_config(config, root):
    value = copy.deepcopy(config.to_dict())
    value["data"]["output_dir"] = relative(root, value["data"]["output_dir"])
    value["training"]["output_dir"] = relative(root, value["training"]["output_dir"])
    return value


def frozen_record(path, value):
    """Keep immutable identities unchanged, including after moving the project."""
    if Path(path).exists():
        if read_json(path) != value:
            raise ValueError(f"Frozen identity differs: {path}. Use the original implementation/protocol.")
    else:
        write_json(path, value)


def prepare_protocol(plan):
    root, artifacts = plan["root"], plan["artifacts"]
    configs = plan["configs"]
    data_dirs = {config.data.output_dir for config in configs.values()}
    if len(data_dirs) != 1:
        raise ValueError("All cells must use one frozen processed dataset")
    data_dir = Path(next(iter(data_dirs)))
    metadata = validate_processed_data(data_dir)
    data_identity = sha256_file(data_dir / "metadata.json")
    expected = plan["raw"].get("data_identity")
    if expected and expected != data_identity:
        raise ValueError("Prepared data identity differs from the final plan")
    code = source_identity()
    protocol = {
        "schema_version": 1, "protocol_id": plan["raw"]["protocol_id"],
        "plan_sha256": digest(plan["raw"]), "data_identity": data_identity,
        "code_identity": code["sha256"], "scope": [row["run_id"] for row in plan["cells"]],
        "config_digests": {key: digest(portable_config(value, root)) for key, value in configs.items()},
        "primary_checkpoint": "endpoint_5000", "secondary_checkpoint": "best_dev",
        "test_evaluation": "person2_after_checkpoint_freeze",
        "automatic_scope_reduction": False,
    }
    frozen_record(artifacts / "protocol.json", protocol)
    source_dir = artifacts / "source"
    source_dir.mkdir(parents=True, exist_ok=True)
    import moe_transformer
    for name, expected_hash in code["files"].items():
        original = Path(moe_transformer.__file__).parent / name
        dest = source_dir / name
        if dest.exists() and sha256_file(dest) != expected_hash:
            raise ValueError(f"Frozen source snapshot differs: {dest}")
        if not dest.exists():
            dest.write_bytes(original.read_bytes())
    frozen_record(artifacts / "source_manifest.json", {"sha256": code["sha256"], "files": code["files"]})
    for run_id, config in configs.items():
        path = artifacts / "resolved_configs" / f"{run_id}.yaml"
        # Store portable paths; the runner resolves them relative to the checkout.
        value = portable_config(config, root)
        if path.exists():
            if yaml.safe_load(path.read_text(encoding="utf-8")) != value:
                raise ValueError(f"Resolved configuration changed: {run_id}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
    audit = {key: value for key, value in metadata.items() if key != "story_ids"}
    audit.update(data_identity=data_identity, story_hashes_disjoint=True,
                 real_test_scored=False, data_directory=relative(root, data_dir))
    frozen_record(artifacts / "validation" / "data_audit.json", audit)
    return protocol


def freeze_training_environment(plan, device):
    config = next(iter(plan["configs"].values()))
    env = environment(device, config.training.precision)
    if plan["raw"].get("study_kind", "final") == "final":
        if device.type != "cuda" or "T4" not in env["device_name"]:
            raise ValueError("Final training requires the designated Colab T4 CUDA runtime; scope is unchanged")
    stable = {key: env[key] for key in ("python", "device", "device_name", "precision", "versions")}
    frozen_record(plan["artifacts"] / "training_environment.json", stable)
    return env


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or sorted(set().union(*(row.keys() for row in rows)))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def model_cost_audit(plan):
    records = {}
    for cell in plan["cells"]:
        model_id = cell["model_id"]
        if model_id in records:
            continue
        config = plan["configs"][cell["run_id"]]
        model = build_model(config)
        records[model_id] = {"parameters": model.unique_parameter_count(),
                             "forward_matmul_flops_per_token": forward_flops(config)}
        if records[model_id]["parameters"] >= 20_000_000:
            raise ValueError(f"Parameter limit exceeded: {model_id}")
    for sparse, dense in (("M1", "D1"), ("M3", "D2")):
        if sparse in records and dense in records:
            gap = abs(records[sparse]["forward_matmul_flops_per_token"] /
                      records[dense]["forward_matmul_flops_per_token"] - 1)
            if gap > .05:
                raise ValueError(f"Forward-compute control differs by more than 5%: {sparse}/{dense}")
    return records


def attempt_lineage(plan, directory):
    """Follow authoritative saved parents, ignoring unrelated failed attempts."""
    chain, seen = [], set()
    while directory is not None:
        directory = inside(plan["root"], directory)
        if directory in seen:
            raise ValueError("Resume lineage cycle")
        seen.add(directory)
        result = read_json(directory / "results.json")
        chain.append((directory, result))
        parent = result.get("parent_checkpoint")
        directory = relocated_path(plan["root"], parent).parent if parent else None
        if directory and not directory.is_relative_to(plan["runs_root"]):
            raise ValueError("Resume parent belongs to a different study")
    return list(reversed(chain))


def activity_is_live(path):
    if not path.exists():
        return False
    value = read_json(path)
    if value.get("state") != "running" or value.get("host") != socket.gethostname():
        return False
    pid = value.get("pid")
    if type(pid) is not int or pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if os.name == "posix":  # Colab: signal 0 queries existence without signaling.
        try:
            os.kill(pid, 0)
            return True
        except (ProcessLookupError, PermissionError):
            return False
    return False


def collect_cell(plan, cell):
    config, root = plan["configs"][cell["run_id"]], plan["root"]
    directory = plan["runs_root"] / cell["group"] / cell["model_id"]
    row = {**cell, "config": portable_config(config, root), "status": "missing", "issues": [],
           "planned_steps": config.training.max_steps, "completed_steps": 0,
           "token_exposures": 0, "attempts": [], "checkpoints": {}, "evaluations": []}
    attempts = sorted(directory.glob("attempt_*"))
    running = activity_is_live(directory / "activity.json")
    saved = [path for path in attempts if (path / "last.pt").exists()]
    if not saved:
        if attempts:
            row["status"] = "failed"
        if running:
            row["status"] = "running"
        return row, []
    latest = saved[-1]
    if not (latest / "results.json").exists():
        row.update(status="resumable", latest_attempt=relative(root, latest))
        row["issues"].append("Checkpoint exists; rerun the stage to restore interrupted JSON exports")
        return row, []
    result = read_json(latest / "results.json")
    if comparable_config(load_config(latest / "config.yaml")) != comparable_config(config):
        raise ValueError(f"Saved configuration differs: {cell['run_id']}")
    if result["code_identity"] != source_identity()["sha256"]:
        raise ValueError(f"Saved source identity differs: {cell['run_id']}")
    if result["data_identity"] != sha256_file(Path(config.data.output_dir) / "metadata.json"):
        raise ValueError(f"Saved data identity differs: {cell['run_id']}")
    chain = attempt_lineage(plan, latest)
    updates = {}
    for path, segment in chain:
        if (comparable_config(load_config(path / "config.yaml")) != comparable_config(config)
                or segment["data_identity"] != result["data_identity"]
                or segment["code_identity"] != result["code_identity"]):
            raise ValueError(f"Parent attempt differs from the declared run: {path}")
        row["attempts"].append(relative(root, path))
        log = path / "train.jsonl"
        if not log.exists():
            raise ValueError(f"Missing parent update log: {log}")
        for line in log.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            step = entry["step"]
            if step > segment["completed_steps"]:
                continue  # Unsaved post-checkpoint work is replayed after a disconnect.
            if step in updates and updates[step] != entry:
                raise ValueError(f"Conflicting duplicate update {step}: {cell['run_id']}")
            updates[step] = entry
    completed = result["completed_steps"]
    if sorted(updates) != list(range(1, completed + 1)):
        raise ValueError(f"Gap in successful updates: {cell['run_id']}")
    tokens_per_update = config.training.micro_batch_size * config.training.gradient_accumulation_steps * config.data.context_length
    if result["token_exposures"] != completed * tokens_per_update:
        raise ValueError("Exposure budget does not match successful updates")
    expected_evals = {0, plan["raw"]["pilot_steps"]} | set(range(
        config.training.eval_interval, completed + 1, config.training.eval_interval))
    expected_evals = {step for step in expected_evals if step <= completed} | {completed}
    history = read_json(latest / "evaluations.json")
    if {point["step"] for point in history} != expected_evals:
        raise ValueError(f"Evaluation opportunities changed: {cell['run_id']}")
    trained = [point for point in history if point["step"] > 0]
    selected = min(trained, key=lambda point: (point["ce"], point["step"]))
    if (selected["step"] != result["selected_checkpoint_step"]
            or abs(selected["ce"] - result["dev_ce"]) > 1e-8):
        raise ValueError("Saved best checkpoint selection differs from trained dev history")
    peaks = [segment.get("peak_training_cuda_memory_bytes") for _, segment in chain]
    row.update(status="complete" if completed == config.training.max_steps and result["status"] == "complete" else "partial",
               completed_steps=completed, token_exposures=result["token_exposures"],
               latest_attempt=relative(root, latest), source_identity=result["code_identity"],
               data_identity=result["data_identity"], environment=result["environment"],
               parameters=result["parameters"], forward_matmul_flops_per_token=result["forward_matmul_flops_per_token"],
               endpoint_dev_ce=result["final_dev_ce"], endpoint_dev_perplexity=result["final_dev_perplexity"],
               best_dev_ce=result["dev_ce"], best_dev_perplexity=result["dev_perplexity"],
               selected_checkpoint_step=result["selected_checkpoint_step"],
               evaluated_target_tokens=history[-1]["target_tokens"],
               training_seconds=result["training_seconds"], elapsed_seconds=result["elapsed_seconds"],
               session_profile_tokens_per_second=result["session_profile_tokens_per_second"],
               peak_allocated_cuda_memory_bytes=max((peak for peak in peaks if peak is not None), default=None),
               evaluations=history)
    for role, filename in (("endpoint", "last.pt"), ("best_dev", "best.pt")):
        checkpoint = latest / filename
        if not checkpoint.exists():
            row["status"] = "resumable"
            row["issues"].append(f"Missing {filename}; rerun stage for checkpoint export recovery")
        else:
            row["checkpoints"][role] = {"path": relative(root, checkpoint), "sha256": sha256_file(checkpoint),
                                        "step": completed if role == "endpoint" else selected["step"]}
    if running and completed < config.training.max_steps:
        row["status"] = "running"
    return row, [updates[step] for step in sorted(updates)]


def collect_registry(plan):
    rows, logs = [], {}
    for cell in plan["cells"]:
        row, updates = collect_cell(plan, cell)
        rows.append(row)
        if updates:
            logs[cell["run_id"]] = updates
    registry = {"schema_version": 1, "protocol_id": plan["raw"]["protocol_id"], "root": "../..",
                "plan": relative(plan["root"], plan["path"]), "automatic_scope_reduction": False,
                "runs": rows}
    old_path = plan["artifacts"] / "run_registry.json"
    if old_path.exists():
        old = read_json(old_path)
        evaluation_records = {row["run_id"]: row.get("test_evaluations") for row in old["runs"]}
        for row in rows:
            if evaluation_records.get(row["run_id"]):
                row["test_evaluations"] = evaluation_records[row["run_id"]]
    write_json(old_path, registry)
    return registry, logs


def comparison_audit(registry):
    by_key = {(row["model_id"], row["seed"]): row for row in registry["runs"]}
    output = []
    for first, second in PAIRS:
        seeds = sorted({seed for model, seed in by_key if model == first}
                       & {seed for model, seed in by_key if model == second})
        for seed in seeds:
            left, right = by_key[first, seed], by_key[second, seed]
            issues, differences = [], []
            a, b = copy.deepcopy(left["config"]), copy.deepcopy(right["config"])
            for value in (a, b):
                value["training"].pop("output_dir", None)
                value["data"].pop("output_dir", None)
            allowed = {"model.model_type", "moe.balance_policy", "moe.alpha_start", "moe.alpha_end"}
            if {first, second} == {"M2", "M1"}:
                allowed.add("model.num_experts")
            if {first, second} == {"M3", "M1"}:
                allowed.add("model.top_k")
            if {first, second} == {"M3", "D2"}:
                allowed |= {"model.top_k", "model.dense_ffn_widths"}
            for section in a:
                fields = a[section] if isinstance(a[section], dict) else {"": a[section]}
                for field, value in fields.items():
                    key = f"{section}.{field}" if field else section
                    other = b[section][field] if field else b[section]
                    if value != other:
                        differences.append(key)
                        if key not in allowed:
                            issues.append(key)
            complete = left["status"] == right["status"] == "complete"
            if complete:
                for field in ("data_identity", "source_identity", "token_exposures"):
                    if left[field] != right[field]:
                        issues.append(field)
                for field in ("device", "device_name", "precision", "python", "versions"):
                    if left["environment"].get(field) != right["environment"].get(field):
                        issues.append("environment."+field)
                if [p["step"] for p in left["evaluations"]] != [p["step"] for p in right["evaluations"]]:
                    issues.append("evaluation_opportunities")
            gap = None
            if complete:
                gap = abs(left["forward_matmul_flops_per_token"] / right["forward_matmul_flops_per_token"] - 1)
                if {first, second} in ({"M1", "D1"}, {"M3", "D2"}) and gap > .05:
                    issues.append("forward_compute_match")
            output.append({"first": first, "second": second, "seed": seed,
                           "intentional_config_differences": differences, "issues": issues,
                           "completed_pair": complete, "controlled_completed_pair": complete and not issues,
                           "relative_forward_flops_difference": gap,
                           "first_minus_second_endpoint_dev_ce": left["endpoint_dev_ce"] - right["endpoint_dev_ce"] if complete else None})
    return output
