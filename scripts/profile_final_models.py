"""Practical update benchmark on in-memory copies. Experiment checkpoints are not modified."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from moe_transformer.config import _construct
from moe_transformer.data import DeterministicBatcher, TokenWindows, sha256_file
from moe_transformer.model import build_model
from moe_transformer.runtime import environment, load_checkpoint, select_device, source_identity, write_json
from moe_transformer.schedules import balancing_coefficient, cosine_learning_rate
from moe_transformer.train import comparable_config, make_optimizer, training_update
from scripts.final_study import inside, load_plan, read_json, write_csv


STUDY_WARMUP = 20
STUDY_TIMED = 100
STUDY_REPEATS = 3
PAIRS = (("D1", "M1"), ("D2", "M3"), ("M2", "M1"))


def fixed_controls(config):
    """Last successful training update uses zero-based index 4999 on the frozen horizon."""
    total = config.training.max_steps
    index = total - 1
    training = config.training
    return {"update_index": index,
            "learning_rate": cosine_learning_rate(index, total, training.warmup_steps,
                                                  training.peak_learning_rate, training.min_learning_rate),
            "alpha": balancing_coefficient(index, total, config.moe.balance_policy,
                                           config.moe.alpha_start, config.moe.alpha_end)}


def _move_optimizer(optimizer, device):
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def load_copy(checkpoint, device):
    """Load model and Adam state into new objects. The checkpoint file is only read."""
    before = sha256_file(checkpoint)
    saved = load_checkpoint(checkpoint)
    if sha256_file(checkpoint) != before:
        raise RuntimeError(f"Checkpoint changed while reading: {checkpoint}")
    config = _construct(saved["config"])
    model = build_model(config).to(device)
    model.load_state_dict(saved["model"])
    model.train()
    optimizer = make_optimizer(model, config)
    if "optimizer" not in saved:
        raise ValueError("Benchmark requires last.pt optimizer state; best.pt is evaluation-only")
    optimizer.load_state_dict(saved["optimizer"])
    _move_optimizer(optimizer, device)
    return model, optimizer, config, before


def _scaler(config, device):
    return torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and config.training.precision == "fp16")


def _one_update(model, optimizer, scaler, batcher, config, device, controls):
    for group in optimizer.param_groups:
        group["lr"] = controls["learning_rate"]
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    _, _, attempt = training_update(model, optimizer, scaler, batcher, config, device, controls["alpha"])
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter() - started, attempt


def benchmark_checkpoint(checkpoint, device, warmup, timed_updates, repeats, precision_override=None):
    checkpoint = Path(checkpoint)
    before = sha256_file(checkpoint)
    model, optimizer, config, _ = load_copy(checkpoint, device)
    if precision_override:
        config.training.precision = precision_override
    controls = fixed_controls(config)
    windows = TokenWindows(Path(config.data.output_dir) / "train.npy", config.data.context_length)
    batcher = DeterministicBatcher(windows, config.training.micro_batch_size, config.seed)
    scaler = _scaler(config, device)
    for _ in range(warmup):
        _one_update(model, optimizer, scaler, batcher, config, device, controls)
    raw, retries = [], 0
    tokens = config.training.micro_batch_size * config.training.gradient_accumulation_steps * config.data.context_length
    for repeat in range(repeats):
        durations = []
        block_retries = 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        for _ in range(timed_updates):
            duration, attempt = _one_update(model, optimizer, scaler, batcher, config, device, controls)
            durations.append(duration)
            block_retries += attempt
        elapsed = sum(durations)
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        raw.append({"repeat": repeat, "updates": timed_updates, "seconds": elapsed,
                    "update_seconds": durations, "tokens_per_second": timed_updates * tokens / elapsed,
                    "overflow_retries": block_retries, "peak_allocated_cuda_bytes": peak})
        retries += block_retries
    after = sha256_file(checkpoint)
    if after != before:
        raise RuntimeError(f"Benchmark modified the experiment checkpoint: {checkpoint}")
    elapsed = sum(block["seconds"] for block in raw)
    updates = repeats * timed_updates
    return {"checkpoint": str(checkpoint), "checkpoint_sha256": after, "checkpoint_unchanged": True,
            "controls": controls, "warmup_updates": warmup, "timed_updates_per_repeat": timed_updates,
            "repeats": repeats, "overflow_retries": retries, "target_tokens_per_update": tokens,
            "target_tokens_per_second": updates * tokens / elapsed,
            "mean_update_seconds": elapsed / updates,
            "peak_allocated_cuda_bytes": max((block["peak_allocated_cuda_bytes"] or 0) for block in raw) or None,
            "excluded": ["evaluation", "checkpoint writes", "data preparation", "profiler instrumentation"],
            "batcher": "fresh deterministic train order, not the saved training cursor",
            "optimizer": "in-memory copy of saved Adam state with learning rate fixed at update index 4999",
            "raw": raw, "environment": environment(device, config.training.precision),
            "parameters": model.unique_parameter_count() if hasattr(model, "unique_parameter_count") else None}


def study_pairs(plan, registry):
    by_id = {row["run_id"]: row for row in registry["runs"]}
    selected = []
    for left, right in PAIRS:
        for name in (left, right):
            run_id = f"{name}_seed0"
            row = by_id.get(run_id)
            if row and row.get("status") == "complete" and row.get("checkpoints", {}).get("endpoint"):
                selected.append(row)
    # Preserve pair order while dropping duplicate M1.
    seen, ordered = set(), []
    for row in selected:
        if row["run_id"] not in seen:
            seen.add(row["run_id"])
            ordered.append(row)
    return ordered


def profile(plan, output, device_name, warmup, timed_updates, repeats, allow_cpu=False):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Profiling output already exists: {output}")
    device = select_device(device_name)
    if device.type != "cuda" and not allow_cpu:
        raise RuntimeError("The study benchmark requires CUDA. CPU output is not study timing evidence.")
    registry = read_json(plan["artifacts"] / "run_registry.json")
    rows = study_pairs(plan, registry)
    present = {row["model_id"] for row in rows}
    missing_pairs = [f"{left}/{right}" for left, right in PAIRS if left not in present or right not in present]
    study = (device.type == "cuda" and warmup == STUDY_WARMUP and timed_updates == STUDY_TIMED
             and repeats == STUDY_REPEATS and not missing_pairs)
    output.mkdir(parents=True)
    records = []
    for row in rows:
        config = plan["configs"][row["run_id"]]
        checkpoint = inside(plan["root"], row["checkpoints"]["endpoint"]["path"])
        saved = load_checkpoint(checkpoint)
        if comparable_config(_construct(saved["config"])) != comparable_config(config):
            raise ValueError(f"Profiling checkpoint config differs: {row['run_id']}")
        precision = config.training.precision if device.type == "cuda" else "fp32"
        record = benchmark_checkpoint(checkpoint, device, warmup, timed_updates, repeats,
                                      None if device.type == "cuda" else "fp32")
        record.update(run_id=row["run_id"], model_id=row["model_id"], seed=row["seed"],
                      counts_as_study_evidence=study, precision=precision)
        records.append(record)
        write_json(output / "raw" / f"{row['run_id']}.json", record)
    if device.type == "cuda":
        _write_traces(plan, rows, device, output / "traces")
    summary = {"schema_version": 1, "counts_as_study_evidence": study, "device": str(device),
               "missing_pairs": missing_pairs, "source_identity": source_identity()["sha256"],
               "runs": [{key: record[key] for key in ("run_id", "model_id", "target_tokens_per_second",
                        "mean_update_seconds", "peak_allocated_cuda_bytes", "overflow_retries",
                        "checkpoint_sha256", "counts_as_study_evidence")} for record in records]}
    write_json(output / "profiling.json", summary)
    write_csv(output / "profiling.csv", summary["runs"])
    return summary


def _write_traces(plan, rows, device, output):
    """One instrumented update each for D1 and M1. These timings are not the throughput table."""
    wanted = [row for row in rows if row["model_id"] in ("D1", "M1") and row["seed"] == 0]
    output.mkdir(parents=True, exist_ok=True)
    for row in wanted:
        checkpoint = inside(plan["root"], row["checkpoints"]["endpoint"]["path"])
        model, optimizer, config, _ = load_copy(checkpoint, device)
        controls = fixed_controls(config)
        windows = TokenWindows(Path(config.data.output_dir) / "train.npy", config.data.context_length)
        batcher = DeterministicBatcher(windows, config.training.micro_batch_size, config.seed + 1)
        for group in optimizer.param_groups:
            group["lr"] = controls["learning_rate"]
        before = sha256_file(checkpoint)
        scaler = _scaler(config, device)
        activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=activities, record_shapes=False) as profiler:
            training_update(model, optimizer, scaler, batcher, config, device, controls["alpha"])
            torch.cuda.synchronize(device)
        profiler.export_chrome_trace(str(output / f"{row['run_id']}.json"))
        if sha256_file(checkpoint) != before:
            raise RuntimeError(f"Profiler modified the experiment checkpoint: {checkpoint}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default="configs/final/study.yaml")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", required=True)
    parser.add_argument("--warmup", type=int, default=STUDY_WARMUP)
    parser.add_argument("--timed-updates", type=int, default=STUDY_TIMED)
    parser.add_argument("--repeats", type=int, default=STUDY_REPEATS)
    parser.add_argument("--allow-cpu", action="store_true")
    args = parser.parse_args()
    print(json.dumps(profile(load_plan(args.plan), args.output, args.device, args.warmup,
                             args.timed_updates, args.repeats, args.allow_cpu), indent=2))


if __name__ == "__main__":
    main()
