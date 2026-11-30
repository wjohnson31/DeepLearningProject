from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from .config import _construct
from .data import TokenWindows, sha256_file, validate_processed_data
from .model import build_model
from .runtime import (autocast_context, environment, load_checkpoint, select_device,
                      source_identity, write_json)
from .routing_stats import summarize_counts


@torch.no_grad()
def evaluate(model, windows, batch_size, device, precision="fp32"):
    was_training = model.training
    model.eval()
    nll, count = 0.0, 0
    counts = {}
    try:
        for start in range(0, len(windows), batch_size):
            x, y = windows.get(list(range(start, min(start + batch_size, len(windows)))))
            with autocast_context(device, precision):
                logits, auxiliary = model(x.to(device), collect_router_stats=True)
                loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)),
                                       y.to(device).reshape(-1), reduction="sum")
            nll += float(loss)
            count += y.numel()
            # Sum raw counts before normalization, including the final short batch.
            for layer, stats in auxiliary["routing_stats"].items():
                tensor = stats["assignment_counts"] if isinstance(stats, dict) else stats
                tensor = tensor.detach().cpu().long()
                counts[layer] = counts.get(layer, torch.zeros_like(tensor)) + tensor
    finally:
        model.train(was_training)
    if count == 0:
        raise ValueError("evaluation split has no target tokens")
    ce = nll / count
    if not math.isfinite(ce):
        raise FloatingPointError("non-finite evaluation CE")
    routing_counts = {key: value.tolist() for key, value in counts.items()}
    return {"ce": ce, "perplexity": math.exp(ce), "target_tokens": count,
            "routing_counts": routing_counts,
            "routing_metrics": {
                layer: summarize_counts(values, count, model.config.top_k)
                for layer, values in routing_counts.items()
            }}


def model_state_sha256(state):
    """Hash named tensor values, independent of best/last checkpoint packaging."""
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        header = json.dumps({"name": name, "dtype": str(tensor.dtype),
                             "shape": list(tensor.shape)}, sort_keys=True).encode()
        data = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
        for chunk in (header, data):
            digest.update(len(chunk).to_bytes(8, "big"))
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_model_id(config):
    m, moe = config.model, config.moe
    if m.model_type == "dense":
        return "D2" if m.dense_ffn_widths is not None else "D1"
    if m.num_experts == 8:
        return "M2"
    if m.top_k == 2:
        return "M3"
    if moe.balance_policy == "scheduled":
        return "M6"
    if moe.balance_policy == "zero" or moe.alpha_start == 0:
        return "M4"
    return "M5" if moe.alpha_start == .001 else "M1"


def _frozen_entry(manifest_path, checkpoint, saved, config, checkpoint_hash, state_hash):
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("schema_version") != 1 or not manifest.get("protocol_id")
            or not manifest.get("selection_policy") or manifest.get("split") != "test"):
        raise ValueError("Invalid test freeze: schema, protocol, selection policy and split are required")
    if manifest.get("data_identity") != saved["data_identity"]:
        raise ValueError("Test freeze data identity differs")
    root_value = manifest.get("root", "../..")
    if Path(root_value).is_absolute():
        raise ValueError("Test freeze root must be relative to the manifest")
    root = (manifest_path.parent / root_value).resolve()
    entries = manifest.get("checkpoints", [])
    if not entries:
        raise ValueError("Test freeze has no declared checkpoints")
    matches, seen = [], set()
    for entry in entries:
        identity = (entry.get("run_id"), entry.get("role"))
        if (not identity[0] or entry.get("role") not in ("endpoint", "best_dev")
                or identity in seen or not entry.get("model_id")):
            raise ValueError("Invalid or duplicate checkpoint role in test freeze")
        seen.add(identity)
        value = str(entry["path"]).replace("\\", "/")
        path = (root / value).resolve()
        if Path(value).is_absolute() or ":" in value or not path.is_relative_to(root):
            raise ValueError("Test freeze checkpoint path escapes project")
        if path == checkpoint:
            matches.append(entry)
    if len(matches) != 1:
        raise ValueError("Checkpoint must occur exactly once in test freeze")
    entry = matches[0]
    expected = {"sha256": checkpoint_hash, "model_state_sha256": state_hash,
                "step": saved["step"], "seed": config.seed, "model_id": checkpoint_model_id(config),
                "run_id": f"{checkpoint_model_id(config)}_seed{config.seed}"}
    if any(entry.get(key) != value for key, value in expected.items()):
        raise ValueError("Test freeze checkpoint identity, step, or seed differs")
    role = "best_dev" if saved.get("checkpoint_kind") == "evaluation" else "endpoint"
    if entry["role"] != role:
        raise ValueError("Test freeze checkpoint role differs from saved checkpoint kind")
    if role == "endpoint" and saved["step"] != config.training.max_steps:
        raise ValueError("Test endpoint must finish the planned training budget")
    if role == "best_dev" and saved["step"] <= 0:
        raise ValueError("Diagnostic initialization cannot be a test checkpoint")
    return manifest, entry


def evaluate_checkpoint(checkpoint, data_dir=None, device="auto", precision=None,
                        split="dev", freeze_manifest=None, output=None):
    """Development by default; real test scoring requires exact frozen identities."""
    if split not in ("dev", "test"):
        raise ValueError("split must be dev or test")
    if split == "test" and freeze_manifest is None:
        raise ValueError("Test evaluation requires --freeze-manifest")
    checkpoint = Path(checkpoint).resolve()
    saved = load_checkpoint(checkpoint)
    config = _construct(saved["config"])
    directory = Path(data_dir or config.data.output_dir).resolve()
    split_path = directory / f"{split}.npy"
    if not split_path.is_file():
        raise FileNotFoundError(f"Requested {split} split is missing: {split_path}")
    validate_processed_data(directory)
    if sha256_file(directory / "metadata.json") != saved["data_identity"]:
        raise ValueError("data/tokenizer identity differs from the checkpoint")
    checkpoint_hash = sha256_file(checkpoint)
    state_hash = model_state_sha256(saved["model"])
    manifest, entry = None, None
    if split == "test":
        manifest, entry = _frozen_entry(freeze_manifest, checkpoint, saved, config, checkpoint_hash, state_hash)
    selected_device = select_device(device)
    selected_precision = precision or config.training.precision
    if manifest and manifest.get("precision") != selected_precision:
        raise ValueError("Test evaluation precision differs from frozen policy")
    windows = TokenWindows(split_path, config.data.context_length)
    if manifest and manifest.get("target_tokens") != len(windows)*config.data.context_length:
        raise ValueError("Test target count differs from frozen policy")
    model = build_model(config).to(selected_device)
    model.load_state_dict(saved["model"])
    result = evaluate(model, windows, config.training.micro_batch_size, selected_device, selected_precision)
    result.update(step=saved["step"], seed=config.seed, checkpoint=str(checkpoint),
                  checkpoint_sha256=checkpoint_hash, model_state_sha256=state_hash,
                  config_sha256=hashlib.sha256(json.dumps(saved["config"], sort_keys=True).encode()).hexdigest(),
                  model_id=checkpoint_model_id(config), data_identity=saved["data_identity"],
                  code_identity=saved.get("code_identity"), evaluation_code_identity=source_identity(),
                  precision=selected_precision, device=str(selected_device),
                  environment=environment(selected_device, selected_precision), split=split,
                  role=entry["role"] if entry else ("best_dev" if saved.get("checkpoint_kind") == "evaluation" else "endpoint"),
                  run_id=f"{checkpoint_model_id(config)}_seed{config.seed}",
                  windows=len(windows), batch_size=config.training.micro_batch_size,
                  freeze_manifest_sha256=sha256_file(freeze_manifest) if manifest else None,
                  protocol_id=manifest["protocol_id"] if manifest else None)
    if output:
        write_json(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description="Evaluate a saved checkpoint on dev or frozen test")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"))
    parser.add_argument("--output")
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--freeze-manifest")
    args = parser.parse_args()
    print(json.dumps(evaluate_checkpoint(args.checkpoint, args.data_dir, args.device, args.precision,
                                        args.split, args.freeze_manifest, args.output), indent=2))


if __name__ == "__main__":
    main()
