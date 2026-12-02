"""Greedy story continuations and a fixed development-window error sample."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from tokenizers import Tokenizer
from torch.nn import functional as F

from moe_transformer.data import TokenWindows, sha256_file
from moe_transformer.model import build_model
from moe_transformer.runtime import load_checkpoint, select_device, source_identity, write_json
from scripts.final_study import inside, load_plan, read_json


COMPARE = ("D1", "M1", "M4", "M5", "M6")


def load_prompts(path):
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    prompts = spec.get("prompts") or []
    if len(prompts) != 6 or len({item["id"] for item in prompts}) != 6:
        raise ValueError("qualitative_prompts.json must commit exactly six distinct prompts")
    if any(not item.get("text") for item in prompts):
        raise ValueError("Every qualitative prompt needs text")
    windows = spec.get("error_windows") or {}
    if windows.get("count") != 16 or windows.get("stride") != 97 or windows.get("split") != "dev":
        raise ValueError("Development error windows must stay the predeclared 16-window stride")
    return spec


def window_indices(spec, window_count):
    stride = spec["error_windows"]["stride"]
    count = spec["error_windows"]["count"]
    indices = [offset * stride for offset in range(count)]
    if indices[-1] >= window_count:
        raise ValueError("Fixed error-window rule does not fit this development split")
    return indices


@torch.no_grad()
def greedy_continue(model, prompt_ids, eos_id, max_new, context, device):
    tokens = list(prompt_ids)
    generated = []
    for _ in range(max_new):
        window = tokens[-context:]
        logits, _ = model(torch.tensor([window], dtype=torch.long, device=device))
        nxt = int(torch.argmax(logits[0, -1]).item())
        generated.append(nxt)
        tokens.append(nxt)
        if nxt == eos_id:
            break
    return generated


@torch.no_grad()
def window_prediction(model, windows, index, device):
    was = model.training
    model.eval()
    try:
        inputs, targets = windows.get([index])
        logits, _ = model(inputs.to(device))
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), targets.to(device).reshape(-1))
        predicted = logits[0].argmax(dim=-1).tolist()
        target_ids = targets[0].tolist()
        mismatches = [position for position, (pred, truth) in enumerate(zip(predicted, target_ids)) if pred != truth]
        return {"ce": float(loss), "target_ids": target_ids, "predicted_ids": predicted,
                "mismatches": len(mismatches), "first_mismatch_positions": mismatches[:8]}
    finally:
        model.train(was)


def _repetition(token_ids):
    if len(token_ids) >= 4 and len(set(token_ids[-4:])) == 1:
        return "tail token repeats"
    for size in (3, 4, 5):
        if len(token_ids) < size * 2:
            continue
        for start in range(len(token_ids) - 2 * size + 1):
            if tuple(token_ids[start:start + size]) == tuple(token_ids[start + size:start + 2 * size]):
                return f"{size}-token phrase repeats"
    return None


def _load_model(checkpoint, device):
    saved = load_checkpoint(checkpoint)
    from moe_transformer.config import _construct
    config = _construct(saved["config"])
    model = build_model(config).to(device)
    model.load_state_dict(saved["model"])
    model.eval()
    return model, config, sha256_file(checkpoint)


def qualitative(plan, registry, prompts_path, output, device_name):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Qualitative output already exists: {output}")
    spec = load_prompts(prompts_path)
    device = select_device(device_name)
    decoding = spec["decoding"]
    by_id = {row["run_id"]: row for row in registry["runs"]}
    missing = [f"{model}_seed0" for model in COMPARE if by_id.get(f"{model}_seed0", {}).get("status") != "complete"]
    if missing:
        raise ValueError("Seed-0 qualitative checkpoints are missing: " + ", ".join(missing))
    data_dir = Path(plan["configs"]["D1_seed0"].data.output_dir)
    tokenizer = Tokenizer.from_file(str(data_dir / "tokenizer.json"))
    eos_id = tokenizer.token_to_id("<eos>")
    windows = TokenWindows(data_dir / "dev.npy", plan["configs"]["D1_seed0"].data.context_length)
    indices = window_indices(spec, len(windows))
    output.mkdir(parents=True)
    generations, errors = [], []
    loaded = []
    for model_id in COMPARE:
        row = by_id[f"{model_id}_seed0"]
        checkpoint = inside(plan["root"], row["checkpoints"]["best_dev"]["path"])
        model, config, digest = _load_model(checkpoint, device)
        loaded.append((model_id, model, row, digest, checkpoint))
        for prompt in spec["prompts"]:
            prompt_ids = tokenizer.encode(prompt["text"]).ids
            generated = greedy_continue(model, prompt_ids, eos_id, decoding["max_new_tokens"],
                                        decoding["context"], device)
            text = tokenizer.decode(generated)
            generations.append({"prompt_id": prompt["id"], "prompt": prompt["text"], "model_id": model_id,
                                "seed": 0, "role": "best_dev", "checkpoint_sha256": digest,
                                "prompt_token_ids": prompt_ids, "generated_token_ids": generated,
                                "generated_text": text, "stopped_on_eos": bool(generated and generated[-1] == eos_id),
                                "repetition": _repetition(generated),
                                "decoding": decoding})
        for index in indices:
            prediction = window_prediction(model, windows, index, device)
            prediction.update(model_id=model_id, seed=0, role="best_dev", window_index=index,
                              checkpoint_sha256=digest, split="dev",
                              target_text=tokenizer.decode(prediction["target_ids"]),
                              predicted_text=tokenizer.decode(prediction["predicted_ids"]))
            errors.append(prediction)
    # Rank only within the predeclared windows. The same windows are shown for every model.
    d1 = [row for row in errors if row["model_id"] == "D1"]
    success = min(d1, key=lambda row: (row["ce"], row["window_index"]))
    failure = max(d1, key=lambda row: (row["ce"], row["window_index"]))
    illustrations = {"rule": "Among the 16 fixed windows, D1's lowest CE is the success illustration and D1's highest CE is the failure illustration. Other models are reported on those same windows.",
                     "success_window": success["window_index"], "failure_window": failure["window_index"],
                     "by_model": [row for row in errors if row["window_index"] in (success["window_index"], failure["window_index"])]}
    notes = _notes(generations, errors, illustrations)
    report = {"schema_version": 1, "device": str(device), "source_identity": source_identity()["sha256"],
              "prompts_sha256": hashlib_file(prompts_path), "real_test_scored": False,
              "generations": generations, "error_windows": errors, "illustrations": illustrations,
              "notes": notes}
    write_json(output / "qualitative.json", report)
    from scripts.final_study import write_csv
    write_csv(output / "error_analysis.csv",
              [{key: row[key] for key in ("model_id", "seed", "window_index", "ce", "mismatches", "checkpoint_sha256")}
               for row in errors])
    return {"generations": len(generations), "windows": len(errors), "device": str(device),
            "success_window": success["window_index"], "failure_window": failure["window_index"]}


def hashlib_file(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _notes(generations, errors, illustrations):
    repeated = [row for row in generations if row["repetition"]]
    fixes = ["Keep the 128-token rolling context explicit when a continuation loses the earlier prompt.",
             "Do not add a repetition penalty after seeing test scores; it would be a new decoding protocol."]
    if repeated:
        fixes.append("Greedy tails that repeat a token or phrase can be inspected with the saved token ids; a penalty would be a separate experiment.")
    return {"repetition_examples": [{"model_id": row["model_id"], "prompt_id": row["prompt_id"],
                                    "pattern": row["repetition"]} for row in repeated],
            "success_window": illustrations["success_window"],
            "failure_window": illustrations["failure_window"],
            "feasible_fixes": fixes,
            "limit": "These examples are not fluency scores and do not show what an expert represents."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default="configs/final/study.yaml")
    parser.add_argument("--registry", default="artifacts/final/run_registry.json")
    parser.add_argument("--prompts", default="configs/final/qualitative_prompts.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    plan = load_plan(args.plan)
    print(json.dumps(qualitative(plan, read_json(args.registry), args.prompts, args.output, args.device), indent=2))


if __name__ == "__main__":
    main()
