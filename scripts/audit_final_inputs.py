"""Audit preserved milestone checkpoints before the fresh final study; no test scoring."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from moe_transformer.config import _construct
from moe_transformer.data import sha256_file, validate_processed_data
from moe_transformer.model import build_model
from moe_transformer.runtime import load_checkpoint, write_json


def main():
    root = Path(__file__).resolve().parents[1]
    torch.set_num_threads(2)
    data = root / "data/processed/tinystories_10m_bpe4096"
    validate_processed_data(data)
    source = root / "runs/colab/milestone_seed0/local_checkpoint_manifest.json"
    manifest = json.loads(source.read_text(encoding="utf-8"))
    if sha256_file(data / "metadata.json") != manifest["data_identity"]:
        raise ValueError("Inherited data differs from checkpoint manifest")
    records = []
    for item in manifest["checkpoints"]:
        path = root / item["path"]
        if sha256_file(path) != item["sha256"]:
            raise ValueError(f"Inherited checkpoint hash mismatch: {path}")
        record = {"path": item["path"], "sha256": item["sha256"], "bytes": path.stat().st_size}
        if item["model_id"] in ("D1", "M1") and item["stage"] == "full" and item["checkpoint_kind"] == "best":
            saved = load_checkpoint(path)
            model = build_model(_construct(saved["config"])).eval()
            model.load_state_dict(saved["model"], strict=True)
            with torch.no_grad():
                logits, _ = model(torch.zeros((1,16), dtype=torch.long))
            if not torch.isfinite(logits).all():
                raise ValueError("Legacy checkpoint forward is nonfinite")
            record["legacy_default_state_loaded_and_cpu_forward_finite"] = True
        records.append(record)
    result = {"status": "passed", "data_identity": manifest["data_identity"],
              "checkpoints": records, "milestone_reused_as_final_cells": False,
              "historical_files_modified": False, "real_test_scored": False}
    write_json(root / "artifacts/final/validation/milestone_inputs.json", result)
    print(json.dumps({"status": "passed", "checkpoints_verified":len(records), "real_test_scored":False}))


if __name__ == "__main__":
    main()
