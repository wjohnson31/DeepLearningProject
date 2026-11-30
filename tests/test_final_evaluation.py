import copy
import json

import numpy as np
import pytest
import torch

from moe_transformer.config import load_config
from moe_transformer.data import TokenWindows, sha256_file
from moe_transformer.evaluate import evaluate_checkpoint, model_state_sha256
from moe_transformer.model import build_model
from moe_transformer.prepare_data import prepare
from moe_transformer.runtime import source_identity


@pytest.fixture
def case(tmp_path):
    torch.set_num_threads(2)
    config = load_config("configs/smoke.yaml")
    config.data.output_dir = str(tmp_path / "data")
    config.data.target_train_tokens = 512
    config.data.target_dev_tokens = 113
    config.data.target_test_tokens = 257
    prepare(config, "synthetic")
    model = build_model(config)
    saved = dict(config=config.to_dict(), model=model.state_dict(), step=config.training.max_steps,
                 checkpoint_kind="training", code_identity=source_identity(),
                 data_identity=sha256_file(tmp_path / "data/metadata.json"))
    checkpoint = tmp_path / "last.pt"
    torch.save(saved, checkpoint)
    tokens = len(TokenWindows(tmp_path / "data/test.npy", config.data.context_length))*config.data.context_length
    manifest = dict(schema_version=1, root=".", protocol_id="synthetic-check", split="test",
                    selection_policy="endpoint primary; best-dev secondary", precision="fp32",
                    target_tokens=tokens, data_identity=saved["data_identity"],
                    checkpoints=[dict(run_id="D1_seed0", model_id="D1", seed=0, step=saved["step"],
                                      role="endpoint", path="last.pt", sha256=sha256_file(checkpoint),
                                      model_state_sha256=model_state_sha256(saved["model"]))])
    freeze = tmp_path / "freeze.json"
    freeze.write_text(json.dumps(manifest), encoding="utf-8")
    return tmp_path, config, saved, checkpoint, manifest, freeze


def test_default_dev_and_frozen_test_have_correct_targets(case):
    root, config, _, checkpoint, manifest, freeze = case
    dev = evaluate_checkpoint(checkpoint, device="cpu")
    test = evaluate_checkpoint(checkpoint, device="cpu", split="test", freeze_manifest=freeze)
    assert dev["split"] == "dev" and test["split"] == "test"
    assert dev["target_tokens"] != test["target_tokens"]
    assert test["target_tokens"] == manifest["target_tokens"]
    assert test["checkpoint_sha256"] == sha256_file(checkpoint)
    assert test["protocol_id"] == "synthetic-check"
    assert test["role"] == "endpoint"


def test_test_guard_precedes_checkpoint_read():
    with pytest.raises(ValueError, match="freeze-manifest"):
        evaluate_checkpoint("does-not-exist.pt", split="test")


@pytest.mark.parametrize("field,value", [("sha256", "0"*64), ("model_state_sha256", "0"*64),
                                         ("seed", 2), ("step", 0), ("role", "best_dev"),
                                         ("path", "../outside.pt"), ("model_id", "M1")])
def test_invalid_freeze_never_scores(case, monkeypatch, field, value):
    import importlib
    module = importlib.import_module("moe_transformer.evaluate")
    _, _, _, checkpoint, manifest, freeze = case
    manifest["checkpoints"][0][field] = value
    freeze.write_text(json.dumps(manifest), encoding="utf-8")
    def forbidden(*args, **kwargs):
        raise AssertionError("Invalid freeze reached model scoring")
    monkeypatch.setattr(module, "evaluate", forbidden)
    with pytest.raises(ValueError):
        evaluate_checkpoint(checkpoint, device="cpu", split="test", freeze_manifest=freeze)


def test_missing_test_never_falls_back(case):
    root, _, _, checkpoint, _, freeze = case
    (root / "data/test.npy").unlink()
    with pytest.raises(FileNotFoundError, match="test split"):
        evaluate_checkpoint(checkpoint, device="cpu", split="test", freeze_manifest=freeze)


def test_evaluation_only_best_and_canonical_digest(case):
    root, _, saved, _, manifest, freeze = case
    saved = copy.deepcopy(saved)
    saved.update(step=3, checkpoint_kind="evaluation")
    checkpoint = root / "best.pt"
    torch.save(saved, checkpoint)
    manifest["checkpoints"][0].update(path="best.pt", role="best_dev", step=3, sha256=sha256_file(checkpoint))
    freeze.write_text(json.dumps(manifest), encoding="utf-8")
    result = evaluate_checkpoint(checkpoint, device="cpu", split="test", freeze_manifest=freeze)
    assert result["step"] == 3 and result["role"] == "best_dev"
    first = {"b": torch.tensor(2.), "a": torch.tensor([1., 3.])}
    second = dict(reversed(list(first.items())))
    assert model_state_sha256(first) == model_state_sha256(second)
    second["a"] = torch.tensor([[1., 3.]])
    assert model_state_sha256(first) != model_state_sha256(second)
