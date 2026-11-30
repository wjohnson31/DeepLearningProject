import copy
import json
from pathlib import Path
import shutil

import pytest
import torch
import yaml

from moe_transformer.config import load_config, save_config
from moe_transformer.prepare_data import prepare
from scripts.collect_final_results import collect
from scripts.final_study import (ALL_CELLS, collect_registry, comparison_audit,
                                 load_plan, prepare_protocol)
from scripts.run_final_study import run_plan


@pytest.fixture
def tiny_plan(tmp_path):
    torch.set_num_threads(2)
    raw = yaml.safe_load(Path("configs/final/study.yaml").read_text(encoding="utf-8"))
    raw.update(study_kind="implementation-check", data_identity=None, protocol_id="synthetic_v1", pilot_steps=2)
    folder = tmp_path / "configs/final"
    folder.mkdir(parents=True)
    data = tmp_path / "data/processed/synthetic"
    reference = load_config("configs/smoke.yaml")
    reference.data.output_dir = str(data)
    reference.data.target_train_tokens = 512
    reference.data.target_dev_tokens = 113
    reference.data.target_test_tokens = 128
    prepare(reference, "synthetic")
    for model in ("d1", "d2", "m1", "m2", "m3", "m4", "m5", "m6"):
        config = load_config(f"configs/final/{model}.yaml")
        config.data = copy.deepcopy(reference.data)
        config.data.output_dir = "data/processed/synthetic"
        config.model.d_model = 32
        config.model.d_ff = 64
        config.model.dropout = .1
        if model == "d2":
            config.model.dense_ffn_widths = [64,128,64,128]
        config.training = copy.deepcopy(reference.training)
        config.training.max_steps = 6
        config.training.eval_interval = 3
        config.training.output_dir = "runs/final"
        save_config(config, folder / (model+".yaml"))
    plan_path = folder / "study.yaml"
    plan_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return load_plan(plan_path)


def test_matrix_is_fixed_and_ownership_is_disjoint():
    plan = load_plan()
    assert {(r["model_id"],r["seed"]) for r in plan["cells"]} == ALL_CELLS
    assert sum(r["owner"] == "person1" for r in plan["cells"]) == 9
    assert sum(r["owner"] == "person2" for r in plan["cells"]) == 9


def test_missing_cells_do_not_activate_a_fallback(tiny_plan):
    raw = tiny_plan["raw"]
    raw["runs"].pop()
    tiny_plan["path"].write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="human decision"):
        load_plan(tiny_plan["path"])


def test_one_block_preserves_pilot_resume_and_collects_after_transfer(tiny_plan):
    plan = tiny_plan
    run_plan(plan, "person1", "complete", "cpu", only="D1_seed0")
    run_plan(plan, "person1", "complete", "cpu", only="M1_seed0")
    registry, logs = collect_registry(plan)
    done = {r["run_id"]:r for r in registry["runs"] if r["status"] == "complete"}
    assert set(done) == {"D1_seed0", "M1_seed0"}
    assert len(done["D1_seed0"]["attempts"]) == 2
    assert [p["step"] for p in done["D1_seed0"]["evaluations"]] == [0,2,3,6]
    assert [p["step"] for p in logs["M1_seed0"]] == list(range(1,7))
    audit = comparison_audit(registry)
    assert next(r for r in audit if r["first"] == "M1" and r["second"] == "D1" and r["seed"] == 0)["controlled_completed_pair"]
    original_attempts = done["D1_seed0"]["attempts"]
    run_plan(plan, "person1", "complete", "cpu", only="D1_seed0")
    again, _ = collect_registry(plan)
    assert next(r for r in again["runs"] if r["run_id"] == "D1_seed0")["attempts"] == original_attempts
    output = plan["root"] / "artifacts/final/person1/fixture_collection"
    collect(plan, output, verify_dev=True, device="cpu")
    collect(plan, output, verify_dev=True, device="cpu")  # Verified idempotent export.
    assert (output / "figures/development_learning.pdf").is_file()
    assert json.loads((output / "completion.json").read_text())["experimental_acceptance"] == "pending"
    moved = plan["root"].parent / (plan["root"].name+"_relocated")
    shutil.copytree(plan["root"], moved)
    relocated, _ = collect_registry(load_plan(moved / "configs/final/study.yaml"))
    assert sum(r["status"] == "complete" for r in relocated["runs"]) == 2


def test_frozen_source_change_rejects_continuation(tiny_plan, monkeypatch):
    import scripts.final_study as module
    prepare_protocol(tiny_plan)
    monkeypatch.setattr(module, "source_identity", lambda: {"sha256":"changed", "files":{}})
    with pytest.raises(ValueError, match="Frozen identity"):
        prepare_protocol(tiny_plan)


def test_plan_rejects_undeclared_common_settings_before_training(tiny_plan):
    path = tiny_plan["root"] / "configs/final/m5.yaml"
    config = load_config(path)
    config.training.peak_learning_rate *= 2
    save_config(config,path)
    with pytest.raises(ValueError,match="undeclared common"):
        load_plan(tiny_plan["path"])


def test_variants_keep_correct_objectives_and_eight_expert_gradients(tiny_plan):
    from moe_transformer.model import build_model
    from moe_transformer.schedules import balancing_coefficient
    for model, expected in (("M4",0.), ("M5",.001), ("M6",.01)):
        config = tiny_plan["configs"][model+"_seed0"]
        assert balancing_coefficient(0,6,config.moe.balance_policy,config.moe.alpha_start,config.moe.alpha_end) == expected
        assert config.moe.z_loss_coefficient == .001
    config = tiny_plan["configs"]["M2_seed0"]
    model = build_model(config)
    tokens = torch.randint(0,64,(2,16))
    logits, aux = model(tokens, collect_router_stats=True)
    (logits.square().mean()+aux["balance_loss"]*.01+aux["router_z_loss"]*.001).backward()
    assert all(len(c)==8 and int(c.sum())==32 for c in aux["routing_stats"].values())
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_reexport_reuses_only_hash_verified_gpu_acceptance(tmp_path):
    import hashlib
    from scripts.collect_final_results import reusable_dev_verification
    folder = tmp_path / "artifacts/final/person1/collected"
    folder.mkdir(parents=True)
    selected = [{"run_id":"D1_seed0", "status":"complete", "checkpoints":{
        "endpoint":{"sha256":"a"*64,"step":5000}, "best_dev":{"sha256":"b"*64,"step":4500}}}]
    records = [{"run_id":"D1_seed0","role":role,"passed":True,
                "actual":{"checkpoint_sha256":cp["sha256"],"step":cp["step"]}}
               for role,cp in selected[0]["checkpoints"].items()]
    path = folder / "dev_reproduction.json"
    path.write_text(json.dumps(records),encoding="utf-8")
    (folder / "artifact_manifest.json").write_text(json.dumps({"dev_reproduction.json":hashlib.sha256(path.read_bytes()).hexdigest()}))
    (folder.parent / "completion.json").write_text(json.dumps({"experimental_acceptance":"passed","collection":"artifacts/final/person1/collected"}))
    plan = {"root":tmp_path,"artifacts":tmp_path / "artifacts/final"}
    assert len(reusable_dev_verification(plan,"person1",selected)) == 2
    selected[0]["checkpoints"]["endpoint"]["sha256"] = "c"*64
    assert reusable_dev_verification(plan,"person1",selected) == []
