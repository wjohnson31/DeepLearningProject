import math
import os
from pathlib import Path

import pytest
import torch

os.environ.setdefault("MPLCONFIGDIR", str(Path("tmp/matplotlib").resolve()))

from moe_transformer.config import load_config
from moe_transformer.data import sha256_file
from moe_transformer.model import build_model
from moe_transformer.prepare_data import prepare
from moe_transformer.train import make_optimizer
from scripts.final_analysis import alpha_schedule, analyze, persistent_neglect, sample_sd
from scripts.final_qualitative import load_prompts
from scripts.profile_final_models import benchmark_checkpoint
from scripts.run_final_evaluation import build_freeze


def _run(model, seed, ce, inactive=False):
    perplexity = math.exp(ce)
    metrics = {"layer_2": {"fractions": [0.0, 1.0] if inactive else [0.5, 0.5],
                           "normalized_entropy": 0.0 if inactive else 1.0,
                           "max_share": 1.0 if inactive else 0.5,
                           "inactive_experts": [0] if inactive else []}}
    evaluations = [{"step": step, "token_exposures": step * 10, "ce": ce, "target_tokens": 4,
                    "routing_metrics": metrics} for step in (200, 5000)]
    return {"run_id": f"{model}_seed{seed}", "model_id": model, "seed": seed, "owner": "person2",
            "status": "complete", "completed_steps": 5000, "planned_steps": 5000,
            "token_exposures": 1000, "evaluated_target_tokens": 4, "parameters": 10,
            "forward_matmul_flops_per_token": 100, "training_seconds": 1.0, "elapsed_seconds": 1.0,
            "endpoint_dev_ce": ce, "endpoint_dev_perplexity": perplexity,
            "best_dev_ce": ce, "best_dev_perplexity": perplexity, "selected_checkpoint_step": 5000,
            "source_identity": "code", "data_identity": "data", "evaluations": evaluations,
            "checkpoints": {"endpoint": {"path": "last.pt", "sha256": "a", "step": 5000},
                            "best_dev": {"path": "best.pt", "sha256": "b", "step": 5000}}}


def _plan(runs):
    return {"raw": {"human_scope_decision": None}, "cells": [{"model_id": row["model_id"], "seed": row["seed"]}
                                                            for row in runs]}


def test_sample_sd_is_undefined_for_one_value():
    assert sample_sd([1.0]) is None
    assert sample_sd([1.0, 3.0]) == pytest.approx(math.sqrt(2))


def test_alpha_uses_zero_based_update_index():
    points = {point["update_index"]: point["alpha"] for point in alpha_schedule()}
    assert points[0] == pytest.approx(0.01)
    assert points[1250] == pytest.approx(0.0055)
    assert points[2500] == pytest.approx(0.001)
    assert points[4999] == pytest.approx(0.001)


def test_mean_perplexity_is_not_exp_of_mean_ce(tmp_path):
    ces = (0.0, 1.0, 2.0)
    runs = [_run("M1", seed, ce) for seed, ce in enumerate(ces)]
    runs += [_run("D1", seed, ce + 0.5) for seed, ce in enumerate(ces)]
    for model, seed in (("M4", 0), ("M5", 0), ("M6", 0)):
        runs.append(_run(model, seed, 1.0, inactive=(model == "M4")))
    summary = analyze({"runs": runs}, _plan(runs), "dev", tmp_path / "out")
    pair = next(item["quality"] for item in summary["hypotheses"] if item["id"] == "H1")
    assert pair["mean_ce_difference"] == pytest.approx(-0.5)
    assert pair["sample_sd_ce_difference"] == pytest.approx(0.0)
    expected = sum(math.exp(ce) for ce in ces) / 3
    assert pair["mean_perplexity_first"] == pytest.approx(expected)
    assert pair["mean_perplexity_first"] != pytest.approx(math.exp(1.0))
    neglect = persistent_neglect(_run("M4", 0, 1.0, inactive=True)["evaluations"])
    assert neglect["layer_2"]["persistent_neglect"][0]["experts"] == [0]


def test_missing_cell_is_not_dropped(tmp_path):
    runs = [_run("D1", 0, 1.0), _run("M1", 0, 0.5, inactive=False)]
    runs[1]["status"] = "missing"
    with pytest.raises(ValueError, match="incomplete"):
        analyze({"runs": runs}, _plan(runs), "dev", tmp_path / "blocked")
    summary = analyze({"runs": runs}, _plan(runs), "dev", tmp_path / "partial", allow_partial=True)
    assert summary["matrix_complete"] is False
    assert "M1_seed0" in summary["missing_runs"]


def test_duplicate_seed_is_rejected(tmp_path):
    runs = [_run("D1", 0, 1.0), _run("D1", 0, 1.1)]
    with pytest.raises(ValueError, match="Duplicate"):
        analyze({"runs": runs}, _plan(runs[:1]), "dev", tmp_path / "dup")


def test_test_split_does_not_reuse_development_ce(tmp_path):
    run = _run("D1", 0, 1.2345)
    summary = analyze({"runs": [run]}, _plan([run]), "test", tmp_path / "test", allow_partial=True)
    text = (tmp_path / "test" / "results.csv").read_text(encoding="utf-8")
    assert "1.2345" not in text
    assert summary["matrix_complete"] is False
    run["test_evaluations"] = [
        {"split": "test", "role": "endpoint", "ce": 2.0, "perplexity": math.exp(2.0), "step": 5000,
         "checkpoint_sha256": "a"},
        {"split": "test", "role": "best_dev", "ce": 2.5, "perplexity": math.exp(2.5), "step": 4000,
         "checkpoint_sha256": "b"},
    ]
    done = analyze({"runs": [run]}, _plan([run]), "test", tmp_path / "scored")
    assert done["matrix_complete"] is True
    assert "1.2345" not in (tmp_path / "scored" / "results.csv").read_text(encoding="utf-8")


def test_prompts_are_fixed_before_generation():
    spec = load_prompts("configs/final/qualitative_prompts.json")
    assert [item["id"] for item in spec["prompts"]] == ["rabbit", "park", "train", "mia", "puppy", "turtle"]


def test_freeze_refuses_an_incomplete_matrix(tmp_path):
    plan = {"artifacts": tmp_path, "configs": {}}
    registry = {"runs": [{"run_id": "M4_seed1", "status": "missing"}]}
    with pytest.raises(ValueError, match="every activated cell"):
        build_freeze(plan, registry, tmp_path / "evaluation_freeze.json")


def test_benchmark_leaves_the_checkpoint_unchanged(tmp_path):
    torch.set_num_threads(1)
    config = load_config("configs/smoke.yaml")
    config.data.output_dir = str(tmp_path / "data")
    config.data.target_train_tokens = 256
    config.training.micro_batch_size = 2
    config.training.precision = "fp32"
    prepare(config, "synthetic")
    model = build_model(config)
    optimizer = make_optimizer(model, config)
    checkpoint = tmp_path / "last.pt"
    torch.save({"config": config.to_dict(), "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "step": config.training.max_steps, "checkpoint_kind": "training"}, checkpoint)
    before = sha256_file(checkpoint)
    result = benchmark_checkpoint(checkpoint, torch.device("cpu"), warmup=0, timed_updates=1, repeats=1,
                                  precision_override="fp32")
    assert sha256_file(checkpoint) == before
    assert result["checkpoint_unchanged"] is True
    assert result["controls"]["update_index"] == config.training.max_steps - 1
    assert result["target_tokens_per_second"] > 0
