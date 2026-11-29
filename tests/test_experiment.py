"""Keep notebook reruns/resumes from silently changing the paired protocol."""
import json
from pathlib import Path

import pytest
import torch

from moe_transformer.config import load_config, save_config
from moe_transformer.data import sha256_file
import moe_transformer.experiment as experiment
from moe_transformer.prepare_data import prepare
from moe_transformer.runtime import source_identity


@pytest.fixture
def queue_setup(tmp_path):
    config = load_config("configs/smoke.yaml")
    config.data.output_dir = str(tmp_path / "data")
    prepare(config, "synthetic")
    path = tmp_path / "config.yaml"
    save_config(config, path)
    return config, path, tmp_path / "study"


def test_stage_reruns_skip_completed_work_and_resume_latest_checkpoint(queue_setup):
    config, config_path, study = queue_setup
    commands = []

    def fake_train(command, check):
        commands.append(command)
        directory = Path(command[command.index("--run-dir") + 1])
        directory.mkdir()
        step = int(command[command.index("--stop-after") + 1])
        torch.save({"step": step, "config": config.to_dict(),
                    "data_identity": sha256_file(Path(config.data.output_dir) / "metadata.json"),
                    "code_identity": source_identity(),
                    "results_snapshot": {"completed_steps": step}, "evaluations": []}, directory / "last.pt")

    pilot = experiment.run_to_step(config_path, study, "D1", 2, "cpu", fake_train)
    assert experiment.run_to_step(config_path, study, "D1", 2, "cpu", fake_train) == pilot
    assert len(commands) == 1
    (pilot / "results.json").unlink()
    assert experiment.run_to_step(config_path, study, "D1", 2, "cpu", fake_train) == pilot
    assert json.loads((pilot / "results.json").read_text())["completed_steps"] == 2
    assert len(commands) == 1
    full = experiment.run_to_step(config_path, study, "D1", 10, "cpu", fake_train)
    assert "--resume" in commands[-1]
    assert commands[-1][-1] == str(pilot / "last.pt")
    assert full != pilot
    assert experiment.run_to_step(config_path, study, "D1", 10, "cpu", fake_train) == full
    assert len(commands) == 2


def test_protocol_changes_fail_before_starting_another_run(queue_setup, monkeypatch):
    _, config_path, study = queue_setup
    # Freeze the protocol, then emulate an interruption before any checkpoint.
    def interrupted(command, check):
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        experiment.run_to_step(config_path, study, "D1", 2, "cpu", interrupted)
    monkeypatch.setattr(experiment, "source_identity", lambda: {"sha256": "changed"})
    with pytest.raises(ValueError, match="protocol changed"):
        experiment.run_to_step(config_path, study, "D1", 2, "cpu", interrupted)


def test_changed_balancing_policy_cannot_reuse_a_model_id(queue_setup):
    config, config_path, study = queue_setup
    def interrupted(command, check):
        raise RuntimeError("interrupted")
    with pytest.raises(RuntimeError):
        experiment.run_to_step(config_path, study, "M1", 2, "cpu", interrupted)
    config.moe.balance_policy = "scheduled"
    save_config(config, config_path)
    with pytest.raises(ValueError, match="different frozen configuration"):
        experiment.run_to_step(config_path, study, "M1", 2, "cpu", interrupted)


def test_dense_fixed_moe_and_scheduled_moe_can_share_the_paired_study(queue_setup):
    config, config_path, study = queue_setup
    calls = []

    def fake_train(command, check):
        calls.append(command)
        saved_config = load_config(command[command.index("--config") + 1])
        directory = Path(command[command.index("--run-dir") + 1])
        directory.mkdir()
        torch.save({"step": 2, "config": saved_config.to_dict(),
                    "data_identity": sha256_file(Path(config.data.output_dir) / "metadata.json"),
                    "code_identity": source_identity()}, directory / "last.pt")

    experiment.run_to_step(config_path, study, "D1", 2, "cpu", fake_train)
    config.model.model_type = "moe"
    save_config(config, config_path)
    experiment.run_to_step(config_path, study, "M1", 2, "cpu", fake_train)
    config.moe.balance_policy = "scheduled"
    save_config(config, config_path)
    experiment.run_to_step(config_path, study, "M6", 2, "cpu", fake_train)
    assert len(calls) == 3
