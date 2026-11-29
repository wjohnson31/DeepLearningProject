"""Persistent pilot/resume orchestration around the single training CLI."""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
import uuid

from .config import _construct, load_config, save_config
from .data import sha256_file
from .runtime import (atomic_checkpoint, environment, load_checkpoint, select_device,
                      source_identity, write_json)
from .train import comparable_config


def _restore_exports(directory, checkpoint):
    """Recover small exports if a disconnect happened after last.pt was saved."""
    if "results_snapshot" in checkpoint:
        write_json(directory / "results.json", checkpoint["results_snapshot"])
        write_json(directory / "evaluations.json", checkpoint["evaluations"])
    if not (directory / "best.pt").exists() and checkpoint.get("best_snapshot") is not None:
        atomic_checkpoint(directory / "best.pt", checkpoint["best_snapshot"])


def run_to_step(config_path, experiment_dir, model_id, target_step, device="cuda", runner=None):
    """Resume the latest saved attempt, or return it if the stage already ran.

    Data, code, common settings, device, and numeric library versions are frozen
    across a paired study. Every resumed attempt gets a fresh directory. A
    failed attempt without a checkpoint is skipped on the next invocation.
    """
    if not re.fullmatch(r"[A-Za-z0-9_-]+", model_id):
        raise ValueError("model_id must be a simple directory label")
    config = load_config(config_path)
    if not 1 <= target_step <= config.training.max_steps:
        raise ValueError("target_step must be within the unchanged planned horizon")
    env = environment(select_device(device), config.training.precision)
    data_identity = sha256_file(Path(config.data.output_dir) / "metadata.json")
    code_identity = source_identity()["sha256"]
    common = copy.deepcopy(comparable_config(config))
    common["model"].pop("model_type")
    common.pop("moe")
    protocol = {
        "data_identity": data_identity, "code_identity": code_identity,
        "common_config": common,
        "device": env["device"], "device_name": env["device_name"],
        "precision": env["precision"], "python": env["python"],
        "torch": env["versions"]["torch"], "numpy": env["versions"]["numpy"],
    }
    experiment_dir = Path(experiment_dir)
    experiment_dir.mkdir(parents=True, exist_ok=True)
    protocol_path = experiment_dir / "protocol.json"
    if protocol_path.exists():
        previous = json.loads(protocol_path.read_text(encoding="utf-8"))
        if previous != protocol:
            raise ValueError("Experiment protocol changed. Reuse the original code/data/device/settings "
                             "or choose a new experiment directory for a new matched study.")
    else:
        write_json(protocol_path, protocol)
    model_dir = experiment_dir / model_id
    model_dir.mkdir(exist_ok=True)
    frozen_config = model_dir / "config.yaml"
    if frozen_config.exists():
        if comparable_config(load_config(frozen_config)) != comparable_config(config):
            raise ValueError("This model ID already has a different frozen configuration")
    else:
        save_config(config, frozen_config)
    resume = None
    for checkpoint_path in sorted(model_dir.glob("attempt_*/last.pt"), reverse=True):
        checkpoint = load_checkpoint(checkpoint_path)
        if (checkpoint["data_identity"] != data_identity
                or checkpoint["code_identity"]["sha256"] != code_identity
                or comparable_config(_construct(checkpoint["config"])) != comparable_config(config)):
            raise ValueError("Saved attempt differs from the frozen experiment protocol")
        step = checkpoint["step"]
        if step >= target_step:
            _restore_exports(checkpoint_path.parent, checkpoint)
            print(f"{model_id}: update {step} is already available at {checkpoint_path.parent}", flush=True)
            return checkpoint_path.parent
        resume = checkpoint_path
        break
    label = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid.uuid4().hex[:6]
    output = model_dir / ("attempt_" + label)
    command = [sys.executable, "-u", "-m", "moe_transformer.train", "--config", str(frozen_config),
               "--device", device, "--run-dir", str(output), "--stop-after", str(target_step)]
    if resume is not None:
        command += ["--resume", str(resume)]
    (runner or subprocess.run)(command, check=True)
    saved = load_checkpoint(output / "last.pt")
    if saved["step"] != target_step:
        raise ValueError("Training did not reach the requested stage; inspect the saved run")
    _restore_exports(output, saved)
    return output
