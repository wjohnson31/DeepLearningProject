"""Run an owner's fixed final-study block using the existing strict resumable trainer."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import socket
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from moe_transformer.experiment import run_to_step
from moe_transformer.runtime import environment, select_device, write_json
from scripts.final_study import (collect_registry, freeze_training_environment, load_plan,
                                 model_cost_audit, prepare_protocol, relative)


def run_plan(plan, owner, stage, device="cuda", only=None):
    prepare_protocol(plan)
    selected_device = select_device(device)
    freeze_training_environment(plan, selected_device)
    cells = [row for row in plan["cells"] if row["owner"] == owner and (not only or row["run_id"] == only)]
    if not cells:
        raise ValueError("No assigned cell matches owner/--only")
    previous_cwd = Path.cwd()
    try:
        os.chdir(plan["root"])
        for cell in cells:
            config = plan["configs"][cell["run_id"]]
            path = plan["artifacts"] / "resolved_configs" / f"{cell['run_id']}.yaml"
            target = plan["raw"]["pilot_steps"] if stage == "pilot" else config.training.max_steps
            # Always retain the same pilot evaluation opportunity, even when
            # the caller starts directly with --stage complete.
            targets = [target] if stage == "pilot" else [plan["raw"]["pilot_steps"], target]
            activity_path = plan["runs_root"] / cell["group"] / cell["model_id"] / "activity.json"
            activity = {"state": "running", "run_id": cell["run_id"], "stage": stage,
                        "pid": os.getpid(), "host": socket.gethostname()}
            write_json(activity_path, activity)
            try:
                for current_target in targets:
                    print(f"\n{cell['run_id']}: {stage}, absolute target {current_target}", flush=True)
                    run_to_step(path, plan["runs_root"] / cell["group"], cell["model_id"],
                                current_target, str(selected_device))
                activity["state"] = "finished"
            except BaseException as error:
                activity.update(state="interrupted", error=str(error))
                raise
            finally:
                write_json(activity_path, activity)
                collect_registry(plan)
    finally:
        os.chdir(previous_cwd)
    return collect_registry(plan)[0]


def preflight(plan, device="cpu"):
    protocol = prepare_protocol(plan)
    selected = select_device(device)
    report = {"schema_version": 1, "protocol": protocol,
              "environment": environment(selected, "fp32" if selected.type == "cpu" else "fp16"),
              "model_costs": model_cost_audit(plan), "scope_cells": len(plan["cells"]),
              "training_executed": False, "real_test_scored": False,
              "automatic_scope_reduction": False}
    if selected.type == "cuda" and "T4" not in report["environment"]["device_name"]:
        raise ValueError("Select the designated T4 runtime")
    write_json(plan["artifacts"] / "validation" / f"preflight_{selected.type}.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default="configs/final/study.yaml")
    parser.add_argument("--owner", choices=("person1", "person2"), default="person1")
    parser.add_argument("--stage", choices=("pilot", "complete"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--only", help="One assigned run ID, such as M6_seed0")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--status", action="store_true")
    action.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    plan = load_plan(args.plan)
    if args.preflight:
        print(json.dumps(preflight(plan, args.device), indent=2))
    elif args.dry_run:
        for row in plan["cells"]:
            if row["owner"] == args.owner and (not args.only or row["run_id"] == args.only):
                config = plan["configs"][row["run_id"]]
                print(json.dumps({**row, "pilot_steps": plan["raw"]["pilot_steps"],
                                  "planned_steps": config.training.max_steps,
                                  "directory": relative(plan["root"], plan["runs_root"] / row["group"] / row["model_id"]),
                                  "action": "validate then resume or skip; never change scope"}))
    elif args.status:
        registry, _ = collect_registry(plan)
        for row in registry["runs"]:
            print(f"{row['run_id']:12s} {row['owner']:7s} {row['status']:10s} "
                  f"{row['completed_steps']:4d}/{row['planned_steps']}")
    elif args.stage:
        run_plan(plan, args.owner, args.stage, args.device, args.only)
    else:
        parser.error("Choose --stage, --preflight, --status, or --dry-run")


if __name__ == "__main__":
    main()
