"""Statistical and routing summaries for the frozen final study.

These helpers read saved registries. They do not train, score the test split,
or drop a cell because a run is missing.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import statistics

from moe_transformer.schedules import balancing_coefficient
from scripts.final_study import write_csv


CORE_PAIRS = (("M1", "D1"), ("M1", "M4"), ("M6", "M1"), ("M6", "M5"))
ARCHITECTURE_PAIRS = (("M2", "M1"), ("M3", "M1"), ("M3", "D2"))
CORE_MODELS = ("D1", "M1", "M4", "M5", "M6")
ROUTING_MODELS = ("M1", "M4", "M5", "M6")
RESULT_FIELDS = (
    "run_id", "model_id", "seed", "owner", "status", "split", "role", "policy",
    "ce", "perplexity", "selected_or_endpoint_step", "token_exposures",
    "evaluated_target_tokens", "parameters", "forward_matmul_flops_per_token",
    "estimated_forward_matmul_flops", "training_seconds", "elapsed_seconds",
    "checkpoint_sha256", "source_identity", "data_identity",
)


def sample_sd(values):
    """Sample standard deviation. A single value has no sample SD."""
    if len(values) < 2:
        return None
    return statistics.stdev(values)


def index_runs(registry):
    found = {}
    for row in registry["runs"]:
        key = (row["model_id"], int(row["seed"]))
        if key in found:
            raise ValueError(f"Duplicate model/seed row: {row['model_id']} seed {row['seed']}")
        found[key] = row
    return found


def activated_keys(plan):
    return {(row["model_id"], int(row["seed"])) for row in plan["cells"]}


def _checkpoint(row, role):
    return (row.get("checkpoints") or {}).get(role) or {}


def measurement(row, split, role):
    """Return CE and perplexity for one role. Test numbers never come from dev fields."""
    if split == "dev":
        if row.get("status") != "complete":
            return None
        if role == "endpoint":
            ce, perplexity, step = row.get("endpoint_dev_ce"), row.get("endpoint_dev_perplexity"), row.get("completed_steps")
        elif role == "best_dev":
            ce, perplexity, step = row.get("best_dev_ce"), row.get("best_dev_perplexity"), row.get("selected_checkpoint_step")
        else:
            raise ValueError(f"Unknown checkpoint role: {role}")
        if ce is None or perplexity is None:
            return None
        return {"ce": ce, "perplexity": perplexity, "step": step,
                "checkpoint_sha256": _checkpoint(row, role).get("sha256"), "split": "dev"}
    if split != "test":
        raise ValueError("split must be dev or test")
    matches = [item for item in row.get("test_evaluations") or []
               if item.get("role") == role and item.get("split") == "test"]
    if len(matches) != 1 or matches[0].get("ce") is None:
        return None
    item = matches[0]
    if item.get("perplexity") is None:
        raise ValueError(f"Test record missing perplexity: {row['run_id']} {role}")
    return {"ce": item["ce"], "perplexity": item["perplexity"], "step": item.get("step"),
            "checkpoint_sha256": item.get("checkpoint_sha256"), "split": "test"}


def result_rows(registry, split):
    rows = []
    for row in registry["runs"]:
        for role, policy in (("endpoint", "endpoint"), ("best_dev", "best_dev")):
            measured = measurement(row, split, role)
            exposures = row.get("token_exposures")
            flops = row.get("forward_matmul_flops_per_token")
            rows.append({
                "run_id": row["run_id"], "model_id": row["model_id"], "seed": row["seed"],
                "owner": row.get("owner"), "status": row.get("status"), "split": split,
                "role": role, "policy": policy,
                "ce": None if measured is None else measured["ce"],
                "perplexity": None if measured is None else measured["perplexity"],
                "selected_or_endpoint_step": None if measured is None else measured["step"],
                "token_exposures": exposures, "evaluated_target_tokens": row.get("evaluated_target_tokens"),
                "parameters": row.get("parameters"), "forward_matmul_flops_per_token": flops,
                "estimated_forward_matmul_flops": None if exposures is None or flops is None else exposures * flops,
                "training_seconds": row.get("training_seconds"), "elapsed_seconds": row.get("elapsed_seconds"),
                "checkpoint_sha256": None if measured is None else measured["checkpoint_sha256"],
                "source_identity": row.get("source_identity"), "data_identity": row.get("data_identity"),
            })
    return rows


def _pair_records(by_key, first, second, split, role, allowed_keys):
    seeds = sorted(seed for seed in {key[1] for key in allowed_keys if key[0] == first}
                   & {key[1] for key in allowed_keys if key[0] == second})
    complete, missing = [], []
    for seed in seeds:
        left, right = by_key.get((first, seed)), by_key.get((second, seed))
        if left is None or right is None or left.get("status") != "complete" or right.get("status") != "complete":
            missing.append(seed)
            continue
        a, b = measurement(left, split, role), measurement(right, split, role)
        if a is None or b is None:
            missing.append(seed)
            continue
        complete.append({"seed": seed, "first_ce": a["ce"], "second_ce": b["ce"],
                         "ce_difference": a["ce"] - b["ce"],
                         "first_perplexity": a["perplexity"], "second_perplexity": b["perplexity"],
                         "perplexity_difference": a["perplexity"] - b["perplexity"],
                         "relative_perplexity_change": (a["perplexity"] - b["perplexity"]) / b["perplexity"]})
    summary = {"first": first, "second": second, "split": split, "policy": role,
               "declared_seeds": seeds, "paired_seeds": [item["seed"] for item in complete],
               "missing_seeds": missing, "n": len(complete),
               "negative_ce_difference_means": f"{first} has lower CE than {second}",
               "per_seed": complete}
    if complete:
        summary.update(mean_ce_difference=statistics.mean(item["ce_difference"] for item in complete),
                       sample_sd_ce_difference=sample_sd([item["ce_difference"] for item in complete]),
                       mean_perplexity_first=statistics.mean(item["first_perplexity"] for item in complete),
                       sample_sd_perplexity_first=sample_sd([item["first_perplexity"] for item in complete]),
                       mean_perplexity_second=statistics.mean(item["second_perplexity"] for item in complete),
                       sample_sd_perplexity_second=sample_sd([item["second_perplexity"] for item in complete]),
                       mean_perplexity_difference=statistics.mean(item["perplexity_difference"] for item in complete),
                       per_seed_relative_perplexity_change=[item["relative_perplexity_change"] for item in complete])
    else:
        summary.update(mean_ce_difference=None, sample_sd_ce_difference=None)
    summary["replicated"] = len(complete) >= 3 and not missing
    summary["single_seed_only"] = len(complete) == 1
    return summary


def paired_comparisons(registry, plan, split):
    by_key = index_runs(registry)
    allowed = activated_keys(plan)
    unexpected = sorted(set(by_key) - allowed)
    if unexpected:
        raise ValueError(f"Registry contains cells outside the activated matrix: {unexpected}")
    rows = [_pair_records(by_key, first, second, split, role, allowed)
            for first, second in CORE_PAIRS + ARCHITECTURE_PAIRS
            for role in ("endpoint", "best_dev")]
    return rows


def persistent_neglect(evaluations):
    """An expert is neglected when it receives zero assignments on two consecutive dev evaluations."""
    trained = [point for point in evaluations or [] if point.get("step", 0) > 0 and point.get("routing_metrics")]
    layers = {}
    if not trained:
        return layers
    for layer in trained[-1]["routing_metrics"]:
        events, previous, previous_step = [], None, None
        series = []
        for point in trained:
            metrics = point["routing_metrics"][layer]
            inactive = list(metrics.get("inactive_experts") or [])
            series.append({"step": point["step"], "fractions": metrics.get("fractions"),
                           "normalized_entropy": metrics.get("normalized_entropy"),
                           "max_share": metrics.get("max_share"), "inactive_experts": inactive,
                           "target_tokens": point.get("target_tokens")})
            if previous is not None:
                shared = sorted(set(previous) & set(inactive))
                if shared:
                    events.append({"steps": [previous_step, point["step"]], "experts": shared})
            previous, previous_step = inactive, point["step"]
        layers[layer] = {"series": series, "persistent_neglect": events}
    return layers


def routing_report(registry):
    report = {}
    for row in registry["runs"]:
        if row["model_id"] not in ROUTING_MODELS or row.get("status") != "complete":
            continue
        report[row["run_id"]] = {"model_id": row["model_id"], "seed": row["seed"],
                                 "layers": persistent_neglect(row.get("evaluations"))}
    return report


def alpha_schedule(total_steps=5000):
    """M6 coefficient at the trainer's zero-based update index. Completed step 1 uses u=0."""
    return [{"completed_step": step, "update_index": step - 1,
             "alpha": balancing_coefficient(step - 1, total_steps, "scheduled", 0.01, 0.001)}
            for step in range(1, total_steps + 1)]


def _fmt(value, digits=6):
    if value is None:
        return "unavailable"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def missing_measurements(registry, plan, split):
    by_key = index_runs(registry)
    missing = []
    for model, seed in sorted(activated_keys(plan)):
        row = by_key.get((model, seed))
        run_id = f"{model}_seed{seed}"
        if row is None or row.get("status") != "complete":
            missing.append(run_id)
            continue
        if split == "test":
            for role in ("endpoint", "best_dev"):
                if measurement(row, "test", role) is None:
                    missing.append(f"{run_id}:{role}")
        elif measurement(row, "dev", "endpoint") is None or measurement(row, "dev", "best_dev") is None:
            missing.append(run_id)
    return missing


def hypotheses(registry, plan, split, pairs, missing):
    by_id = {(row["first"], row["second"], row["policy"]): row for row in pairs}
    def quality(first, second):
        return by_id[(first, second, "endpoint")]
    items = []
    h1 = quality("M1", "D1")
    items.append({"id": "H1", "question": "conditional capacity", "split": split, "policy": "endpoint",
                  "quality": h1, "interpretation": _quality_text("M1", "D1", h1),
                  "cost_note": "Quality and wall-clock time are separate. Analytical forward FLOPs are not measured speed."})
    h2 = quality("M1", "M4")
    items.append({"id": "H2", "question": "balancing", "split": split, "policy": "endpoint",
                  "quality": h2, "routing_separate": True,
                  "interpretation": _quality_text("M1", "M4", h2)})
    h3_m1, h3_m5 = quality("M6", "M1"), quality("M6", "M5")
    items.append({"id": "H3", "question": "schedule", "split": split, "policy": "endpoint",
                  "versus_m1": h3_m1, "versus_m5": h3_m5,
                  "interpretation": " ".join((_quality_text("M6", "M1", h3_m1), _quality_text("M6", "M5", h3_m5),
                                              "Beating only the weak fixed coefficient does not establish a schedule advantage."))})
    return {"schema_version": 1, "split": split, "primary_policy": "endpoint",
            "secondary_policy": "best_dev", "matrix_complete": not missing, "missing_runs": missing,
            "automatic_scope_reduction": False, "hypotheses": items,
            "perplexity_definition": "Perplexity is exp(CE) for each run. Means are means of those values, not exp(mean CE)."}


def _quality_text(first, second, row):
    if row["n"] == 0:
        return f"{first} versus {second} has no complete paired seeds on this split."
    spread = "sample SD unavailable for one pair" if row["n"] == 1 else f"sample SD {_fmt(row['sample_sd_ce_difference'])}"
    return (f"{first} minus {second} endpoint CE mean {_fmt(row['mean_ce_difference'])} "
            f"across {row['n']} seed(s) ({spread}). Negative means {first} has lower CE.")


def findings_markdown(summary):
    lines = ["# Final-study findings", "",
             f"Split: {summary['split']}. Primary checkpoint policy: fixed endpoint. Best-development results are secondary.",
             "Perplexity means are means of per-run exp(CE), not the exponential of mean CE.",
             ""]
    if summary["missing_runs"]:
        lines.append("Incomplete cells, still required unless a person records a smaller matrix: "
                     + ", ".join(summary["missing_runs"]) + ".")
        lines.append("")
    else:
        lines.append("Every activated cell has a complete result on this split.")
        lines.append("")
    for item in summary["hypotheses"]:
        lines.append(f"## {item['id']}")
        lines.append("")
        lines.append(item["interpretation"])
        lines.append("")
    lines.append("Routing counts are assignment shares. Uniform aggregate use is not evidence of semantic specialization.")
    lines.append("A measured training-time gap remains a cost result even when analytical forward FLOPs match.")
    lines.append("")
    return "\n".join(lines)


def _mean_curve(rows):
    grid = {}
    for row in rows:
        for point in row.get("evaluations") or []:
            if point.get("step", 0) <= 0:
                continue
            grid.setdefault(point["step"], []).append(point)
    curves = []
    for step in sorted(grid):
        points = grid[step]
        ces = [point["ce"] for point in points]
        curves.append({"step": step, "token_exposures": points[0]["token_exposures"],
                       "n": len(ces), "mean_ce": statistics.mean(ces), "sample_sd_ce": sample_sd(ces)})
    return curves


def save_figures(registry, output):
    from moe_transformer.plotting import plt, _save_figure
    output.mkdir(parents=True, exist_ok=True)
    complete = [row for row in registry["runs"] if row.get("status") == "complete" and row.get("evaluations")]
    if not complete:
        return []
    written = []
    curve_rows = []
    figure, axis = plt.subplots(figsize=(8, 4.8), layout="constrained")
    for model in CORE_MODELS:
        rows = [row for row in complete if row["model_id"] == model]
        if not rows:
            continue
        curve = _mean_curve(rows)
        x = [point["token_exposures"] / 1e6 for point in curve]
        means = [point["mean_ce"] for point in curve]
        line, = axis.plot(x, means, label=f"{model} mean (n={curve[-1]['n']})", linewidth=1.4)
        if all(point["sample_sd_ce"] is not None for point in curve):
            axis.fill_between(x, [point["mean_ce"] - point["sample_sd_ce"] for point in curve],
                              [point["mean_ce"] + point["sample_sd_ce"] for point in curve],
                              color=line.get_color(), alpha=.16, linewidth=0)
        curve_rows.extend({"model_id": model, **point} for point in curve)
    axis.set(xlabel="Target-token exposures (millions)", ylabel="Development CE (nats/token)")
    axis.grid(alpha=.25)
    axis.legend(fontsize=8, title="Bands: sample SD across seeds", title_fontsize=8)
    _save_figure(figure, output / "dev_ce_versus_exposures")
    written.append("dev_ce_versus_exposures")
    figure, axis = plt.subplots(figsize=(8, 4.8), layout="constrained")
    for model in CORE_MODELS:
        rows = [row for row in complete if row["model_id"] == model and row.get("forward_matmul_flops_per_token")]
        if not rows:
            continue
        curve = _mean_curve(rows)
        flops = rows[0]["forward_matmul_flops_per_token"]
        x = [point["token_exposures"] * flops / 1e12 for point in curve]
        line, = axis.plot(x, [point["mean_ce"] for point in curve], label=model, linewidth=1.4)
        if all(point["sample_sd_ce"] is not None for point in curve):
            axis.fill_between(x, [point["mean_ce"] - point["sample_sd_ce"] for point in curve],
                              [point["mean_ce"] + point["sample_sd_ce"] for point in curve],
                              color=line.get_color(), alpha=.16, linewidth=0)
    axis.set(xlabel="Estimated forward matmul work (exposures x FLOPs/token, tera)",
             ylabel="Development CE (nats/token)")
    axis.grid(alpha=.25)
    axis.legend(fontsize=8, title="Bands: sample SD across seeds", title_fontsize=8)
    _save_figure(figure, output / "dev_ce_versus_forward_work")
    written.append("dev_ce_versus_forward_work")
    schedule = [point for point in alpha_schedule() if point["completed_step"] % 50 == 0 or point["completed_step"] in (1, 2500, 5000)]
    figure, axis = plt.subplots(figsize=(8, 3.6), layout="constrained")
    axis.plot([point["completed_step"] for point in schedule], [point["alpha"] for point in schedule], color="#34515d")
    axis.set(xlabel="Completed optimizer update (step 1 uses schedule index 0)", ylabel="M6 balancing coefficient")
    axis.grid(alpha=.25)
    _save_figure(figure, output / "m6_alpha_schedule")
    written.append("m6_alpha_schedule")
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for row in complete:
        if row["model_id"] not in ROUTING_MODELS:
            continue
        for axis, layer in zip(axes, ("layer_2", "layer_4")):
            series = persistent_neglect(row.get("evaluations")).get(layer, {}).get("series") or []
            if series:
                axis.plot([point["step"] for point in series], [point["normalized_entropy"] for point in series],
                          label=f"{row['model_id']} seed {row['seed']}", linewidth=1)
    for axis, layer in zip(axes, ("Block 2", "Block 4")):
        axis.set(xlabel="Completed updates", ylabel="Normalized assignment entropy", ylim=(0, 1.02), title=layer)
        axis.grid(alpha=.25)
        if axis.lines:
            axis.legend(fontsize=6, ncol=2)
    _save_figure(figure, output / "routing_entropy")
    written.append("routing_entropy")
    write_csv(output / "learning_curves.csv", curve_rows)
    return written


def check_logged_alpha(logs, total_steps=5000):
    """Compare saved M6 log rows with the zero-based schedule. Returns the max absolute gap."""
    gaps = []
    for run_id, entries in (logs or {}).items():
        if not run_id.startswith("M6_"):
            continue
        for entry in entries:
            expected = balancing_coefficient(entry["step"] - 1, total_steps, "scheduled", 0.01, 0.001)
            gaps.append(abs(entry["alpha"] - expected))
    return {"rows": len(gaps), "max_abs_error": max(gaps) if gaps else None}


def analyze(registry, plan, split, output, logs=None, allow_partial=False, make_figures=True):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Analysis output already exists: {output}")
    index_runs(registry)
    missing = missing_measurements(registry, plan, split)
    amendment = plan["raw"].get("human_scope_decision")
    if missing and not allow_partial:
        raise ValueError("Activated matrix is incomplete: " + ", ".join(missing)
                         + ". No cell was dropped. Pass --allow-partial only to write a labeled partial analysis.")
    if amendment and not (amendment.get("approved_by") and amendment.get("instruction")):
        raise ValueError("A scope amendment must name the person and the instruction")
    output.mkdir(parents=True)
    rows = result_rows(registry, split)
    pairs = paired_comparisons(registry, plan, split)
    routing = routing_report(registry) if split == "dev" else {}
    summary = hypotheses(registry, plan, split, pairs, missing)
    summary["logged_alpha_check"] = check_logged_alpha(logs)
    summary["allow_partial"] = bool(allow_partial)
    summary["human_scope_decision"] = amendment
    from moe_transformer.runtime import write_json
    write_json(output / "hypotheses.json", summary)
    write_json(output / "routing_metrics.json", routing)
    write_json(output / "alpha_schedule.json", {"convention": "completed step 1 uses update index 0",
                                               "points": [point for point in alpha_schedule() if point["completed_step"] in (1, 1250, 2500, 5000)]})
    write_csv(output / "results.csv", rows, RESULT_FIELDS)
    flat_pairs = []
    for pair in pairs:
        exported = {key: value for key, value in pair.items() if key != "per_seed"}
        exported["per_seed_ce_differences"] = [item["ce_difference"] for item in pair["per_seed"]]
        exported["per_seed_relative_perplexity_change"] = [item["relative_perplexity_change"] for item in pair["per_seed"]]
        flat_pairs.append(exported)
    write_csv(output / "paired_comparisons.csv", flat_pairs)
    (output / "findings.md").write_text(findings_markdown(summary), encoding="utf-8")
    figures = save_figures(registry, output / "figures") if split == "dev" and make_figures else []
    manifest = {path.relative_to(output).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(output.rglob("*")) if path.is_file() and path.name != "artifact_manifest.json"}
    write_json(output / "artifact_manifest.json", {"files": manifest, "figures": figures, "split": split,
                                                   "matrix_complete": summary["matrix_complete"]})
    return summary
