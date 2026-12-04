"""Static report figures from saved measurements; no training or inference."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import statistics

import numpy as np

from moe_transformer.plotting import plt, _save_figure
from moe_transformer.routing_stats import summarize_counts
from scripts.final_analysis import CORE_MODELS, ROUTING_MODELS, persistent_neglect, sample_sd
from scripts.final_study import write_csv


COLORS = {"D1": "#596573", "M1": "#247ba0", "M4": "#c76b31", "M5": "#8c6bb1", "M6": "#168b75"}
EXPERT_COLORS = ("#247ba0", "#e9a23b", "#168b75", "#a66c9b")


def quality_cost_figure(aggregates, profiling, output):
    test = {r["model_id"]: r for r in aggregates if r["split"] == "test" and r["role"] == "endpoint"}
    measured = {r["model_id"]: r for r in profiling["runs"]}
    figure, axes = plt.subplots(1, 2, figsize=(9.5, 3.9), layout="constrained", gridspec_kw={"width_ratios": [1.3, 1]})
    axis = axes[0]
    for y, model in enumerate(CORE_MODELS):
        row = test[model]
        axis.errorbar(row["mean_perplexity"], y, xerr=row["sample_sd_perplexity"], fmt="o",
                      color=COLORS[model], capsize=4, markersize=7, linewidth=1.6)
        axis.annotate(f"{row['mean_perplexity']:.3f}", (row["mean_perplexity"], y),
                      xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9)
    axis.set(yticks=range(5), yticklabels=CORE_MODELS, xlabel="Held-out test perplexity (lower is better)",
             title="Predictive quality: 3 seeds", ylim=(-.6, 4.6))
    axis.invert_yaxis()
    axis.grid(axis="x", alpha=.2)
    dense, moe = measured["D1"], measured["M1"]
    ratios = [moe["mean_update_seconds"] / dense["mean_update_seconds"],
              moe["peak_allocated_cuda_bytes"] / dense["peak_allocated_cuda_bytes"]]
    axis = axes[1]
    axis.barh([0, 1], [1, 1], height=.24, color=COLORS["D1"], label="D1 dense")
    axis.barh([.27, 1.27], ratios, height=.24, color=COLORS["M1"], label="M1 MoE")
    for y, value in zip([.27, 1.27], ratios):
        axis.text(value + .04, y, f"{value:.2f}x", va="center", fontsize=10, weight="bold")
    axis.set(yticks=[.135, 1.135], yticklabels=["Update latency", "Allocated memory"],
             xlabel="Relative to D1 (lower is better)", xlim=(0, max(ratios) + .5),
             title="Measured cost: T4 / FP16")
    axis.invert_yaxis()
    axis.legend(loc="lower right", fontsize=8)
    axis.grid(axis="x", alpha=.2)
    improvement = 100 * (test["D1"]["mean_perplexity"] - test["M1"]["mean_perplexity"]) / test["D1"]["mean_perplexity"]
    figure.suptitle(f"MoE: {improvement:.1f}% lower perplexity with {ratios[0]:.2f}x update latency", fontsize=13, weight="bold")
    figure.supxlabel("Quality: endpoint mean +/- sample SD; cost: seed-0 checkpoints, 3 x 100 timed updates after 20 warmups.", fontsize=8)
    _save_figure(figure, output / "quality_cost_teaser")


def routing_source(registry):
    rows, diagnostics, neglect = [], [], []
    for run in registry["runs"]:
        if run["model_id"] not in ROUTING_MODELS:
            continue
        for layer, info in persistent_neglect(run["evaluations"]).items():
            for event in info["persistent_neglect"]:
                neglect.append({"run_id": run["run_id"], "layer": layer, **event})
        for point in run["evaluations"]:
            if point["step"] <= 0:
                continue
            for layer, counts in point.get("routing_counts", {}).items():
                summary = summarize_counts(counts, point["target_tokens"], run["config"]["model"]["top_k"])
                common = {"run_id": run["run_id"], "model_id": run["model_id"], "seed": run["seed"],
                          "layer": layer, "step": point["step"], "target_tokens": point["target_tokens"]}
                diagnostics.append({**common, "normalized_entropy": summary["normalized_entropy"],
                                    "max_share": summary["max_share"], "inactive_experts": len(summary["inactive_experts"])})
                for expert, (count, fraction) in enumerate(zip(counts, summary["fractions"])):
                    rows.append({**common, "expert": expert, "assignments": count, "assignment_share": fraction})
    return rows, diagnostics, neglect


def routing_figures(registry, output):
    shares, diagnostics, neglect = routing_source(registry)
    write_csv(output / "routing_shares_source.csv", shares)
    write_csv(output / "routing_diagnostics_source.csv", diagnostics)
    grouped = defaultdict(list)
    for row in shares:
        grouped[row["model_id"], row["layer"], row["step"], row["expert"]].append(row)
    pooled = []
    for (model, layer, step, expert), values in sorted(grouped.items()):
        # Pool raw assignments first, then normalize. Every compared run uses k=1.
        pooled.append({"model_id": model, "layer": layer, "step": step, "expert": expert,
                       "assignment_share": sum(v["assignments"] for v in values) / sum(v["target_tokens"] for v in values),
                       "sample_sd_share": sample_sd([v["assignment_share"] for v in values]), "n": len(values)})
    write_csv(output / "routing_shares_pooled.csv", pooled)
    snapshots = [r for r in pooled if r["step"] in (200, 2500, 5000)]
    write_csv(output / "routing_snapshots.csv", snapshots)
    summaries = []
    for layer in ("layer_2", "layer_4"):
        for model in ROUTING_MODELS:
            steps = sorted({r["step"] for r in diagnostics if r["model_id"] == model and r["layer"] == layer})
            for step in steps:
                selected = [r for r in diagnostics if r["model_id"] == model and r["layer"] == layer and r["step"] == step]
                for metric in ("normalized_entropy", "max_share", "inactive_experts"):
                    values = [r[metric] for r in selected]
                    summaries.append({"model_id": model, "layer": layer, "step": step, "metric": metric,
                                      "mean": statistics.mean(values), "sample_sd": sample_sd(values), "n": len(values)})
    write_csv(output / "routing_diagnostics_summary.csv", summaries)
    figure, axes = plt.subplots(2, 2, figsize=(10, 6.3), layout="constrained")
    for j, layer in enumerate(("layer_2", "layer_4")):
        matrix = np.array([[next(r["assignment_share"] for r in shares if r["model_id"] == model and r["seed"] == 0
                                and r["layer"] == layer and r["step"] == step and r["expert"] == expert)
                            for step in (200, 2500, 5000) for expert in range(4)] for model in ROUTING_MODELS])
        axis = axes[0, j]
        heatmap = axis.imshow(matrix, vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
        axis.set(yticks=range(4), yticklabels=ROUTING_MODELS, xticks=range(12),
                 xticklabels=[str(e+1) for _ in range(3) for e in range(4)], xlabel="Expert within each update group",
                 title=f"Block {2 if j == 0 else 4}: seed-0 assignment shares")
        axis.set_title(f"Block {2 if j == 0 else 4}: seed-0 assignment shares", pad=29)
        for boundary in (3.5, 7.5):
            axis.axvline(boundary, color="white", linewidth=3)
        for k, step in enumerate((200, 2500, 5000)):
            axis.text((2+4*k)/12, 1.02, f"{step:,} updates", transform=axis.transAxes, ha="center", fontsize=8)
        for i in range(4):
            for k in range(12):
                axis.text(k, i, f"{matrix[i,k]:.2f}", ha="center", va="center", fontsize=7,
                          color="white" if matrix[i,k]>.5 else "#193044")
        figure.colorbar(heatmap, ax=axis, shrink=.85, label="Assignment share")
        axis = axes[1, j]
        for model in ROUTING_MODELS:
            selected = [r for r in summaries if r["layer"] == layer and r["model_id"] == model and r["metric"] == "normalized_entropy"]
            x = [r["step"] for r in selected]
            means = [r["mean"] for r in selected]
            sd = [r["sample_sd"] or 0 for r in selected]
            axis.plot(x, means, color=COLORS[model], label=model, linewidth=1.5)
            axis.fill_between(x, [max(0,a-b) for a,b in zip(means,sd)], [min(1,a+b) for a,b in zip(means,sd)], color=COLORS[model], alpha=.14)
        axis.set(xlabel="Completed optimizer updates", ylabel="Normalized assignment entropy", ylim=(.65,1.01), yticks=[.7,.8,.9,1.0])
        axis.grid(alpha=.2)
    axes[1,0].legend(fontsize=8, ncol=2)
    figure.suptitle("Balancing changes expert usage: early / middle / endpoint shares and routing entropy", fontsize=12)
    figure.supxlabel("Full development evaluations. Shares: seed-0 illustrations, local expert IDs. Entropy: 3-seed mean +/- sample SD.", fontsize=8)
    _save_figure(figure, output / "routing_analysis")
    return {"persistent_neglect_events": neglect,
            "any_inactive_experts": any(r["inactive_experts"] > 0 for r in diagnostics),
            "snapshot_steps": [200, 2500, 5000], "snapshots": [r for r in summaries if r["step"] in (200, 2500, 5000)]}


def learning_figure(registry, output):
    from scripts.final_analysis import _mean_curve
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    source = []
    for model in CORE_MODELS:
        rows = [r for r in registry["runs"] if r["model_id"] == model]
        curve = _mean_curve(rows)
        flops = rows[0]["forward_matmul_flops_per_token"]
        for panel, axis in enumerate(axes):
            displayed = curve if panel == 0 else [p for p in curve if p["step"] >= 3000]
            x = [p["token_exposures"]/(1e6 if panel==0 else 1e12/flops) for p in displayed]
            means = [p["mean_ce"] for p in displayed]
            sd = [p["sample_sd_ce"] for p in displayed]
            axis.plot(x, means, label=model, color=COLORS[model], linewidth=1.5)
            axis.fill_between(x, [a-b for a,b in zip(means,sd)], [a+b for a,b in zip(means,sd)], color=COLORS[model], alpha=.15)
        source.extend({"model_id":model, **p, "estimated_forward_matmul_flops":p["token_exposures"]*flops} for p in curve)
    axes[0].set(xlabel="Training target-token exposures (millions)", ylabel="Development CE (nats/token)")
    axes[1].set(xlabel="Estimated forward matmul work (teraFLOP)", ylabel="Development CE (nats/token)", title="Late training: updates 3,000-5,000")
    for axis in axes:
        axis.grid(alpha=.2)
    axes[0].legend(fontsize=8, ncol=2)
    figure.suptitle("Learning at the same exposure budget: mean +/- sample SD across 3 seeds", fontsize=12)
    figure.supxlabel("Forward-work proxy excludes backward, dispatch/indexing, activations, norm/softmax and other small operations.", fontsize=8)
    _save_figure(figure, output / "learning_curves")
    write_csv(output / "learning_curves_source.csv", source)


def architecture_figure(output):
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    figure, ax = plt.subplots(figsize=(10.5, 5.4), layout="constrained")
    ax.set(xlim=(0, 12), ylim=(-1.8, 5.1))
    ax.axis("off")
    def box(x, y, width, label, color="#edf1f4", height=.8):
        ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=.06", facecolor=color, edgecolor="#465768"))
        ax.text(x+width/2, y+height/2, label, ha="center", va="center", fontsize=9)
    def arrow(x1, y, x2):
        ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle="->", mutation_scale=13, color="#465768"))
    box(.2, 3.5, 1.8, "Token + position\nembeddings")
    box(2.5, 3.5, 3.5, "4 pre-norm decoder blocks\ncausal attention + FFN", "#dbeaf1")
    box(6.5, 3.5, 2.2, "Final norm\ntied vocabulary head")
    box(9.2, 3.5, 2.3, "Next-token logits\n[B, 128, 4096]")
    for a,b in ((2.05,2.4),(6.05,6.4),(8.75,9.1)): arrow(a,3.9,b)
    ax.text(.2, 2.9, "Shared: width 192, 4 attention heads, context 128; MoE replaces FFNs in blocks 2 and 4.", fontsize=10)
    box(.3, 1.65, 2.3, "D1 dense FFN\n192 -> 768 -> 192")
    box(3.15, 1.65, 2.4, "FP32 router\nfull expert softmax", "#d7eee6")
    box(6.1, 1.65, 2.4, "Token top-k dispatch\n4 or 8 experts\n192 -> 768 -> 192", "#d7eee6")
    box(9.05, 1.65, 2.4, "Weighted expert outputs\nscatter + residual", "#d7eee6")
    for a,b in ((5.6,6.0),(8.55,8.95)): arrow(a,2.05,b)
    ax.text(3.15, .95, "Every token reaches k experts; no capacity dropping and no top-k gate renormalization.", fontsize=9)
    ax.text(.3, .15, r"$L_{\mathrm{train}}=L_{\mathrm{CE}}+\alpha(u)\,\langle L_{\mathrm{bal}}\rangle+0.001\,\langle L_z\rangle$", fontsize=15)
    ax.text(.3, -.45, "M1: alpha=0.01; M4: alpha=0; M5: alpha=0.001; M6: 0.01 -> 0.001 over the first 2,500 update indices.", fontsize=9)
    ax.text(.3, -.95, "M4 retains z-loss. Auxiliary losses are averaged over MoE layers; evaluation reports pure token-weighted CE.", fontsize=9)
    ax.text(.3, -1.45, "Primary: fixed 5,000-update endpoint. Secondary: lowest development CE; both roles frozen before test scoring.", fontsize=9)
    _save_figure(figure, output / "architecture")


def create_report_figures(registry, aggregates, profiling, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.size": 9, "axes.titlesize": 10, "pdf.fonttype": 42, "ps.fonttype": 42}):
        quality_cost_figure(aggregates, profiling, output)
        outcomes = routing_figures(registry, output)
        learning_figure(registry, output)
        architecture_figure(output)
    return outcomes
