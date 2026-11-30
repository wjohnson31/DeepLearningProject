"""Plot only measured development evaluations from one or more runs."""
import argparse
import csv
import json
import os
from pathlib import Path
import re

import yaml

from .routing_stats import summarize_counts

os.environ.setdefault("MPLCONFIGDIR", str(Path("tmp/matplotlib").resolve()))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def _save_figure(figure, path):
    figure.savefig(path.parent / (path.name + ".png"), dpi=200)
    figure.savefig(path.parent / (path.name + ".pdf"))
    plt.close(figure)


def plot_utilization(directory, history, config, output):
    """Compare first/last trained evaluations; counts cover each whole dev set."""
    trained = [row for row in history if row["step"] > 0 and row.get("routing_counts")]
    if not trained:
        return
    points = [trained[0]] if len(trained) == 1 else [trained[0], trained[-1]]
    layers = list(points[-1]["routing_counts"])
    figure, axes = plt.subplots(len(layers), len(points), figsize=(max(5.2, 4 * len(points)), 3 * len(layers) + .4),
                                squeeze=False, layout="constrained")
    for row_index, layer in enumerate(layers):
        for column, point in enumerate(points):
            counts = point["routing_counts"][layer]
            summary = summarize_counts(counts, point["target_tokens"], config["model"]["top_k"])
            ax = axes[row_index, column]
            ax.bar(range(1, len(counts) + 1), summary["fractions"], color="#397c93")
            ax.axhline(1 / len(counts), color="#b75e38", linestyle="--", linewidth=1)
            ax.set(xticks=range(1, len(counts) + 1), ylim=(0, 1), xlabel="Expert",
                   ylabel="Assignment share",
                   title=f"{layer}, update {point['step']}\n"
                         f"Normalized entropy {summary['normalized_entropy']:.3f}")
    suffix = "partial trial" if trained[-1]["step"] < config["training"]["max_steps"] else "completed run"
    figure.suptitle(f"{directory.name}\n{suffix}: development assignment shares", fontsize=10)
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", directory.name)
    _save_figure(figure, output / f"expert_utilization_{name}")


def plot_architecture(config, output):
    """Vector-exportable teaser for the actual shared decoder and sparse FFNs."""
    figure, ax = plt.subplots(figsize=(12, 6), layout="constrained")
    ax.set(xlim=(-.5, 12), ylim=(-1.8, 5.1))
    ax.axis("off")
    m, data = config["model"], config["data"]

    def box(x, y, width, text, color="#e8eef0", height=.85):
        ax.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.05",
                                   facecolor=color, edgecolor="#34515d", linewidth=1))
        ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=9)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="->",
                                    mutation_scale=12, color="#34515d"))

    for y, label, sparse in [(3.5, "D1: dense", False), (1.9, "M1 / M6: MoE", True)]:
        ax.text(0, y + 1, label, fontsize=12, weight="bold")
        box(0, y, 1.3, "Token IDs [B, S]\nToken + position\nembeddings")
        previous = 1.3
        for index in range(m["n_layers"]):
            x = 1.7 + index * 1.7
            uses_moe = sparse and index in m["moe_layers"]
            box(x, y, 1.35, f"Block {index + 1}\nCausal attention\n{'MoE' if uses_moe else 'Dense'} FFN",
                "#c8e8db" if uses_moe else "#e8eef0")
            arrow(previous + .04, y + .42, x - .08, y + .42)
            previous = x + 1.35
        box(8.6, y, 2.1, "Final norm + tied head\nNext-token logits")
        arrow(previous + .04, y + .42, 8.52, y + .42)
    box(.4, -.1, 1.5, "FFN inputs\n[B, S, d]")
    box(2.4, -.1, 1.7, f"FP32 router\nTop-{m['top_k']} of {m['num_experts']}", "#c8e8db")
    box(4.6, -.1, 2.1, f"Selected FFN experts\n{m['d_model']} → {m['d_ff']} → {m['d_model']}", "#c8e8db")
    box(7.2, -.1, 2.3, "Gate-weighted scatter\nResidual connection")
    for x1, x2 in [(1.9, 2.4), (4.1, 4.6), (6.7, 7.2)]:
        arrow(x1 + .04, .32, x2 - .08, .32)
    ax.text(.4, -1, f"{data['context_length']}-token context · {m['n_layers']} pre-norm blocks · "
            f"width {m['d_model']} · {m['n_heads']} attention heads · vocabulary {data['vocab_size']:,}", fontsize=10)
    ax.text(.4, -1.5, "Every token is processed; selected gates retain full-softmax probabilities. "
            "M6 changes the balancing coefficient, not the architecture.", fontsize=9)
    _save_figure(figure, Path(output) / "architecture")


def plot_runs(run_dirs, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
    rows = []
    for directory in map(Path, run_dirs):
        result = json.loads((directory / "results.json").read_text(encoding="utf-8"))
        history = json.loads((directory / "evaluations.json").read_text(encoding="utf-8"))
        config = yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8"))
        label = f"{directory.name} ({result['status']})"
        if result["source"] == "synthetic-smoke-only":
            label += " — synthetic check"
        ax.plot([row["token_exposures"] / 1e6 for row in history],
                [row["ce"] for row in history], marker="o", markersize=4, label=label)
        rows.append({k: v for k, v in result.items() if not isinstance(v, dict)})
        plot_utilization(directory, history, config, output)
    ax.set(xlabel="Training target-token exposures (millions)", ylabel="Development cross-entropy (nats)",
           title="Development learning trajectories")
    ax.grid(alpha=.2)
    ax.legend(fontsize=8)
    _save_figure(fig, output / "learning_curve")
    keys = sorted(set().union(*(row.keys() for row in rows)))
    with (output / "results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--output", default="artifacts/figures")
    args = parser.parse_args()
    print(plot_runs(args.runs, args.output))


if __name__ == "__main__":
    main()
