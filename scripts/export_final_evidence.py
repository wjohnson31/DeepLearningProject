"""Assemble the versioned evidence release from analyses that already exist."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from moe_transformer.plotting import plot_architecture
from moe_transformer.runtime import source_identity, write_json
from scripts.final_study import load_plan, read_json


COPIES = (
    ("dev_analysis/results.csv", "results.csv"),
    ("dev_analysis/paired_comparisons.csv", "paired_comparisons.csv"),
    ("dev_analysis/hypotheses.json", "hypotheses.json"),
    ("dev_analysis/findings.md", "findings.md"),
    ("dev_analysis/routing_metrics.json", "routing_metrics.json"),
    ("test_analysis/results.csv", "test_results.csv"),
    ("test_analysis/hypotheses.json", "test_hypotheses.json"),
    ("profiling/profiling.csv", "profiling.csv"),
    ("profiling/profiling.json", "profiling.json"),
    ("qualitative/qualitative.json", "qualitative.json"),
    ("qualitative/error_analysis.csv", "error_analysis.csv"),
)


def _require(path):
    if not path.is_file():
        raise FileNotFoundError(f"Final release is missing an input, and no number was invented: {path}")
    return path


def _copy(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def data_summary(plan):
    metadata = read_json(Path(next(iter(plan["configs"].values())).data.output_dir) / "metadata.json")
    summary = {key: value for key, value in metadata.items() if key != "story_ids"}
    summary.update({
        "domain": "English synthetic children's stories from TinyStories",
        "known_limits": [
            "source-order subset of one synthetic domain",
            "narrow scale and a 128-token context",
            "exact deduplication only, with no data augmentation",
            "tokenizer fitted on training stories",
            "stories are packed with EOS and attention is not reset there",
            "the label space is the 4096-token vocabulary, not balanced classes",
        ],
    })
    return summary


def contributions():
    return {"schema_version": 1, "people": [
        {"name": "Karan", "role": "Part A", "work": [
            "Froze the 18-cell protocol, D2 widths, and guarded test evaluation.",
            "Trained D1/M1 at seeds 0, 1, and 2 and M4/M5/M6 at seed 0 on T4/FP16.",
            "Collected development reproductions in artifacts/final/person1/."
        ]},
        {"name": "William", "role": "Part B", "work": [
            "Restored the Part A runs and added the analysis, profiling, qualitative, test, export, and validation scripts.",
            "The nine remaining training cells, CUDA profiling, and real test scores stay pending until a T4 run is returned."
        ]},
    ]}


def positioning():
    return {"schema_version": 1, "lines": [
        "Vaswani et al. 2017 supply the causal Transformer backbone used in every block.",
        "Shazeer et al. 2017 and Fedus et al. 2022 supply token-choice expert routing and load balancing; this study keeps full-softmax gate weights for the selected experts.",
        "Zoph et al. 2022 motivate the router z-loss used on every MoE variant, including the zero-balance control.",
        "Zhou et al. 2022 describe expert-choice routing, which this project does not implement.",
        "Eldan and Li 2023 supply the TinyStories setting and the reason a small decoder can be studied on one T4.",
    ]}


def export_release(plan, sources, output):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Release directory already exists: {output}")
    sources = Path(sources)
    dev = read_json(_require(sources / "dev_analysis/hypotheses.json"))
    test = read_json(_require(sources / "test_analysis/hypotheses.json"))
    profiling = read_json(_require(sources / "profiling/profiling.json"))
    if not dev.get("matrix_complete") or not test.get("matrix_complete"):
        raise ValueError("Dev and test analyses must cover the activated matrix before a release is assembled")
    if not profiling.get("counts_as_study_evidence"):
        raise ValueError("Profiling is present but is not the CUDA study benchmark")
    _require(sources / "qualitative/qualitative.json")
    output.mkdir(parents=True)
    copied = []
    for source, name in COPIES:
        _copy(_require(sources / source), output / name)
        copied.append(name)
    for figure in (sources / "dev_analysis/figures").glob("*"):
        if figure.is_file():
            _copy(figure, output / "figures" / figure.name)
            copied.append(f"figures/{figure.name}")
    for trace in (sources / "profiling/traces").glob("*.json"):
        _copy(trace, output / "traces" / trace.name)
        copied.append(f"traces/{trace.name}")
    for raw in (sources / "profiling/raw").glob("*.json"):
        _copy(raw, output / "profiling_raw" / raw.name)
        copied.append(f"profiling_raw/{raw.name}")
    write_json(output / "data_summary.json", data_summary(plan))
    write_json(output / "contributions.json", contributions())
    write_json(output / "related_work_notes.json", positioning())
    protocol = read_json(plan["artifacts"] / "protocol.json")
    write_json(output / "reproducibility.json", {
        "protocol_id": protocol["protocol_id"], "code_identity": source_identity()["sha256"],
        "data_identity": protocol["data_identity"], "hardware": "Tesla T4", "precision": "fp16",
        "primary_checkpoint": "endpoint", "commands": [
            "python scripts/analyze_final_results.py --split dev --output artifacts/final/evidence/dev_analysis",
            "python scripts/analyze_final_results.py --split test --output artifacts/final/evidence/test_analysis",
            "python scripts/profile_final_models.py --device cuda --output artifacts/final/evidence/profiling",
            "python scripts/final_qualitative.py --device cuda --output artifacts/final/evidence/qualitative",
            "python scripts/run_final_evaluation.py --write-freeze",
            "python scripts/run_final_evaluation.py --device cuda --output artifacts/final/evidence/test",
            "python scripts/export_final_evidence.py --sources artifacts/final/evidence --output artifacts/final/evidence/release_v1",
        ]})
    import yaml
    config = yaml.safe_load((plan["artifacts"] / "resolved_configs" / "D1_seed0.yaml").read_text(encoding="utf-8"))
    plot_architecture(config, output / "figures")
    write_json(output / "comparisons.json", {"dev": dev, "test": test})
    manifest = {path.relative_to(output).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(output.rglob("*")) if path.is_file() and path.name != "artifact_manifest.json"}
    write_json(output / "artifact_manifest.json", {"files": manifest, "copied": copied})
    return {"files": len(manifest)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default="configs/final/study.yaml")
    parser.add_argument("--sources", default="artifacts/final/evidence")
    parser.add_argument("--output", default="artifacts/final/evidence/release_v1")
    args = parser.parse_args()
    print(json.dumps(export_release(load_plan(args.plan), args.sources, args.output), indent=2))


if __name__ == "__main__":
    main()
