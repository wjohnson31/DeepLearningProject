"""Assemble the report's four figures, tables and interpretations from saved results.

This command does not train models, select checkpoints or score test targets.
Historical packets remain intact. Use a new output directory for each revision.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import shutil
import statistics
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from moe_transformer.runtime import source_identity, write_json
from scripts.final_analysis import analyze, paired_comparisons, result_rows
from scripts.final_study import load_plan, read_json, write_csv
from scripts.report_figures import create_report_figures
from scripts.report_tables import export_tables, write_tex
from scripts.validate_final_packet import validate_complete


FIGURES = ("quality_cost_teaser", "architecture", "learning_curves", "routing_analysis")


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_inputs(plan, sources):
    """Focused reconciliation of the actual report inputs, not a general validator."""
    registry = read_json(plan["artifacts"] / "run_registry.json")
    protocol = read_json(plan["artifacts"] / "protocol.json")
    expected = {(c["run_id"], c["model_id"], c["seed"]) for c in plan["cells"]}
    actual = {(r["run_id"], r["model_id"], r["seed"]) for r in registry["runs"]}
    if len(registry["runs"]) != 18 or actual != expected:
        raise ValueError("Report requires the full, unique 18-cell matrix")
    if source_identity()["sha256"] != protocol["code_identity"]:
        raise ValueError("Frozen training package identity changed")
    freeze_path = plan["artifacts"] / "evaluation_freeze.json"
    freeze = read_json(freeze_path)
    frozen = {(r["run_id"], r["role"]): r for r in freeze["checkpoints"]}
    if len(frozen) != 36 or len(freeze["checkpoints"]) != 36:
        raise ValueError("Expected 36 unique frozen checkpoint roles")
    freeze_hash = sha256(freeze_path)
    records = 0
    for run in registry["runs"]:
        if run["status"] != "complete" or run["completed_steps"] != run["planned_steps"] or run["completed_steps"] != 5000:
            raise ValueError(f"Incomplete report run: {run['run_id']}")
        tests = {r["role"]: r for r in run.get("test_evaluations", [])}
        if len(run.get("test_evaluations", [])) != 2 or set(tests) != {"endpoint", "best_dev"}:
            raise ValueError(f"Missing test roles: {run['run_id']}")
        for role, item in tests.items():
            declared = frozen[run["run_id"], role]
            raw = read_json(Path(sources) / "test" / run["run_id"] / (role+".json"))
            checkpoint = run["checkpoints"][role]
            if not (raw["checkpoint_sha256"] == item["checkpoint_sha256"] == declared["sha256"] == checkpoint["sha256"]):
                raise ValueError(f"Test checkpoint differs: {run['run_id']} {role}")
            if raw["model_state_sha256"] != declared["model_state_sha256"] or raw["model_state_sha256"] != item["model_state_sha256"]:
                raise ValueError("Test tensor identity differs from freeze")
            if raw["split"] != "test" or item["split"] != "test" or raw["role"] != role or raw["run_id"] != run["run_id"]:
                raise ValueError("Test record role/split/run mismatch")
            if raw["freeze_manifest_sha256"] != freeze_hash or raw["data_identity"] != protocol["data_identity"]:
                raise ValueError("Test freeze/data identity mismatch")
            if raw["code_identity"]["sha256"] != protocol["code_identity"] or raw["evaluation_code_identity"]["sha256"] != protocol["code_identity"]:
                raise ValueError("Test source identity mismatch")
            if raw["step"] != declared["step"] or raw["precision"] != "fp16" or raw["target_tokens"] != item["target_tokens"] or raw["target_tokens"] != freeze["target_tokens"]:
                raise ValueError("Test step/precision/denominator mismatch")
            if not math.isclose(raw["ce"], item["ce"], abs_tol=1e-12) or not math.isclose(math.exp(raw["ce"]), raw["perplexity"], rel_tol=1e-12):
                raise ValueError("Test numerical record mismatch")
            records += 1
    profiling = read_json(Path(sources) / "profiling/profiling.json")
    if {r["model_id"] for r in profiling["runs"]} != {"D1", "M1", "D2", "M2", "M3"}:
        raise ValueError("Missing planned CUDA benchmark")
    for row in profiling["runs"]:
        raw = read_json(Path(sources) / "profiling/raw" / (row["run_id"]+".json"))
        if row["checkpoint_sha256"] != frozen[row["run_id"],"endpoint"]["sha256"] or raw["checkpoint_sha256"] != row["checkpoint_sha256"]:
            raise ValueError("Benchmark checkpoint differs from the recorded endpoint")
        if (raw["warmup_updates"], raw["timed_updates_per_repeat"], raw["repeats"], raw["precision"]) != (20, 100, 3, "fp16"):
            raise ValueError("Benchmark protocol differs")
        if raw["environment"]["device_name"] != "Tesla T4" or not raw["checkpoint_unchanged"] or raw["controls"]["update_index"] != 4999:
            raise ValueError("Benchmark hardware/checkpoint/control mismatch")
        if any(r["updates"] != 100 or len(r["update_seconds"]) != 100 for r in raw["raw"]):
            raise ValueError("Incomplete benchmark repetitions")
        if not math.isclose(sum(r["seconds"] for r in raw["raw"])/300, row["mean_update_seconds"], rel_tol=1e-12):
            raise ValueError("Benchmark summary does not match raw timing")
        if raw["peak_allocated_cuda_bytes"] != row["peak_allocated_cuda_bytes"]:
            raise ValueError("Benchmark memory summary differs from raw record")
    # Existing full-packet check hashes all available local checkpoints as well.
    validate_complete(plan, Path(sources) / "release_v1")
    return registry, {"matrix_runs": 18, "completed_steps_per_run": 5000, "matched_frozen_test_roles": records,
                      "benchmark_models": 5, "frozen_training_source_unchanged": True}


def dataset_summary(plan, output):
    directory = Path(next(iter(plan["configs"].values())).data.output_dir)
    metadata = read_json(directory / "metadata.json")
    compact = {k: v for k, v in metadata.items() if k not in ("story_ids", "source_indices")}
    tokens = np.load(directory / "train.npy", mmap_mode="r", allow_pickle=False)
    counts = np.bincount(tokens, minlength=metadata["vocab_size"])
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
    frequencies = [{"token_id": i, "token_piece": tokenizer.id_to_token(i), "count": int(count),
                    "share": float(count)/len(tokens)} for i, count in enumerate(counts)]
    write_csv(output / "data_token_frequencies.csv", frequencies)
    order = sorted(frequencies, key=lambda r: -r["count"])
    compact["token_distribution"] = {"scope": "Stored training token array, including EOS; not repeated training exposures",
                                     "total_tokens": len(tokens), "observed_token_types": int(np.count_nonzero(counts)),
                                     "top_10_token_share": sum(r["share"] for r in order[:10]), "top_20_tokens": order[:20],
                                     "source_table": "data_token_frequencies.csv"}
    compact["known_limits"] = ["English synthetic children's stories; one narrow domain and scale",
                               "Deterministic source-order subset; not a random sample of the full release",
                               "Whitespace normalized, case preserved, exact duplicates removed; no augmentation",
                               "Train-only 4096-token BPE; next-token labels have empirical token-frequency imbalance",
                               "EOS-packed 128-token windows can cross stories; attention does not reset at EOS",
                               "Exact story hashes are disjoint; this does not rule out near duplicates"]
    write_json(output / "data_summary.json", compact)
    rows = [{"split": split, "stories": metadata["story_counts"][split], **info} for split, info in metadata["splits"].items()]
    write_csv(output / "tables/data_splits.csv", rows)
    write_tex(output / "tables/data_splits.tex", ["Split", "Stories", "Stored tokens", "Windows", "Predicted targets"],
              [[r["split"], f"{r['stories']:,}", f"{r['tokens']:,}", f"{r['windows']:,}", f"{r['evaluated_target_tokens']:,}"] for r in rows])


def inspect_traces(sources, output):
    summaries, events = [], []
    operations = ("aten::linear", "aten::topk", "aten::nonzero", "aten::index", "aten::index_add_", "cudaLaunchKernel")
    for run in ("D1_seed0", "M1_seed0"):
        trace = read_json(Path(sources) / "profiling/traces" / (run+".json"))
        totals = defaultdict(lambda: [0, 0.0])
        for event in trace["traceEvents"]:
            if event.get("ph") == "X" and event.get("cat") in ("cpu_op", "kernel", "cuda_runtime"):
                key = event["cat"], event["name"]
                totals[key][0] += 1
                totals[key][1] += event.get("dur", 0)
        for (category, name), (count, duration) in totals.items():
            events.append({"run_id": run, "category": category, "operation": name, "event_count": count,
                           "summed_inclusive_duration_us": duration})
        summaries.append({"run_id": run, "selected_event_counts": {op: sum(count for (cat,name),(count,duration) in totals.items() if name == op) for op in operations}})
    write_csv(output / "profiling_trace_events.csv", events)
    result = {"scope": "One separate profiler-instrumented copied optimizer update per model", "models": summaries,
              "interpretation": "M1 exhibits additional router/indexing operations, more linear calls and more CUDA launches. These are consistent with implementation overhead, but are not an isolated causal attribution of the clean timing gap.",
              "duration_limit": "Inclusive CPU ranges and overlapping GPU events must not be added as a wall-clock decomposition. Use clean repeated benchmarks for speed claims."}
    write_json(output / "profiling_interpretation.json", result)
    return result


def contribution_record(output):
    people = [
        {"name": "Karan", "work": ["Dense baseline, data preparation and frozen protocol; guarded evaluation and Part A workflow",
                                     "Nine assigned final runs and 18 development checkpoint reproductions",
                                     "Report closeout: aggregate tables, four report figures, evidence reconciliation and documentation"],
         "evidence": ["artifacts/final/person1/", "artifacts/final/validation/person1_acceptance.json", "scripts/prepare_final_report.py"]},
        {"name": "William", "work": ["MoE routing/balancing implementation and architecture variants",
                                       "Remaining nine final runs; statistical/routing analysis, CUDA benchmarks and profiler traces",
                                       "Frozen held-out test scoring, fixed-prompt/window analysis and initial final evidence export"],
         "evidence": ["artifacts/final/person2/", "artifacts/final/evidence/test/", "artifacts/final/evidence/profiling/", "artifacts/final/evidence/qualitative/"]},
    ]
    write_json(output / "contributions.json", {"people": people, "manuscript_writing": "William is assigned sections 1 (Abstract), 2 (Introduction), 3 (Problem Formulation + Related Work), and 7 (Conclusion). Completion and remaining section ownership are not recorded here."})
    write_tex(output / "tables/contributions.tex", ["Member", "Technical work completed"],
              [[p["name"], "; ".join(p["work"])] for p in people], r"lp{0.82\linewidth}")


def findings(registry, pairs, routing, profiling, trace, output):
    indexed = {(p["first"], p["second"], p["split"], p["policy"]): p for p in pairs}
    pair = lambda a,b,s="test": indexed[a,b,s,"endpoint"]
    h1, h2, h3, weak = pair("M1","D1"), pair("M1","M4"), pair("M6","M1"), pair("M6","M5")
    dev_schedule = pair("M6","M1","dev")
    cost = {r["model_id"]:r for r in profiling["runs"]}
    latency = cost["M1"]["mean_update_seconds"]/cost["D1"]["mean_update_seconds"]
    memory = cost["M1"]["peak_allocated_cuda_bytes"]/cost["D1"]["peak_allocated_cuda_bytes"]
    sd = lambda p: f"{p['mean_ce_difference']:+.6f} +/- {p['sample_sd_ce_difference']:.6f}"
    mean_relative = lambda p: 100*statistics.mean(p["per_seed_relative_perplexity_change"])
    endpoint = [r for r in routing["snapshots"] if r["step"]==5000 and r["metric"]=="normalized_entropy"]
    entropy = {(r["model_id"],r["layer"]):r["mean"] for r in endpoint}
    all_best_endpoint = all(r["selected_checkpoint_step"]==5000 for r in registry["runs"])
    outcomes = {
        "H1": {"quality_prediction": "supported in all three seeds on development and test", "test_mean_ce_difference": h1["mean_ce_difference"], "test_mean_paired_relative_ppl_change_percent": mean_relative(h1)},
        "H2": {"quality_prediction": "supported in all three seeds", "utilization_prediction": "higher assignment entropy with balancing", "neglect_prediction": "not demonstrated: no inactive experts or persistent neglect in either control", "test_mean_ce_difference": h2["mean_ce_difference"]},
        "H3": {"held_out_direction_against_both_fixed_settings": h3["mean_ce_difference"]<0 and weak["mean_ce_difference"]<0,
               "robust_schedule_advantage": "not established; tiny test improvement over M1 reverses direction on development", "test_mean_ce_difference_vs_M1": h3["mean_ce_difference"], "dev_mean_ce_difference_vs_M1": dev_schedule["mean_ce_difference"]},
        "routing": routing, "cost": {"M1_to_D1_latency_ratio": latency, "M1_to_D1_allocated_memory_ratio": memory},
        "all_best_dev_checkpoints_at_endpoint": all_best_endpoint,
    }
    write_json(output / "report_outcomes.json", outcomes)
    lines = ["# Evidence for the final report", "", "Primary results use the frozen 5,000-update endpoint. Reported uncertainty is sample SD across three independent training seeds; it is not a confidence interval.", "",
             "## H1: conditional capacity", "",
             f"M1 mean held-out test PPL is {h1['mean_perplexity_first']:.6f} versus D1 {h1['mean_perplexity_second']:.6f}. The mean paired relative change is {mean_relative(h1):+.3f}%; paired CE change is {sd(h1)} nats/token. All three seeds improve on both development and test. This supports the quality prediction at matched analytical active compute.", "",
             "D1/M1 use 2,590,848/4,367,624 stored parameters and 5,505,024/5,508,096 estimated forward matmul FLOPs/token. More stored capacity at nearly equal estimated active work is the intended comparison; parameters and measured runtime are not matched.", "",
             "## H2: balancing quality and utilization", "",
             f"Balanced M1 has test PPL {h2['mean_perplexity_first']:.6f} versus no-balancing M4 {h2['mean_perplexity_second']:.6f}; mean paired relative change {mean_relative(h2):+.3f}%, paired CE change {sd(h2)}. All three seeds improve.", "",
             f"Endpoint normalized assignment entropy (mean across seeds) is M1/M4 {entropy['M1','layer_2']:.4f}/{entropy['M4','layer_2']:.4f} in block 2 and {entropy['M1','layer_4']:.4f}/{entropy['M4','layer_4']:.4f} in block 4. Balancing yields more uniform usage. No expert is inactive in the recorded full development evaluations, so the predicted reduction in persistent neglect is not demonstrated. Low usage remains visible in the share and maximum-share source tables. Usage balance does not establish semantic specialization.", "",
             "## H3: balancing schedule", "",
             f"M6 test PPL {h3['mean_perplexity_first']:.6f} essentially ties strong-fixed M1 {h3['mean_perplexity_second']:.6f}: mean paired change {mean_relative(h3):+.4f}%, paired CE change {sd(h3)}. Test direction slightly favors M6 in all three seeds, whereas development slightly favors M1 in all three seeds (mean CE delta {dev_schedule['mean_ce_difference']:+.6f}). M6 beats weak-fixed M5 (test PPL {weak['mean_perplexity_second']:.6f}; paired CE delta {sd(weak)}). The held-out directional criterion against both controls is met, but a robust practical advantage over strong fixed balancing is not established. Do not tune the schedule after inspecting test outcomes.", "",
             "## Architecture comparisons", "",
             "Use the seed-0 architecture table: M2/M1 isolates expert count (8 versus 4); M3/M1 changes top-k and active work; M3/D2 compares approximately matched active compute. These are exploratory single-seed observations with no sample SD, not established rankings. M2 gives the lowest observed seed-0 test PPL but also the highest measured runtime and allocated memory.", "",
             "## Measured cost and trace inspection", "",
             f"On a T4/FP16, D1/M1 clean update latency is {1000*cost['D1']['mean_update_seconds']:.3f}/{1000*cost['M1']['mean_update_seconds']:.3f} ms: M1 is {latency:.3f}x slower and uses {memory:.3f}x peak allocated CUDA memory. Values include full optimizer updates at microbatch 16 and accumulation 2, after 20 warmups, over three blocks of 100 successful updates. Evaluation, checkpoint writing, setup and profiler instrumentation are excluded. This is allocated memory, not total GPU usage.", "",
             trace["interpretation"], trace["duration_limit"], "",
             "## Qualitative successes and failures", "",
             "The saved pool contains six fixed prompts for five seed-0 models and the same 16 predetermined development windows per model. The first fixed prompt provides a traceable repetition example: dense and MoE generations can loop despite lower average CE. The success/failure table uses D1's minimum/maximum CE within those fixed windows, then shows every model on those same windows. It is an illustration, not a separate random evaluation or fluency score. Repetition and loss of earlier context suggest evaluating longer context or a separately declared decoding protocol in future work; no penalty or model choice was changed using test scores.", "",
             "## Interpretation limits", "",
             "Three seeds and one synthetic English story domain support effect-size comparisons, not broad significance or generalization claims. Architecture ablations have one seed. The 128-token window, packed story boundaries, source-order subset and exact-only deduplication limit the setting. The full-softmax selected-gate convention differs from renormalized top-k gating. Runtime is specific to this implementation and T4; traces do not isolate every cause of overhead.", "",
             ("All best-development selections occurred at update 5,000, so endpoint and best-dev weights/results coincide here. The 36 test-role records cover 18 trained models, not 36 independent repetitions." if all_best_endpoint else "Keep endpoint and best-development results distinct; they are not independent training repetitions."), ""]
    (output / "findings.md").write_text("\n".join(lines),encoding="utf-8")
    return outcomes


def build_report(plan, sources, output):
    root, sources, output = plan["root"], Path(sources), Path(output)
    if output.exists():
        raise FileExistsError(f"Preserve existing report outputs; choose a new directory: {output}")
    registry, checks = audit_inputs(plan, sources)
    output.mkdir(parents=True)
    copies = {"profiling/profiling.csv":"profiling.csv", "profiling/profiling.json":"profiling.json",
              "qualitative/qualitative.json":"qualitative.json", "qualitative/error_analysis.csv":"error_analysis.csv"}
    for src,dst in copies.items():
        shutil.copy2(sources/src,output/dst)
    for directory in ("profiling/raw", "profiling/traces", "test"):
        shutil.copytree(sources/directory,output/"inputs"/directory)
    for name in ("run_registry.json", "evaluation_freeze.json", "protocol.json", "training_environment.json"):
        shutil.copy2(plan["artifacts"]/name,output/"inputs"/name)
    shutil.copytree(plan["artifacts"]/"resolved_configs",output/"inputs/resolved_configs")
    logs = {}
    for path in sorted((plan["artifacts"]/"person2/collected_20261202T064026/merged_logs").glob("*.jsonl")):
        if path.stem.startswith("M6_"):
            logs[path.stem] = [json.loads(line) for line in path.read_text().splitlines() if line]
    dev = analyze(registry,plan,"dev",output/"analysis/dev",logs=logs,make_figures=False)
    test = analyze(registry,plan,"test",output/"analysis/test",make_figures=False)
    if dev["logged_alpha_check"] != {"rows":15000,"max_abs_error":0.0}:
        raise ValueError("M6 logs do not reproduce the frozen update schedule")
    for source,dest in (("analysis/dev/results.csv","results.csv"),("analysis/test/results.csv","test_results.csv"),
                        ("analysis/dev/paired_comparisons.csv","paired_comparisons.csv"),
                        ("analysis/dev/hypotheses.json","hypotheses.json"),("analysis/test/hypotheses.json","test_hypotheses.json"),
                        ("analysis/dev/routing_metrics.json","routing_metrics.json")):
        shutil.copy2(output/source,output/dest)
    write_json(output/"comparisons.json",{"dev":dev,"test":test})
    profiling, qualitative = read_json(output/"profiling.json"), read_json(output/"qualitative.json")
    pairs = paired_comparisons(registry,plan,"test")
    aggregates = export_tables(registry,result_rows(registry,"dev"),result_rows(registry,"test"),profiling,qualitative,pairs,output)
    routing = create_report_figures(registry,aggregates,profiling,output/"figures")
    trace = inspect_traces(sources,output)
    findings(registry,paired_comparisons(registry,plan,"dev")+pairs,routing,profiling,trace,output)
    dataset_summary(plan,output)
    contribution_record(output)
    for name in ("docs/report_readiness.md","docs/deferred_work.md","docs/final_protocol.md","docs/midterm_references.bib","docs/course/final_report_guidelines.md"):
        target=output/"writing_reference"/Path(name).name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(root/name,target)
    methods = {"training_environment":read_json(plan["artifacts"]/"training_environment.json"),
               "training_steps":5000,"target_exposures_per_run":20480000,"target_tokens_per_evaluation":200064,
               "primary_checkpoint":"endpoint","secondary_checkpoint":"best_dev","test_freeze":"inputs/evaluation_freeze.json",
               "schedule_log_verification":dev["logged_alpha_check"],"frozen_training_source":source_identity()["sha256"],
               "regenerate_command":"python scripts/prepare_final_report.py --output artifacts/final/evidence/release_v3",
               "source_records":"inputs/ contains frozen protocol, registry, configurations, raw test and profiling records; large data/checkpoints remain in the existing verified handoff"}
    write_json(output/"reproducibility.json",methods)
    captions = {
        "quality_cost_teaser":"Endpoint test perplexity: mean +/- sample SD across three seeds. Cost: seed-0 T4/FP16 checkpoints, 20 warmup and 3x100 timed optimizer updates. Allocated CUDA memory and latency normalized to D1; lower is better.",
        "architecture":"Four-block causal decoder with MoE FFNs in blocks 2 and 4; selected gates retain full-softmax probabilities. Auxiliary objectives are averaged across MoE layers. M4 retains z-loss, while M6 changes balancing strength over updates.",
        "learning_curves":"Full development evaluations against exposures (left); late-training updates 3000-5000 against accumulated estimated forward matmul work (right) make small differences/spread visible. Lines/bands: mean/sample SD across three matched seeds. Full curves for both axes are in the source CSV. This work proxy excludes backward, dispatch/indexing and several non-matmul operations; it is not measured runtime.",
        "routing_analysis":"Top: seed-0 assignment-share illustrations at updates 200,2500,5000; expert indices are local and do not imply shared semantics across runs. Bottom: full-evaluation assignment entropy mean +/- sample SD across all three seeds. No inactive experts/persistent neglect were observed; source tables include maximum share and per-expert trajectories."}
    write_json(output/"figure_captions.json",captions)
    coverage={"status":"ready_for_manuscript","recommended_main_figures":list(FIGURES),"figure_budget":"Four substantive figures for a 6-8 page report; combine or reduce in typesetting as needed",
              "main_tables":["tables/main_results.tex","tables/architecture_ablation.tex","tables/qualitative_examples.tex"],
              "supporting_tables":["tables/paired_test_effects.tex","tables/qualitative_windows.tex","tables/data_splits.tex","tables/contributions.tex"],
              "required_report_sections":{"abstract":"findings.md; write abstract after results","introduction_teaser":"figures/quality_cost_teaser.pdf",
                  "problem_related_work":"writing_reference/report_readiness.md and midterm_references.bib","method":"figures/architecture.pdf; inputs/resolved_configs; writing_reference/final_protocol.md",
                  "data":"data_summary.json; data_token_frequencies.csv; tables/data_splits.tex","results":"aggregate_results.csv; main/ablation/paired/qualitative tables; four report figures",
                  "hypotheses":"report_outcomes.json; findings.md; comparisons.json","limitations_future_work":"findings.md","contributions":"contributions.json; tables/contributions.tex",
                  "references":"writing_reference/midterm_references.bib"},
              "remaining_manuscript_tasks":["Write the report and abstract","Choose final excerpts and captions","Cite sources in text and bibliography consistently","Compile ICLR PDF, check 6-8 main-text pages and <=300-word abstract","Add both authors and contributions; submit as a group"],
              "deferred_code_work":"writing_reference/deferred_work.md","input_reconciliation":checks}
    write_json(output/"report_coverage.json",coverage)
    input_paths = [plan["artifacts"]/"run_registry.json", plan["artifacts"]/"evaluation_freeze.json",
                   sources/"profiling/profiling.json", sources/"qualitative/qualitative.json", root/"docs/midterm_references.bib"]
    input_paths += [root/"scripts"/name for name in ("prepare_final_report.py","report_tables.py","report_figures.py","final_analysis.py")]
    inputs = {p.resolve().relative_to(root).as_posix():sha256(p) for p in input_paths}
    manifest={p.relative_to(output).as_posix():sha256(p) for p in sorted(output.rglob("*")) if p.is_file() and p!=output/"artifact_manifest.json"}
    write_json(output/"artifact_manifest.json",{"files":manifest,"source_inputs":inputs,"generator":"scripts/prepare_final_report.py","figures":list(FIGURES)})
    return check_report(plan,output)


def check_report(plan, output):
    output=Path(output)
    manifest=read_json(output/"artifact_manifest.json")
    files={p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file() and p!=output/"artifact_manifest.json"}
    if files != set(manifest["files"]):
        raise ValueError("Report manifest does not cover all files")
    for name,digest in manifest["files"].items():
        if sha256(output/name)!=digest:
            raise ValueError(f"Report artifact differs: {name}")
    for figure in FIGURES:
        for suffix in ("pdf","png"):
            if not (output/"figures"/(figure+"."+suffix)).is_file():
                raise ValueError(f"Missing report figure: {figure}")
    validate_complete(plan,output)
    return {"status":"passed","release":str(output),"manifest_files":len(files),"recommended_main_figures":4,
            "training_or_test_scoring_performed":False,"report_evidence_ready":True,"manuscript_written":False}


def package_report(root, release, destination):
    root,release,destination=Path(root),Path(release),Path(destination)
    destination.parent.mkdir(parents=True,exist_ok=True)
    selected={"report/"+p.relative_to(release).as_posix():p for p in release.rglob("*") if p.is_file()}
    acceptance=root/"artifacts/final/validation/final_acceptance.json"
    if acceptance.is_file():selected["validation/final_acceptance.json"]=acceptance
    for name in ("prepare_final_report.py","report_figures.py","report_tables.py","final_analysis.py"):
        selected["generator/"+name]=root/"scripts"/name
    hashes={name:sha256(path) for name,path in selected.items()}
    with zipfile.ZipFile(destination,"w",zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for name,path in selected.items():archive.write(path,name)
        archive.writestr("packet_manifest.json",json.dumps(hashes,indent=2))
    with zipfile.ZipFile(destination) as archive:
        if archive.testzip() is not None:raise ValueError("Report ZIP CRC verification failed")
        for name,digest in hashes.items():
            if hashlib.sha256(archive.read(name)).hexdigest()!=digest:raise ValueError(f"Report ZIP payload differs: {name}")
    return {"path":str(destination),"files":len(hashes),"sha256":sha256(destination),"bytes":destination.stat().st_size}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan",default="configs/final/study.yaml")
    parser.add_argument("--sources",default="artifacts/final/evidence")
    parser.add_argument("--output",default="artifacts/final/evidence/release_v2")
    parser.add_argument("--check-only",action="store_true")
    parser.add_argument("--package",help="Also write a compact report packet ZIP")
    args=parser.parse_args();plan=load_plan(args.plan)
    result=check_report(plan,args.output) if args.check_only else build_report(plan,args.sources,args.output)
    if args.package:result["packet"]=package_report(plan["root"],args.output,args.package)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
