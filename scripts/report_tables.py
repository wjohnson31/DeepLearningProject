"""Report tables built from the recorded per-run measurements."""
from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
import statistics

from scripts.final_analysis import CORE_MODELS, sample_sd
from scripts.final_study import write_csv


SETTINGS = {"D1": "Dense", "M1": "Fixed 0.01", "M4": "No balance", "M5": "Fixed 0.001",
            "M6": "Scheduled", "D2": "Matched dense", "M2": "8 experts", "M3": "Top-2"}


def aggregate_results(rows):
    """Mean per-run perplexity, and sample SD (undefined for one seed)."""
    groups, seen = defaultdict(list), set()
    for row in rows:
        key = (row["model_id"], row["split"], row["role"], int(row["seed"]))
        if key in seen:
            raise ValueError(f"Duplicate report result: {key}")
        seen.add(key)
        if any(row.get(k) is None or not math.isfinite(float(row[k])) for k in ("ce", "perplexity")):
            raise ValueError(f"Incomplete report result: {key}")
        if not math.isclose(math.exp(row["ce"]), row["perplexity"], rel_tol=1e-12):
            raise ValueError(f"Inconsistent CE/perplexity: {key}")
        groups[key[:3]].append(row)
    aggregated = []
    for (model, split, role), values in sorted(groups.items()):
        seeds = sorted(int(v["seed"]) for v in values)
        expected = [0, 1, 2] if model in CORE_MODELS else [0]
        if seeds != expected:
            raise ValueError(f"Incomplete planned seed coverage for {model}/{split}/{role}: {seeds}")
        result = {"model_id": model, "setting": SETTINGS[model], "split": split, "role": role,
                  "n": len(values), "seeds": ",".join(map(str, seeds)),
                  "evidence_scope": "replicated_core" if len(values) == 3 else "exploratory_single_seed"}
        for field in ("parameters", "forward_matmul_flops_per_token", "evaluated_target_tokens"):
            constants = {v[field] for v in values}
            if len(constants) != 1:
                raise ValueError(f"Incompatible {field} within {model}/{split}/{role}")
            result[field] = constants.pop()
        for field in ("ce", "perplexity", "training_seconds", "elapsed_seconds"):
            numbers = [v[field] for v in values]
            result[f"mean_{field}"] = statistics.mean(numbers)
            result[f"sample_sd_{field}"] = sample_sd(numbers)
        aggregated.append(result)
    return aggregated


def tex_escape(value):
    replacements = {"\\": r"\textbackslash{}", "_": r"\_", "%": r"\%", "&": r"\&", "#": r"\#",
                    "$": r"\$", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
                    "±": r"\ensuremath{\pm}"}
    return "".join(replacements.get(c, c) for c in str(value))


def write_tex(path, headings, rows, align=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    end = " " + "\\" * 2
    lines = [r"\begin{tabular}{" + (align or "l" + "r" * (len(headings)-1)) + "}", r"\toprule",
             " & ".join(map(tex_escape, headings)) + end, r"\midrule"]
    lines += [" & ".join(map(tex_escape, row)) + end for row in rows]
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def _stat(row, metric, digits):
    mean, sd = row[f"mean_{metric}"], row[f"sample_sd_{metric}"]
    return f"{mean:.{digits}f}" if sd is None else f"{mean:.{digits}f} ± {sd:.{digits}f}"


def _excerpt(text, limit=45):
    words = text.split()
    return " ".join(words[:limit]) + (" [excerpt]" if len(words) > limit else "")


def export_tables(registry, dev_rows, test_rows, profiling, qualitative, pairs, output):
    output = Path(output)
    tables = output / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    aggregate = aggregate_results(dev_rows + test_rows)
    write_csv(output / "aggregate_results.csv", aggregate)
    lookup = {(r["model_id"], r["split"], r["role"]): r for r in aggregate}
    measured = {r["model_id"]: r for r in profiling["runs"]}
    main, display = [], []
    for model in CORE_MODELS:
        dev, test = (lookup[model, split, "endpoint"] for split in ("dev", "test"))
        row = {"model_id": model, "setting": SETTINGS[model], "n": 3, "seeds": "0,1,2", "role": "endpoint",
               "parameters": dev["parameters"], "forward_matmul_flops_per_token": dev["forward_matmul_flops_per_token"]}
        for split, value in (("dev", dev), ("test", test)):
            for metric in ("ce", "perplexity"):
                for stat in ("mean", "sample_sd"):
                    row[f"{split}_{stat}_{metric}"] = value[f"{stat}_{metric}"]
        main.append(row)
        display.append([model, SETTINGS[model], _stat(dev, "perplexity", 3), _stat(test, "ce", 4),
                        _stat(test, "perplexity", 3), f"{dev['parameters']/1e6:.3f}"])
    write_csv(tables / "main_results.csv", main)
    write_tex(tables / "main_results.tex", ["Model", "Setting", "Dev PPL", "Test CE", "Test PPL", "Params (M)"], display, "llrrrr")
    arch, display = [], []
    for model in ("D1", "D2", "M1", "M2", "M3"):
        d, t = (next(r for r in rows if r["model_id"] == model and r["seed"] == 0 and r["role"] == "endpoint")
                for rows in (dev_rows, test_rows))
        p = measured[model]
        row = {"model_id": model, "setting": SETTINGS[model], "seed": 0, "n": 1, "role": "endpoint",
               "dev_ce": d["ce"], "dev_perplexity": d["perplexity"], "test_ce": t["ce"], "test_perplexity": t["perplexity"],
               "parameters": d["parameters"], "forward_matmul_flops_per_token": d["forward_matmul_flops_per_token"],
               "update_ms": 1000*p["mean_update_seconds"], "target_tokens_per_second": p["target_tokens_per_second"],
               "allocated_mib": p["peak_allocated_cuda_bytes"] / 2**20,
               "checkpoint_sha256": t["checkpoint_sha256"], "profiling_checkpoint_sha256": p["checkpoint_sha256"]}
        arch.append(row)
        display.append([model, f"{t['perplexity']:.3f}", f"{d['parameters']/1e6:.3f}",
                        f"{d['forward_matmul_flops_per_token']/1e6:.3f}", f"{row['update_ms']:.2f}", f"{row['allocated_mib']:.1f}"])
    write_csv(tables / "architecture_ablation.csv", arch)
    write_tex(tables / "architecture_ablation.tex", ["Model", "Test PPL", "Params (M)", "Forward MFLOP/token", "Update (ms)", "Allocated MiB"], display)
    effect_rows, display = [], []
    for pair in pairs:
        if pair["policy"] != "endpoint":
            continue
        relative = statistics.mean(pair["per_seed_relative_perplexity_change"])
        effect_rows.append({"first": pair["first"], "second": pair["second"], "split": pair["split"], "role": pair["policy"],
                            "n": pair["n"], "paired_seeds": ",".join(map(str, pair["paired_seeds"])),
                            "mean_ce_difference": pair["mean_ce_difference"], "sample_sd_ce_difference": pair["sample_sd_ce_difference"],
                            "mean_paired_relative_perplexity_change_percent": 100*relative})
        mean, sd = pair["mean_ce_difference"], pair["sample_sd_ce_difference"]
        delta = f"{mean:+.5f}" if sd is None else f"{mean:+.5f} ± {sd:.5f}"
        display.append([f"{pair['first']} - {pair['second']}", pair["n"], delta, f"{100*relative:+.2f}%"])
    write_csv(tables / "paired_test_effects.csv", effect_rows)
    write_tex(tables / "paired_test_effects.tex", ["Contrast", "Paired seeds", "Test delta CE", "Mean paired PPL change"], display)
    prompt_id = qualitative["generations"][0]["prompt_id"]
    examples = [{"model_id": g["model_id"], "prompt_id": g["prompt_id"], "prompt": g["prompt"],
                 "excerpt": _excerpt(g["generated_text"]), "checkpoint_sha256": g["checkpoint_sha256"],
                 "source": "qualitative.json", "role": "best_dev", "seed": 0}
                for g in qualitative["generations"] if g["prompt_id"] == prompt_id and g["model_id"] in ("D1", "M1", "M6")]
    write_csv(tables / "qualitative_examples.csv", examples)
    write_tex(tables / "qualitative_examples.tex", ["Model", "Continuation excerpt"],
              [[g["model_id"], g["excerpt"]] for g in examples], r"lp{0.82\linewidth}")
    windows, display = [], []
    for kind in ("success", "failure"):
        index = qualitative["illustrations"][kind+"_window"]
        shared = [r for r in qualitative["error_windows"] if r["window_index"] == index]
        by_model = {r["model_id"]: r for r in shared}
        row = {"illustration": kind, "window_index": index, "split": "dev", "role": "best_dev",
               "selection_rule": "D1 lowest/highest CE within the same 16 fixed windows", "target_excerpt": _excerpt(shared[0]["target_text"], 30)}
        for model in CORE_MODELS:
            row[model+"_ce"] = by_model[model]["ce"]
            row[model+"_checkpoint_sha256"] = by_model[model]["checkpoint_sha256"]
        windows.append(row)
        display.append([kind, index] + [f"{by_model[m]['ce']:.4f}" for m in CORE_MODELS])
    write_csv(tables / "qualitative_windows.csv", windows)
    write_tex(tables / "qualitative_windows.tex", ["Shared window", "Index"] + [m+" CE" for m in CORE_MODELS], display)
    return aggregate
