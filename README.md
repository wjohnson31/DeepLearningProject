# TinyStories dense and MoE study

The experimental study is complete: **18/18 models reached 5,000 updates**, and
all **36 frozen endpoint/best-dev test roles** have held-out results. The T4/FP16
benchmarks, profiler traces and fixed qualitative examples are saved locally.
The project is prepared for final-report writing; the manuscript and submission
are separate remaining work.

Start with [the report evidence guide](docs/report_readiness.md). The current
report packet is **`artifacts/final/evidence/release_v2/`**, with four focused
figures, CSV/LaTeX tables, data/method details, interpretations, contributions and
traceable source records. Download/share `output/final_report_packet.zip` for
writing. The acceptance record is
`artifacts/final/validation/final_acceptance.json`.

## Results and report assets

- Main MoE improves mean test perplexity from **12.4815 to 11.8769** across three
  seeds at almost equal analytical active forward work to D1.
- Balancing improves quality and makes usage more uniform; no inactive experts
  were observed in the full development evaluations.
- The schedule essentially ties strong fixed balancing. Its tiny test advantage
  reverses on development, so a robust practical schedule advantage is not
  established.
- Main MoE takes about **51.1 ms/update versus 25.4 ms** for dense and uses about
  **18% more peak allocated CUDA memory** in the saved T4 benchmark.
- Eight-expert/top-2 architecture comparisons are explicitly single-seed and
  exploratory. They do not have a measured across-seed SD.

Use `release_v2/findings.md` and `report_outcomes.json` for the precise claims and
limitations. Main uncertainty is sample SD across three training seeds. Source
numbers are unrounded; PPL is averaged per run rather than taking exp(mean CE).

| Report figure | Purpose |
| --- | --- |
| `figures/quality_cost_teaser.pdf` | Quality/runtime headline with measured cost |
| `figures/architecture.pdf` | Actual decoder, expert routing and objective |
| `figures/learning_curves.pdf` | Exposure/forward-work curves with seed variability |
| `figures/routing_analysis.pdf` | Routing snapshots and entropy over training |

Main result, architecture-ablation and qualitative tables are under
`release_v2/tables/` as CSV and LaTeX. Supporting tables and full source JSON/CSV
are available without adding more figures to the 6?8 page report. The course
rubric is in [the final report guidelines](docs/course/final_report_guidelines.md).

## Reproduce the report evidence locally

All training, held-out scoring and GPU measurements have already been performed.
The following commands read saved results and do not execute those experiments:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_final_report.py --check-only --output artifacts/final/evidence/release_v2
.\.venv\Scripts\python.exe -m pytest --junitxml=output/report_closeout_tests.xml
```

To regenerate, choose an unused output directory; existing packets are preserved:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_final_report.py --output artifacts/final/evidence/release_v3
.\.venv\Scripts\python.exe scripts/prepare_final_report.py --check-only --output artifacts/final/evidence/release_v3 --package output/final_report_packet_v3.zip
```

The generator reconciles the actual 18-run matrix, freeze, raw test records,
benchmark settings and M6 schedule logs before deriving tables/figures. It
preserves frozen package bytes, checkpoint choices and original scores. The
legacy `validate_final_packet.py --stage complete --release <directory>` also
checks the release; broader generic-validator hardening is recorded as optional
engineering work, not a substitute for the focused report checks.

## Working copy and transfer

Git tracks source, configurations, documents and report evidence. Large inputs,
checkpoints, environments and generated ZIPs are ignored. Keep the frozen data
and all final run attempts locally:

| Path | Contents |
| --- | --- |
| `data/processed/tinystories_10m_bpe4096/` | Frozen tokenizer, metadata and train/dev/test token arrays |
| `runs/final/final_v1/` | All 18 cells, pilot/resume parents, best/last checkpoints and original training source |
| `artifacts/final/evidence/release_v1/` | Preserved original final export |
| `artifacts/final/evidence/release_v2/` | Current report-ready export |
| `handoff/final_person2_handoff (1).zip` | Verified partner handoff with frozen inputs and saved runs |
| `output/final_report_packet.zip` | Compact report-writing packet; excludes large training checkpoints |

A fresh checkout needs the supplied partner ZIP for large files. Restore it with
`python scripts/restore_final_handoff.py "handoff/final_person2_handoff (1).zip"`.
Use [the current handoff guide](docs/final_handoff.md) for the identities,
verification results and exact paths. The original training source identity is
unchanged. `.gitattributes` preserves its recorded line endings.

## Local environment

Use the existing Windows CPU environment for report preparation. For a fresh one:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install "torch>=2.4,<3" --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

`pyproject.toml` is the dependency manifest. Recorded GPU versions and hardware
are under `artifacts/final/runtime/` and `training_environment.json`; the local
CPU environment is for evidence preparation/portability, not replacement GPU
results.

## Project records

- [Frozen study protocol](docs/final_protocol.md): architecture, losses, splits,
  schedules, checkpoint policies, hypotheses and compute definitions.
- [Final roadmap](MoE_Final_Roadmap.md): original sequential Part A/B obligations.
- [Report evidence guide](docs/report_readiness.md): section-to-evidence mapping,
  four-figure plan, verified related-work links and remaining manuscript tasks.
- [Deferred codebase work](docs/deferred_work.md): optional production/refactoring
  improvements; planned report results are not deferred.
- [Project proposal](docs/course/project_proposal.md) and
  [midterm report](docs/course/midterm_report.md): historical motivation and scope.

Milestone code/results, the original handoffs and old `*_pending` evidence are
preserved as history. Use the current report guide, rather than historical
pending statements, to select final numbers and figures.
