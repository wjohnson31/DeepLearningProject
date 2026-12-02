# Final sprint sequential handoff

Use this document with [the final roadmap](../MoE_Final_Roadmap.md) and [the frozen protocol](final_protocol.md). Karan commits and pushes this repository, then sends William `handoff/final_person1_files.zip` separately. GitHub supplies code, documentation and collected evidence; the ZIP supplies ignored data and final run folders. William works next in that restored checkout. There is no parallel implementation or merge between the two halves.

## Current state

Part A implementation and experimental acceptance passed after the Colab return was verified and imported locally. **The authoritative experiment status is `artifacts/final/person1/completion.json`, with checks in `artifacts/final/validation/person1_acceptance.json`.** Nine of nine assigned cells completed 5,000 updates, all 18 endpoint/best dev evaluations reproduced exactly, and all 65 Colab tests passed without skips. No real test inference has occurred. A future pending status must still be investigated rather than treated as completion.

The full 18-cell matrix is retained. Karan owns D1/M1 seeds 0, 1, 2 and M4/M5/M6 seed 0. William owns M4/M5/M6 seeds 1, 2 plus D2/M2/M3 seed 0. All use the frozen 5,000-update T4/FP16 protocol. Original milestone evidence and local checkpoints are preserved; the final matrix uses fresh runs.

The completed collection is `artifacts/final/person1/collected_20261129T034950/`.
Read [the findings](../artifacts/final/person1/findings.md) before takeover:
M1 beats D1 in all three seeds, while seed-0 M6 essentially ties M1. M4 has
less uniform routing without inactive experts. These dev results do not yet
establish a schedule advantage. Mean training-update time was 132.62 seconds
for D1 and 260.53 seconds for M1; nine runs totaled 32.60 minutes of updates
and 34.84 minutes of internal elapsed time, excluding setup and transfer.

Send **`handoff/final_person1_files.zip`** with the GitHub repository link.
It contains only `data/processed/tinystories_10m_bpe4096/` and
`runs/final/final_v1/`, plus a checksum manifest. This includes the frozen
tokenizer/arrays, every pilot/completion attempt, best/last checkpoints,
raw logs, configs, environments and original training-source snapshots.
It does not contain another copy of the repository README or working code.
The checksum/size inventory is `handoff/final_person1_files.json` in GitHub.
The original Colab return at `output/final_person1_handoff.zip` is retained
as an archive and can serve as a fallback input to the same restore command.
Package source remains `0c6b3ccdebd2708f7fd3dcf619b13f14bae7de56c445e98f7bdeacc4337f3d63`;
data metadata remains `6f7ac8da8f4244be8bd887febb9b5c652aba14501b2a24c9bdfa759f75405809`.

The [GitHub-plus-ZIP check](../artifacts/final/validation/github_handoff.json)
passed archive/data checksums, restoration without replacing repository files,
strict dense/MoE checkpoint loads, small CPU dev inference, all-cell status,
the partner dry-run, and table regeneration in a fresh checkout. CPU checks
only establish portability; the full GPU reproduction remains the evidence
for the reported dev scores.

## William starts from GitHub and the ZIP

1. Clone/pull Karan's completed Part A commit. Keep the checkout's `.gitattributes`;
   it preserves the frozen source and evidence hashes across operating systems.
2. Put the separately supplied ZIP at `handoff/final_person1_files.zip` in that
   checkout. This file is intentionally absent from GitHub.
3. Create/activate a Python environment using the [README setup](../README.md#local-setup).
   With that environment active, run these commands from the project root:

```bash
python -m pip install -e ".[dev]"
python scripts/restore_final_handoff.py handoff/final_person1_files.zip
python scripts/verify_final_person1.py --require-experiments --bundle handoff/final_person1_files.zip
python scripts/run_final_study.py --status
python scripts/run_final_study.py --owner person2 --dry-run
```

The restore command verifies every ZIP payload hash, matches the repository's
data/checkpoint identities, and rejects conflicting local files before copying.
Identical existing files are left in place. It copies only frozen data and final
run files, including when given the original full Colab return ZIP as a fallback.
It never overwrites source, documentation, or `artifacts/final/` from GitHub.
Validation uses recorded GPU reproductions; these commands do not retrain,
score real test targets, or replace them with CPU scores.

Expected status: D1/M1 seeds 0, 1, 2 and M4/M5/M6 seed 0 are complete;
M4/M5/M6 seeds 1, 2 and D2/M2/M3 seed 0 are missing and assigned to William.
All nine completed cells have 5,000 updates and eighteen accepted checkpoint-role
dev reproductions. No additional Part A GPU work is needed from Karan.

The old milestone checkpoints are not needed for this continuation: all final
cells are fresh runs, and the historical milestone evidence is already in Git.
Do not rerun `audit_final_inputs.py` unless separately restoring that historical
archive; it audits the original milestone files rather than the final handoff.

## William prepares one Colab notebook session

After restoring the files locally, build the notebook's upload bundle from the
current GitHub checkout. This bundles code with inputs only for Colab execution:

```bash
python scripts/build_bundle.py --require-data --include-run runs/final/final_v1 --output output/final_person2_colab_bundle.zip
```

Open `notebooks/Final_Colab.ipynb` in Colab, select a **T4**, set
`OWNER="person2"`, leave `RUN_COMPLETE=True`, and upload the generated
`final_person2_colab_bundle.zip` when cell 2 asks. The files-only partner ZIP
is restored locally first; it is not the notebook's source/upload bundle.
Use William's own Drive. The frozen package lock/environment in
`artifacts/final/runtime/` comes from GitHub and is included in this generated
Colab bundle. The notebook restores the recorded numeric environment and runs
only the selected owner's nine pilots/full runs, then verifies dev and exports
results. Compatible completed runs are skipped after a disconnect.

William then implements Part B's statistics, profiling, qualitative analysis,
final checkpoint freeze/test evaluation and evidence validation. These Part B
scripts are intentionally not marked implemented by Part A. Real test evaluation
is absent from the notebook. Dates, runtime estimates and quotas never reduce
the scope automatically; a reduction requires an explicit human decision.

```bash
python scripts/run_final_study.py --plan configs/final/study.yaml --owner person2 --dry-run
python scripts/run_final_study.py --plan configs/final/study.yaml --owner person2 --stage complete --device cuda
python scripts/collect_final_results.py --plan configs/final/study.yaml --owner person2 --verify-dev --device cuda --output artifacts/final/person2/collected_v1
```

Every Part B code/analysis obligation is in sections B1–B6 of the roadmap. Put new analysis scripts under `scripts/`; adding package modules would alter the frozen source hash. William owns necessary fixes/reruns after takeover. Scope changes require a human decision; model/data/provenance bugs require explicit correction and affected-evidence regeneration.

## Artifact index and regeneration

| Path | Contents |
| --- | --- |
| `configs/final/study.yaml` | Fixed matrix, owner, groups, base configurations |
| `artifacts/final/protocol.json` and `source_manifest.json` | Frozen settings and package identity |
| `artifacts/final/validation/` | Input/model audits, tests and acceptance |
| `artifacts/final/runtime/` | Colab package lock and environment capture |
| `artifacts/final/run_registry.json` | Every cell's status, relative paths, hashes and saved lineage |
| `artifacts/final/person1/collected_*/` | CSV/JSON, comparison audits, merged raw logs, dev reproductions, plots and manifests |
| `runs/final/final_v1/` | Ignored; supplied in the ZIP, with all saved attempt parents and best/last checkpoints |
| `handoff/final_person1_files.json` | Git-tracked checksum, size, file counts and included paths for the separate ZIP |

To recollect without replacing existing evidence, choose a new output directory. An identical fully verified collection can be reused. The exporter never scores real test targets.

```powershell
.\.venv\Scripts\python.exe scripts/collect_final_results.py --output artifacts/final/person1/collected_review
.\.venv\Scripts\python.exe scripts/build_bundle.py --files-only --require-data --include-run runs/final/final_v1 --output handoff/final_person1_files.zip
```

Both authors divide and write the report after the implementation blocks. Report prose and submission are not William's sole responsibility.

## William continuation, December 1, 2026

The extracted partner drop matched all 440 manifest hashes. Its final runs are
restored in this checkout, and `scripts/verify_final_person1.py --require-experiments`
passed for Karan's nine cells. Part B code is in place and
`scripts/validate_final_packet.py --stage code` passes. The complete packet does
not: nine cells, the CUDA benchmark, and test evaluation are still absent.
Nothing in the tooling removes those cells.

After the T4 notebook returns the nine cells into `runs/final/final_v1/`:

```bash
python scripts/run_final_study.py --status
python scripts/analyze_final_results.py --split dev --output artifacts/final/evidence/dev_analysis
python scripts/profile_final_models.py --plan configs/final/study.yaml --device cuda --output artifacts/final/evidence/profiling
python scripts/final_qualitative.py --registry artifacts/final/run_registry.json --prompts configs/final/qualitative_prompts.json --device cuda --output artifacts/final/evidence/qualitative
python scripts/run_final_evaluation.py --write-freeze
python scripts/run_final_evaluation.py --freeze artifacts/final/evaluation_freeze.json --device cuda --output artifacts/final/evidence/test
python scripts/analyze_final_results.py --split test --output artifacts/final/evidence/test_analysis
python scripts/export_final_evidence.py --sources artifacts/final/evidence --output artifacts/final/evidence/release_v1
python scripts/validate_final_packet.py --root . --stage complete
python scripts/build_bundle.py --require-data --include-run runs/final/final_v1 --output output/final_project_complete.zip
```

`--allow-partial` can refresh a labeled development table before the matrix is
complete. It does not change the study. CPU `--allow-cpu` profiling is an
implementation check and is rejected as study timing evidence.
