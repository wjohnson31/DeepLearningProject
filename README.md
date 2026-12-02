# TinyStories dense and MoE project

This repository contains the dense TinyStories baseline and the second-half
MoE implementation: dropless expert routing, balancing/z-loss, a scheduled
balancing coefficient, shared training/evaluation, and experiment evidence exports.

**Current status:** final sprint Part A has passed local acceptance: all nine
assigned T4/FP16 runs completed 5,000 updates, all 18 development checkpoint
evaluations reproduced exactly, and all 65 Colab tests passed. Across three
seeds, M1 mean dev perplexity is 10.9139 versus D1's 11.4743. See the
[Part A findings](artifacts/final/person1/findings.md) and
[acceptance record](artifacts/final/validation/person1_acceptance.json).
William's nine training cells, the CUDA benchmark, and real test evaluation remain.
Part B's analysis and export scripts are implemented; `validate_final_packet.py --stage code` passes.
The [milestone results](artifacts/person2/colab_results/summary.md) are preserved.

Use the [final handoff guide](docs/final_handoff.md) for the current workflow.
The [milestone development guide](docs/person2_guide.md) explains the original
model implementation and paired experiment.

## Project documents

| Document | Purpose |
|---|---|
| [Project proposal](docs/course/project_proposal.md) | Original research direction and planned experiments. |
| [Midterm report](docs/course/midterm_report.md) | The team's supplied milestone report and stated next steps. |
| [Final report guidelines](docs/course/final_report_guidelines.md) | Course requirements and grading rubrics for the final deliverable. |
| [Milestone roadmap](MoE_Milestone_Roadmap.md) | Historical plan for the first sprint; its task labels and dates are not a final-sprint assignment. |
| [Final sprint roadmap](MoE_Final_Roadmap.md) | Sequential project work: Karan completes Part A, hands over the complete working copy, then William completes Part B and the final evidence. |

Use the [final sprint roadmap](MoE_Final_Roadmap.md) for the next implementation
conversation. It defines both consecutive work blocks, the experiment matrix,
acceptance checks, portable handoff, and evidence needed for the final report.
Report writing will be divided separately after both implementation blocks.

**Final sprint handoff:** use [the final handoff guide](docs/final_handoff.md)
after cloning this GitHub repository. Karan supplies
`handoff/final_person1_files.zip` separately; it contains the frozen inputs
and saved final runs that Git ignores. Restore it with
`python scripts/restore_final_handoff.py handoff/final_person1_files.zip`.
Code, documentation, results tables, plots, and environment records come from
GitHub. William can use `notebooks/Final_Colab.ipynb` with `OWNER="person2"`
and his own Drive after following the guide's Colab preparation commands.
Actual completion is recorded in `artifacts/final/person1/completion.json`.
Dates and runtime estimates never reduce the study automatically.

`handoff.md`, `docs/person1_guide.md`, and `docs/person2_review.md` preserve the
original CPU baseline and takeover history. The [midterm writing notes](docs/midterm_report_notes.md),
[notes PDF](artifacts/person2/midterm_report_notes.pdf), and
[references](docs/midterm_references.bib) are preparation material, separate from
the report above. Earlier statements in those historical records about missing
documents or Drive-only checkpoints describe the checkout at that time; use the
document links and local artifact paths in this README for the current state.

## Continue from Part A

The final study now contains D1/M1 at seeds 0, 1, 2 and M4/M5/M6 at seed 0.
These are fresh final-study runs; the original milestone evidence is unchanged.
Part B's analysis, profiling, qualitative, test-evaluation, export, and packet
validation scripts are in `scripts/`. The nine Person 2 cells are still missing,
CUDA profiling has not been measured, and the real test split has not been scored.
A labeled development analysis of the finished cells is in
`artifacts/final/evidence/dev_analysis_pending/`. Seed-0 greedy continuations and
the fixed 16-window development sample are in
`artifacts/final/evidence/qualitative_seed0/` from a CPU evaluation of the saved
checkpoints. That CPU pass is not the T4 timing study.

William continues with Part B in the [final roadmap](MoE_Final_Roadmap.md):

1. The handoff runs are restored under `runs/final/final_v1/`. Keep the frozen
   source bytes: several package files are CRLF so the training hash still matches.
2. On a Colab T4, build `output/final_person2_colab_bundle.zip`, open
   `notebooks/Final_Colab.ipynb` with `OWNER="person2"`, and finish M4/M5/M6 at
   seeds 1 and 2, then D2/M2/M3 at seed 0.
3. Bring those attempts and checkpoints back, then run the commands in
   [the handoff guide](docs/final_handoff.md). Profiling and test scoring stay on
   the T4. `scripts/validate_final_packet.py --stage complete` rejects the packet
   until those results exist.
4. Freeze checkpoint roles before real test evaluation. No real test inference
   has occurred. Both authors write the report afterward.

The historical writing plan in `docs/midterm_report_notes.md` supplies H1–H3,
the result interpretation, references, and proposed controls. Adjust its dates
to the current project schedule; planned work there is not completed evidence.

## Files supplied separately from Git

Git contains source, tests, notebooks, configurations, documentation, and the
small experiment records/figures, including the curated training logs. Large
token arrays, checkpoints, local environments, and generated ZIPs are ignored.

Keep experiment inputs and checkpoints inside the local project folder, while
leaving them ignored by Git. Use this checkout as a self-contained working
copy: after Colab runs, retrieve the required results, checkpoints, and parent
attempts locally so continued development does not depend on Drive-only files.
The current development copy uses:

| Local path | Contents |
|---|---|
| `data/processed/tinystories_10m_bpe4096/` | Frozen tokenizer, metadata, and train/dev/test token arrays. |
| `runs/D1_cpu_full/`, `runs/D1_cpu_pilot/` | Original inherited CPU baseline and pilot. |
| `runs/colab/milestone_seed0/paired/` | GPU D1/M1 pilots and completed runs, including `best.pt`, `last.pt`, raw logs, configurations, and source snapshots. |
| `runs/colab/milestone_seed0/local_checkpoint_manifest.json` | Local checkpoint hashes and validation against the saved code, data, and results. |
| `artifacts/person2/colab_results/` | Curated GPU results and report evidence, tracked in Git. |
| `runs/final/final_v1/` | Nine completed final-study cells, including every pilot/resume parent and best/last checkpoint. |
| `artifacts/final/` | Frozen protocol, final registry, collected dev results, plots, environment, tests, and handoff acceptance. |

Continue development from this local copy; there is no need to rebuild the
frozen inputs or repeat completed final-study cells. Their 5,000-update budgets
are finished. Use saved models for evaluation and continue the nine remaining
cells assigned to William.
The [final sprint roadmap](MoE_Final_Roadmap.md) specifies the new matched study
and the checks required to reuse milestone results under its final protocol.

A fresh Git clone needs `handoff/final_person1_files.zip`, supplied separately
by Karan. The restore command above verifies the archive and rejects local
conflicts before copying its data and final runs. It never replaces GitHub
code, documentation, or evidence. The original Colab return,
`output/final_person1_handoff.zip`, can be passed to that same restore command
if needed; only its data and final runs are copied. Preparing data again
creates a new artifact set unless the recorded identities match.

Drive retains the original GPU study under
`MyDrive/MoE_Person2/milestone_seed0/` for Colab persistence and backup. Keep
Drive copies until local downloads are verified; routine local development
should use the files in this checkout.

**Partner handoff:** commit and push the repository, then send
`handoff/final_person1_files.zip`. Its checksum and contents are recorded in
`handoff/final_person1_files.json`. The ZIP is ignored by Git; all handoff
instructions are in this repository. No shared Drive access is needed.
The saved `runs/**/source/` snapshots inside the ZIP preserve training
provenance; the partner works on the current source from GitHub.

Source line endings and saved evidence bytes are pinned in `.gitattributes`
so a fresh checkout preserves the recorded hashes. Keep those conventions when
reusing an existing study.

## Local setup

~~~bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
export PYTHONPATH="$PWD/src"
pytest
~~~

The explicit PYTHONPATH also supports environments that restrict editable
installation paths. Colab sets it automatically.

### Windows CPU environment

`pyproject.toml` is the dependency manifest; a separate `requirements.txt` is
not required. PyTorch is installed as the `torch` Python package. From the
project root in PowerShell:

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install "torch>=2.4,<3" --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest
~~~

These commands use the virtual environment directly, so activation is optional.
To make `python` refer to this environment in your terminal, run
`.\.venv\Scripts\Activate.ps1`. The `.venv/` directory is ignored by Git.
Use CPU/FP32 for local verification and Colab for full training runs.

## Real data and correctness checks

The prepared data is already included in the bundle. To rebuild in a fresh copy:

~~~bash
python -m moe_transformer.prepare_data --config configs/milestone.yaml
python -m moe_transformer.checks --config configs/milestone.yaml --device cpu \
  --output artifacts/person1/real_data_checks.json
~~~

Preparation refuses to overwrite an existing directory. Reuse the frozen
artifacts for comparisons. metadata.json records the original release,
revision, counts, hashes, tokenizer identity and split assignments.

## CUDA training, resuming and evaluation

~~~bash
# Pilot uses the full planned horizon but stops after update 200.
python -m moe_transformer.train --config configs/milestone.yaml \
  --device cuda --run-dir runs/D1_cuda_pilot --stop-after 200

# Resume that exact protocol into a new output directory.
python -m moe_transformer.train --config configs/milestone.yaml \
  --device cuda --run-dir runs/D1_cuda_full --resume runs/D1_cuda_pilot/last.pt

python -m moe_transformer.evaluate --checkpoint runs/D1_cuda_full/best.pt \
  --device cuda --output runs/D1_cuda_full/reproduced_dev.json
python -m moe_transformer.plotting runs/D1_cuda_full --output artifacts/figures
~~~

For the preplanned fallback, start a fresh run with
--config configs/milestone_2500.yaml. Do not resume the 5000-step pilot under
that shorter schedule.

CPU diagnostic runs add --device cpu --precision fp32. Their throughput and
memory measurements are not CUDA measurements.

## Artifacts to hand over

| Supplied through GitHub | Supplied in `handoff/final_person1_files.zip` |
| --- | --- |
| Source, configs, tests, notebooks and documentation | Frozen processed-data directory, including tokenizer and metadata |
| Protocol, environments, run registry, dev reproductions, tables, plots and acceptance records | Final run folders with best/last checkpoints, every resume parent, raw logs and saved training-source snapshots |

Start with [the final handoff guide](docs/final_handoff.md). The original
data/model explanation and milestone results remain in `docs/person1_guide.md`
and `artifacts/person2/colab_results/summary.md` as historical context.

## Quick synthetic check (optional)

~~~bash
python -m moe_transformer.prepare_data --config configs/smoke.yaml --source synthetic
python -m moe_transformer.train --config configs/smoke.yaml --device cpu \
  --run-dir runs/synthetic_check
~~~

Synthetic and repeated-batch checks are implementation checks only.

## Build handoff and Colab bundles

To regenerate the ignored-files ZIP and its checksum inventory:

~~~bash
python scripts/build_bundle.py --files-only --require-data \
  --include-run runs/final/final_v1 --output handoff/final_person1_files.zip
~~~

After restoring that ZIP into the GitHub checkout, William prepares the full
source/input/run upload bundle for his Colab notebook:

~~~bash
python scripts/build_bundle.py --require-data --include-run runs/final/final_v1 \
  --output output/final_person2_colab_bundle.zip
~~~

The current matrix uses `configs/final/study.yaml` and its eight final base
configs. `configs/m1.yaml`, `configs/m6.yaml`, and `notebooks/Person2_Colab.ipynb`
belong to the earlier milestone workflow. `configs/smoke_moe.yaml` is a
synthetic CPU implementation check.
