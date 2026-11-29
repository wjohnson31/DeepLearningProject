# TinyStories dense and MoE milestone

This repository contains the dense TinyStories baseline and the second-half
MoE implementation: dropless expert routing, balancing/z-loss, a scheduled
balancing coefficient, shared training/evaluation, and experiment evidence exports.

**Person 2:** read `docs/person2_guide.md`. Use `notebooks/Person2_Colab.ipynb`
with `output/person2_colab_bundle.zip` for the paired GPU D1/M1 experiment.
The paired Tesla T4/FP16 runs are complete: M1 development perplexity is 10.8282
versus D1's 11.4892 at 5,000 updates each. All 27 Colab tests passed. See
[`artifacts/person2/colab_results/summary.md`](artifacts/person2/colab_results/summary.md)
for the audited results, compute trade-offs, and report figures.

**Midpoint report preparation:** comprehensive [writing notes](docs/midterm_report_notes.md),
a [printable PDF](artifacts/person2/midterm_report_notes.pdf), and
[BibTeX references](docs/midterm_references.bib) cover the supplied rubric and verified evidence.

**Continuing toward the final project:** use the completed results above and the
next steps below. `handoff.md` and `docs/person1_guide.md` preserve the original
CPU baseline and first-half workflow. `docs/person2_guide.md` describes the
completed GPU experiment and its reproducible Colab workflow.

## Continue from the milestone

The saved experiments cover D1 and fixed-balancing M1, seed 0. Full scheduled
M6 training, balancing controls, repeated seeds, and final-test evaluation are
still pending in the available records. The repository contains writing notes;
the submitted milestone PDF and final-report instructions are not present.

Recommended next work:

1. Preserve the seed-0 results and their original code/data identities. The
   complete merged logs, configurations, evaluation histories, exact tables,
   and figures are under `artifacts/person2/colab_results/`.
2. Add configurations for M4 (zero balancing) and M5 (fixed alpha 0.001), then
   compare them with M1 and full M6 under the same frozen budget and z-loss.
   M4 tests whether balancing changes expert use; M5 distinguishes scheduling
   from simply using a lower fixed coefficient.
3. Repeat the comparisons supporting the final claims with additional seeds.
   Keep prediction quality, analytical forward FLOPs, measured time, and memory
   as separate measurements. Top-2/eight-expert training is a later priority.
4. Run intensive jobs in Colab after inspecting pilot estimates. Retain all
   parent attempts in Drive. The study helper rejects changed code, hardware,
   numeric environment, or common settings; start a new matched study when the
   protocol changes instead of relaxing that guard.
5. Freeze model decisions before final-test evaluation. The current evaluation
   CLI intentionally evaluates development data only; explicit final-test
   support and checks remain part of the final phase. Use the actual course
   final-report instructions when organizing the final deliverables.

The historical writing plan in `docs/midterm_report_notes.md` supplies H1–H3,
the result interpretation, references, and proposed controls. Adjust its dates
to the current project schedule; planned work there is not completed evidence.

## Files supplied separately from Git

Git contains source, tests, notebooks, configurations, documentation, and the
small experiment records/figures, including the curated training logs. Large
token arrays, checkpoints, local environments, and generated ZIPs are ignored.

On a fresh clone, recover the **existing frozen data** from
`MyDrive/MoE_Person2/person2_colab_bundle.zip` or the original partner handoff
archive. Extract only `DeepLearningProject/data/processed/` into the matching
local `data/processed/` directory; keep the current Git source. Verify its
metadata identity against `artifacts/person2/colab_results/protocol.json` with
`moe_transformer.data.validate_processed_data` before training. Preparing data
again creates a new artifact set unless the recorded identities match.

The original GPU checkpoints and parent attempts remain under
`MyDrive/MoE_Person2/milestone_seed0/`. The Drive files must be made available
separately to the person continuing the experiments; this Git push does not
change Drive sharing. Local copies of the bundles remain in ignored `output/`.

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

- Source code, exact chosen config, environment.json, code_identity.json.
- The entire processed-data directory, including tokenizer and metadata.
- Run directory containing best.pt, last.pt, train.jsonl, evaluations.json,
  results.json and a snapshot of the source used.
- Reproduced development evaluation, learning curve, and correctness records.
- handoff.md, updated with the completed GPU run's metrics and paths.

See docs/person1_guide.md for the data/model/training explanation and
handoff.md for the current measured status.

## Quick synthetic check (optional)

~~~bash
python -m moe_transformer.prepare_data --config configs/smoke.yaml --source synthetic
python -m moe_transformer.train --config configs/smoke.yaml --device cpu \
  --run-dir runs/synthetic_check
~~~

Synthetic and repeated-batch checks are implementation checks only.

## Build a portable bundle

~~~bash
python scripts/build_bundle.py
# To include a particular run in a handoff archive:
python scripts/build_bundle.py --output output/person1_handoff.zip \
  --include-run runs/D1_cuda_full
~~~

For the current Person 2 workflow, include the frozen inputs and current code:

~~~powershell
.\.venv\Scripts\python.exe scripts/build_bundle.py --require-data --output output/person2_colab_bundle.zip
~~~

`configs/m1.yaml` is the fixed-balancing reference; `configs/m6.yaml` uses
the proposed schedule. `configs/smoke_moe.yaml` is a synthetic CPU check only.
Export measured evidence with `python -m moe_transformer.evidence RUN_DIR... --output NEW_DIRECTORY`.
