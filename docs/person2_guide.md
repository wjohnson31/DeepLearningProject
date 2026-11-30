# Person 2: MoE implementation and Colab runs

**Milestone reproduction guide.** For the current final sprint, start with
[the final handoff guide](final_handoff.md) and
[Part B of the final roadmap](../MoE_Final_Roadmap.md#5-part-b-william-completes-the-experiments-and-project-evidence).
The notebook, run paths and conditional M6 instructions below describe the
earlier milestone; they do not govern the final study's fixed 18-cell scope.

## Current scope

The first paired Colab experiment is complete and audited. See [`../artifacts/person2/colab_results/summary.md`](../artifacts/person2/colab_results/summary.md): both D1 and M1 reached 5,000 updates on Tesla T4/FP16, all 27 Colab tests passed, and M1 reduced development perplexity by 5.75% in seed 0 while taking about twice the training time. The proposal, supplied midterm report, and final guidelines are linked from the [repository README](../README.md#project-documents). The workflow below documents reproduction and later runs.

B1 handoff acceptance is complete. The shared model/trainer now supports dropless token-choice MoE in blocks 2 and 4, four independent experts per MoE layer, and top-1 routing. Selected experts retain their original full-softmax gate weights. Router probabilities, load balancing, and z-loss use FP32 under autocast. Auxiliary losses are calculated per microbatch and averaged over contributing MoE layers.

M1 uses fixed alpha 0.01. M6 decreases alpha to 0.001 by update 2,500 of the frozen 5,000-update horizon. The z-loss coefficient remains 0.001. Top-2 dispatch has correctness coverage; its training comparison is deferred beyond this milestone.

The reference M1 has 4,367,624 stored trainable parameters. Its analytical forward matmul cost is 5,508,096 FLOPs/token versus D1's 5,505,024: a 0.0558% increase. This counts selected experts and router projections, excludes scalar/dispatch operations, and does not predict measured GPU speed.

## What to upload to Colab

Use these two files together:

1. `notebooks/Person2_Colab.ipynb`: open through Colab's notebook-upload dialog.
2. `output/person2_colab_bundle.zip`: select when the notebook's setup cell prompts for a ZIP. It contains current source, configurations, tests, docs, and the frozen tokenizer/data.

Regenerate the ZIP after source changes:

```powershell
.\.venv\Scripts\python.exe scripts/build_bundle.py --require-data --output output/person2_colab_bundle.zip
```

The ZIP uses current project files; the partner's original handoff ZIP does not contain this MoE implementation. Large inherited CPU checkpoints are unnecessary for the new GPU pair and are omitted by default. Keep them preserved locally and in the original handoff archive.

## Run order

Select a GPU runtime, preferably T4 when available, then run the notebook cells in order:

1. Mount Drive, upload/reuse the project ZIP, verify checksums, and install dependencies.
2. Verify CUDA availability, run the tests including the FP16 test, and check real-data M1 correctness.
3. Run the two-update real-data M6 smoke check through the actual FP16 trainer. This demonstrates integration only.
4. Run D1's 200-update pilot. Inspect measured throughput and the remaining-training estimate before continuing to 5,000 updates.
5. Run M1's 200-update pilot, inspect overhead, then continue to the same 5,000-update budget.
6. Leave full M6 training disabled unless time remains. Its experiment starts separately from the smoke check.
7. Re-evaluate selected checkpoints and export report figures, tables, protocol checks, and the review ZIP.

Both GPU models train from scratch under the same data/seed/precision/batch/optimizer protocol. Reusing the inherited CPU/FP32 result as a GPU timing control would mix protocols. The inherited result remains valid baseline evidence.

## Restarts and persistent files

Drive outputs default to `MyDrive/MoE_Person2/milestone_seed0/`. Frozen protocols and per-model attempt directories are saved there. Rerunning a stage returns a completed checkpoint or resumes the latest saved attempt into a fresh directory. Completed updates are not intentionally repeated; work after the latest checkpoint may need replaying after an interruption.

The helper rejects changes in code, data, common settings, GPU, or numeric environment. If a reconnect supplies different hardware, use the original hardware for this pair or start a new matched study in a new experiment directory. Do not relax the guard to combine timings silently. If the project ZIP changes after imports, restart the runtime before rerunning setup.

Checkpoints contain the result snapshot and evaluation history, allowing JSON exports to be recovered after interrupted writes. Save all parent attempts; full-run raw logs contain only that resumed segment. The complete trajectory spans its parent pilot/attempt logs.

## Bring evidence back

Use the local project folder as the working copy for code, frozen inputs, and saved training state. Keep full training and intensive profiling in Colab; Drive provides persistent storage during those runs. After a run, retrieve its outputs locally so continuing development does not depend on browsing Drive.

The notebook's final cell currently downloads a small `person2_results_*.zip` containing raw logs, metrics, configurations, code snapshots, tests, and figures. It excludes `.pt` files. The small ZIP can be placed in `output/` for inspection, or retrieved through the connected Drive integration. Retrieve `best.pt` and `last.pt` separately for each run and preserve its parent attempts. Saving the notebook alone does not save its runtime files.

The milestone GPU study is restored locally under `runs/colab/milestone_seed0/paired/`, preserving the original D1/M1 attempt names. Each model has a 200-update pilot and a completed 5,000-update run, with both checkpoints, raw logs, configuration, environment, code identity, and source snapshot. `runs/colab/milestone_seed0/local_checkpoint_manifest.json` records file hashes and local validation. The frozen data/tokenizer is already in `data/processed/tinystories_10m_bpe4096/`. These large local files remain ignored by Git.

`best.pt` contains the selected model for evaluation. `last.pt` also preserves optimizer, scaler, RNG, and batcher state for compatible training resumption. D1 and M1 already reached their frozen horizons; continuing project development does not require extending or repeating them. New controls and full M6 training start as new experiments. Exact continuation of an interrupted GPU attempt still requires its recorded code, configuration, hardware, and numeric environment.

Evidence exports include unrounded CSV/JSON, learning curves, early/late development expert-use plots, and a vector PDF architecture figure. `comparisons.json` checks protocol compatibility and selects checkpoints only within a shared exposure prefix. Partial trials are labeled; no final-test data is evaluated. A single seed or smoke run does not establish robustness or a scheduling benefit.

## Lightweight local checks

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m moe_transformer.checks --config configs/m1.yaml --device cpu --output artifacts/person2/m1_real_data_checks.json
```

Keep intensive profiles and full training in Colab. Flag the run and measured estimate before starting it. The returned `person2_results_20261105T024341018357Z.zip` has been audited and its report evidence is preserved under `artifacts/person2/colab_results/`. Downloaded GPU checkpoints are checked locally by loading their model state on CPU and matching their saved identities and metrics to that evidence. This is an integrity check, not a new full development evaluation or a GPU timing measurement.
