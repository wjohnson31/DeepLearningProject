# Person 2 takeover review

Reviewed November 4, 2026, before MoE implementation.

## Scope and evidence

Reviewed the milestone roadmap, README, handoff, Person 1 guide, all source modules, configurations, tests, packaging/verification scripts, Colab notebook, and saved baseline evidence. The separate proposal PDFs, milestone rubric PDF, and overall/revised project roadmaps referenced by the milestone roadmap are absent from this checkout; their contents have not been independently checked.

The repository contains one commit, `be91b30` (`first commit`). The milestone roadmap was already untracked when this review began. The initial review preceded implementation; the subsequent second-half work is summarized below.

## What Person 1 delivered

- Data preparation selects whole TinyStories stories from a pinned revision, removes duplicates/overlaps, fits byte-level BPE on retained training stories, and saves split identities and checksums.
- The dense decoder has four pre-normalized blocks, width 192, four heads, FFN width 768, context 128, learned positions, and tied token/output weights.
- Shared training supports AdamW, gradient accumulation, clipping, mixed precision on CUDA, frozen learning-rate horizons, checkpoints, and deterministic resume.
- Development evaluation computes token-weighted CE and perplexity independently of auxiliary penalties; it already aggregates per-layer routing counts when supplied.
- The balancing schedule already implements fixed, zero, and scheduled policies. The trainer already adds balancing and router z-loss terms.
- Eleven pytest tests cover data integrity, causality, auxiliary-loss averaging, evaluation weighting, accumulation, overflow replay, and checkpoint recovery/resume.

Saved `artifacts/person1/baseline_results.json` records a complete, seed-0 D1 run: 5,000 updates, 20,480,000 target-token exposures, 2,590,848 parameters, development CE 2.43751250, and perplexity 11.44453700. Its environment was macOS CPU/FP32. Historical verification records report eleven passing tests, identical resumed update 201, and exact checkpoint CE reproduction. These records are inherited evidence, not checks rerun in this Windows workspace.

## Handoff import and completed B1 acceptance

The initial checkout lacked the frozen data and run directories. On November 4, 2026, imported the partner's `output/person1_handoff.zip` into `data/processed/tinystories_10m_bpe4096/`, `runs/D1_cpu_full/`, and `runs/D1_cpu_pilot/`. The tokenizer, cached arrays, full split metadata, checkpoints, saved configurations, source snapshots, and raw training logs are now present. Existing project source/configuration files were retained; their archive counterparts match after normalizing line endings.

Completed lightweight local verification:

- All 79 manifest file checksums passed; 44 data/run files were extracted without overwriting project source.
- Full-run checkpoint hashes and metadata identity match `artifacts/person1/verification.json`.
- Tokenizer vocabulary size is 4,096; token-array shapes, counts, ranges, checksums, and split story-hash separation passed.
- Combined pilot/full logs contain updates 1-5,000 and 20,480,000 target-token exposures; recorded losses are finite.
- Saved results match the inherited baseline summary, pilot/full configurations match, and both run source identities verify.

The ZIP occupies 129,570,783 bytes; extracted data/run files occupy 172,477,897 bytes. The archive remains in `output/`. Detailed import evidence is in `output/person1_handoff_import.json`. Original artifact recovery is complete; data regeneration or retraining is unnecessary for recovery.

The import itself performed no training or model evaluation. The user subsequently approved local CPU acceptance checks, completed November 4, 2026:

- Created the ignored `.venv/` using Python 3.11.5, installed CPU-only PyTorch 2.15.0+cpu and the project's development dependencies, and passed `pip check`.
- All 11 pipeline tests passed. One integrity test needed to release its memory-mapped readers before replacing its synthetic fixture file on Windows; model/training code was unchanged.
- Loaded `runs/D1_cpu_full/best.pt` and evaluated all 200,064 development targets using CPU/FP32 with four PyTorch threads. Checkpoint loading, data validation, and evaluation took 12.01 seconds. CE was 2.437512998770081 and perplexity 11.444542728343855; the CE difference from the inherited result was 5.0033e-7, below the selected 1e-5 tolerance.
- Resumed the pilot for exactly update 201 into `runs/handoff_acceptance_local_20261105T005827Z/` (the directory timestamp is UTC). Its training CE matched the original update exactly: 4.393307685852051. The update took 1.00 second; loading, updating, development evaluation, and checkpoint writes together took 15.41 seconds. The planned horizon remained 5,000 updates.
- Original run artifacts were preserved, and the final-test partition was not evaluated.

B1 acceptance is complete. Runtime evidence is in `output/person1_local_verification.json`, development metrics in `output/person1_local_dev_evaluation.json`, and test results in `output/person1_local_tests.xml`. Exact installed versions are captured in `output/local_environment_freeze.txt`; Windows setup commands are in `README.md`.

CPU execution requires FP32; `configs/milestone.yaml` defaults to FP16, whereas the imported baseline's saved configuration records FP32. Preserve that saved configuration when reproducing the inherited result. The local Python and NumPy versions differ from the original Mac environment; retain the measured numerical tolerance rather than asserting bitwise-identical development evaluation across platforms.

## Execution environment and Colab handoffs

The user has no local GPU and will switch to Colab for intensive runs. Use the local workspace and `.venv/` for code changes, documentation, static checks, and small CPU checks. The user approved the completed local handoff evaluation and one-update acceptance run.

Before intensive work such as full data/tokenizer regeneration, training profiles, long evaluations, baseline retraining, or M1/M6 training, tell the user which run is ready and provide its exact commands or notebook cells, inputs, and expected output paths. Identify whether the step uses CPU or GPU; estimate runtime from a measured pilot when available. Let the user switch to Colab and run that step before continuing work that depends on its outputs. Do not launch intensive workloads locally by default.

Keep reusable data/tokenizer artifacts, checkpoints, configurations, and logs in persistent storage such as the notebook's mounted Drive folder. Inspect the returned outputs before claiming that a run passed or finished. Colab is not connected to this local workspace automatically.

## Recreating missing artifacts in Colab: fallback only

The original artifacts have now been recovered. This fallback is retained for reference; it is not required for the current handoff.

Yes: the repository can rebuild the prepared data/tokenizer and train D1 from scratch. Data preparation downloads the pinned dataset revision and fits BPE on CPU; it does not require a GPU. Use the GPU runtime for model training and profiling.

1. Package the current source with `python scripts/build_bundle.py --output output/person2_source_bundle.zip`, then load that ZIP through `notebooks/Person1_Colab.ipynb`.
2. The existing notebook assumes prepared data is already in the ZIP. When rebuilding from a checkout without prepared data, insert the following cell **after project setup and before the GPU/pipeline verification cell**:

   ```python
   run_module("moe_transformer.prepare_data", "--config", "configs/milestone.yaml")
   ```

   Run it only when the processed-data directory is absent; preparation refuses to overwrite existing data. Save the resulting directory and reuse it for all paired runs.
3. Run the notebook's correctness checks, 200-update CUDA pilot, full D1 training, checkpoint evaluation, and evidence export. Preserve the planned horizon when resuming; changing to the 2,500-step fallback starts a fresh run.
4. Treat the result as a new D1 experiment. Compare regenerated tokenizer/split hashes and metadata identity with the inherited summaries before claiming the inputs match. GPU/FP16 retraining need not reproduce the recorded CPU/FP32 CE or checkpoint bytes. Keep inherited records separate, save the new identities/metrics, and train M1 against the same regenerated data and CUDA protocol.

Rebuilding is a viable replacement when the original bundle cannot be obtained. Recovering the bundle avoids repeating the completed work and remains necessary to inspect or reuse its exact checkpoint.

## Second-half implementation update

The implementation and local checks below were completed after the user authorized continuing the roadmap. See `docs/person2_guide.md` for the run workflow.

| Roadmap task | Current status and evidence | Remaining work |
| --- | --- | --- |
| B2: MoE dispatch | CPU and CUDA checks passed, including the actual FP16 expert/FP32 router test. | Later architecture/dispatch ablations. |
| B3: losses/schedule | All 5,000 M1 updates have consistent loss accounting; the M6 two-update CUDA smoke passed. | Full M6 and fixed-low/zero-alpha controls remain later work. |
| B4: instrumentation | GPU throughput/memory, analytical FLOPs, and per-layer routing trajectories are saved in `artifacts/person2/colab_results/`. | Repetitions to measure variability. |
| B5: experiments | Matched Tesla T4/FP16 D1 and M1 each completed 5,000 updates; selected development CE reproduced in Colab. | No additional run is needed for the roadmap's milestone experiment target. |
| B6-B7: evidence | Audited tables, architecture, learning curves, trained M1 utilization, and findings are in `artifacts/person2/colab_results/`. | Write and review the joint report. |

Implementation and validation details:

- Only zero-based blocks `[1, 3]` receive MoE FFNs; surrounding dense paths and the tied output head remain compatible with D1 checkpoints.
- Top-1 gates retain full-softmax probabilities. Router computations/losses are FP32, and all assignments execute without capacity dropping. Selected expert computations follow the surrounding autocast context.
- Auxiliary losses are averaged over contributing MoE layers and computed per microbatch during gradient accumulation. Diagnostic counts are detached and stay on device during training.
- The four-expert top-1 reference has 4,367,624 parameters and 5,508,096 analytical forward matmul FLOPs/token, versus 5,505,024 for D1 (0.0558% higher). This is not a measured speed claim.
- Real-data M1 checks passed for shapes, causality, finite gate gradients, repeated-batch learning, and checkpoint reload. These are correctness checks, not a trained M1 experiment.
- The two-update CPU M6 smoke preserved the 5,000-step horizon and logged decreasing alpha with separate CE/balancing/z/total losses. It took 130 seconds including two whole-development evaluations and checkpoint writes; it is not a throughput pilot.
- `artifacts/person2/dense_regression.json` records a second evaluation after integration: CE again matched the inherited result within 5.0033e-7. That command took 51.92 seconds locally, versus 12.01 seconds in the earlier acceptance run; these timings are observations, not a controlled performance comparison.
- The Colab helper freezes the paired protocol, resumes saved attempts without extending horizons, and restores JSON exports from checkpoint snapshots after interrupted writes. The notebook rejects stale imports when the source ZIP changes.
- Evidence exports label incomplete budgets and audit protocol differences. A shared-prefix comparison excludes checkpoints beyond that prefix and never selects diagnostic step 0.

Colab results returned and audited on November 4 (archive timestamps are November 5 UTC): 27 tests passed with none skipped, real-data M1 checks passed, and both matched models reached 5,000 updates / 20,480,000 exposures. M1 development CE/PPL was 2.382156/10.828220 versus D1's 2.441404/11.489166. Final-session throughput was 83,507 versus 164,112 tokens/s. Full logs, configurations, source snapshots, evaluation opportunities, routing counts, and the export manifest were checked locally. Selected-checkpoint CE reproduction is recorded by Colab; checkpoint files remain in Drive and were not evaluated again locally. See `artifacts/person2/colab_results/validation.json` and `summary.md`. Full M6, controls, repeated seeds, and final-test evaluation remain unperformed.

## Controlled comparison and completion criteria

Retain the tokenizer, data order, context, seed, optimizer, learning-rate horizon, effective batch, precision, exposure budget, and trained-checkpoint selection rule. D1's recorded development steps include the pilot endpoint at 200 as well as every 500 updates; mirror those evaluation opportunities for M1.

For a CUDA study, rerun D1 and M1 under the same device/precision protocol. CPU/FP32 results can supply quality evidence, while timing comparisons must account for hardware; the inherited Mac timing is not a Windows or GPU measurement.

Prioritize B1, correct top-1 M1, compute/utilization reporting, and schedule smoke evidence. Save exact exposures for partial runs; use only matched-prefix baseline results for prefix comparisons. Keep the final-test partition unevaluated for the milestone. Finish with traceable figures/tables and a findings note before joint report writing; defer full M6/control sweeps, top-2/eight-expert experiments, and repeated seeds as the roadmap permits.
