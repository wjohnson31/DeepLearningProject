# MoE Transformer final sprint roadmap

Prepared November 28, 2026. This is the execution plan for the project work between the milestone and the final report.

**Karan completes Part A, transfers one complete working copy, and stops implementation. William then completes Part B and finishes the project. The blocks are consecutive; neither requires parallel development, merges between separately developed halves, or Karan returning to finish a dependency.** Each block includes substantial implementation, experiments, and analysis. The split aims for comparable focused effort, rather than just equal numbers of runs.

**Report writing is separate.** After both implementation blocks, both authors will divide the actual report. This roadmap produces the code, experiments, figures, tables, reproducibility records, and technical findings needed to write it. William is responsible for finishing the project evidence, not for writing or submitting the entire report.

**Current report status, December 4, 2026:** all 18 cells completed 5,000 updates,
all 36 frozen checkpoint roles have held-out test results, and the CUDA cost and
qualitative studies are complete. The report closeout supplies the intended
statistics, four focused report figures, tables, routing/cost interpretations,
contributions and reproducibility records in `artifacts/final/evidence/release_v2/`.
Use [the report guide](docs/report_readiness.md) and
`artifacts/final/validation/final_acceptance.json` for the current state.

The checklists below preserve the original implementation contract; unchecked
boxes are not a live experiment-status registry. At the user's direction, this
closeout completes intended report results while deferring general validator
hardening, production refactoring and a redundant full-project ZIP rebuild to
[optional codebase work](docs/deferred_work.md). The supplied full handoff was
already independently extracted and checked; current writing assets have a
compact report packet. Report writing, typesetting and submission remain shared
work to perform after this evidence preparation.

## 1 Sources and starting position

Read these in order before implementing either part:

1. [README](README.md), especially the current local inputs, checkpoints, and handoff preference.
2. [Project proposal](docs/course/project_proposal.md), [submitted milestone text](docs/course/midterm_report.md), and [final report guidelines](docs/course/final_report_guidelines.md).
3. [Audited milestone results](artifacts/person2/colab_results/summary.md), their [validation record](artifacts/person2/colab_results/validation.json), and `runs/colab/milestone_seed0/local_checkpoint_manifest.json`.
4. [Current implementation guide](docs/person2_guide.md), then `config.py`, `model.py`, `train.py`, `evaluate.py`, `experiment.py`, `runtime.py`, `routing_stats.py`, and `evidence.py` under `src/moe_transformer/`.
5. Existing tests and `notebooks/Person2_Colab.ipynb` for the working pilot, continuation, and evidence workflow.

The [milestone roadmap](MoE_Milestone_Roadmap.md) is historical context. Its old dates, unfinished checkboxes, Person 1/Person 2 assignments, and references to absent overall roadmaps do not govern this sprint. Here **Person 1 means Karan and Person 2 means William**; these labels identify this sprint's ownership only.

### What is already done

| Component | Verified starting point | Implication for this sprint |
| --- | --- | --- |
| Data | Frozen TinyStories subset, BPE tokenizer, train/dev/test arrays, metadata, hashes, and story assignments exist locally | Reuse these inputs; do not refit the tokenizer or resplit data |
| Decoder | Four blocks, width 192, four heads, FFN width 768, context 128, tied token/output weights, dropout 0.1 | Keep the backbone fixed except for the explicitly declared D2 control |
| MoE | Dropless token-choice routing, generalized expert count/top-k, FP32 router/losses, balancing and z-loss, per-layer routing counts | Extend the existing implementation and checks; do not rebuild MoE |
| Schedule | M6 coefficient is implemented and smoke-tested through the trainer | Full M6 training and comparisons remain unfinished |
| Training | Deterministic batches, FP16 overflow retry, resumable optimizer/scaler/RNG state, best/last checkpoints, source snapshots | Preserve these guarantees in the new run workflow |
| Completed experiments | D1/M1 seed 0, Tesla T4/FP16, 5,000 updates and 20,480,000 target-token exposures each | Preserve as milestone evidence; neither run needs further training |
| Milestone quality | D1 development CE/PPL 2.441404/11.489166; M1 2.382156/10.828220 | Preliminary single-seed evidence; do not treat as a completed multi-seed study |
| Milestone cost | About equal estimated forward matmul FLOPs, but M1 took about twice the training-update time | Separate arithmetic cost from actual speed; investigate overhead |
| Remaining study | M4, M5, full M6, repetitions, trained architecture ablations, final-test evaluation, final analysis | These are the substance of Parts A and B |

The actual checkpoints are now local under `runs/colab/milestone_seed0/paired/`. Some historical evidence text still describes a former Drive-only state. Use the current README and local checkpoint manifest when locating files; preserve the historical records unchanged.

### Working calendar

The supplied guide gives **December 4, 2026, 11:59 p.m. Eastern**, with no late submission. Both people plan to use Codex and Colab T4 GPUs, with one consecutive implementation day each. Calendar targets provide context for the separately shared report work; they do not authorize automated scope changes:

| Window | Active owner | Target |
| --- | --- | --- |
| Implementation day 1 | Karan | Complete Part A and deliver the verified handoff |
| Implementation day 2, after takeover | William | Complete Part B and freeze final project evidence |
| After both blocks, before the course deadline | Both, outside this roadmap's implementation split | Divide and write the report from the finished evidence |

Keep the ownership order if dates move. Measure actual GPU execution, evaluation, debugging, and transfer cost in A5. The full 18-run matrix and required analyses remain the default regardless of date or elapsed time. **Only an explicit decision by Karan or William may reduce scope.** Codex must report a resource concern and continue unaffected work; it must never omit runs, lower budgets, activate a fallback, or mark a reduced study complete automatically because of a date, runtime estimate, or quota.

## 2 Scientific scope and completion target

The research question is whether small MoE models improve next-token prediction at similar active arithmetic cost, and how balancing strength, scheduling, expert count, and top-k affect quality, expert use, and practical execution cost.

Complete the existing proposal rather than expanding to new datasets or a new routing algorithm. Expert-choice routing, distributed execution, large pretrained models, capacity limits/token dropping, and a broad hyperparameter search are outside this sprint.

### Experiment matrix

Use these IDs consistently in configurations, run directories, tables, and figures. The target is **18 final-study runs**: five core variants at three seeds, plus three exploratory architecture runs. This extends the proposal's 14-run plan by repeating M4 and M5, so H2 and both H3 controls have comparable seed coverage.

| ID | Architecture | Balancing | Seeds | Owner in this sprint |
| --- | --- | --- | --- | --- |
| D1 | Dense, FFN 768 in every block | None | 0, 1, 2 | A: all three |
| M1 | 4 experts, top-1, MoE blocks 2 and 4 | Fixed 0.01 | 0, 1, 2 | A: all three |
| M4 | Same as M1 | Zero balancing coefficient | 0, 1, 2 | A: 0; B: 1, 2 |
| M5 | Same as M1 | Fixed 0.001 | 0, 1, 2 | A: 0; B: 1, 2 |
| M6 | Same as M1 | 0.01 to 0.001 over first half | 0, 1, 2 | A: 0; B: 1, 2 |
| D2 | Dense, FFN widths 768, 1536, 768, 1536 | None | 0 | B |
| M2 | 8 experts, top-1, MoE blocks 2 and 4 | Fixed 0.01 | 0 | B |
| M3 | 4 experts, top-2, MoE blocks 2 and 4 | Fixed 0.01 | 0 | B |

**A owns nine run cells; B owns nine run cells.** A builds the shared experimental foundation and establishes H1 plus initial balancing results. B completes balancing replication, architecture experiments, cost/error analysis, and final evaluation. B also has substantial new analysis code to implement; A must nevertheless deliver working run collection and a stable schema rather than leaving B to reconstruct the experiment pipeline.

Plan resource use for 18 fresh runs under one final implementation. The milestone source identity predates the required D2/evaluation changes, so new final runs avoid silently pooling different implementations. Preserve the original pair as historical results, not as extra independent seed-0 samples. A may reuse those two completed cells only if it documents equivalent training behavior, data, initialization, numerical protocol, schedule, evaluation opportunities, and checkpoint selection in `milestone_reuse.json`, and the final comparison audit explicitly supports their original identities. A different Git commit alone does not invalidate a result. Do not alter the old protocol or weaken resume guards to reuse it. If equivalence is uncertain, execute the two fresh cells already included in the budget.

### Questions the final evidence must answer

| Question | Comparisons and measurements | Interpretation rule |
| --- | --- | --- |
| H1 conditional capacity | M1 versus D1, paired seeds, CE/PPL, equal exposures, forward FLOPs, measured time/memory | Quality and wall-clock speed are separate outcomes; verify forward cost differs by no more than 5% for the matched-compute claim |
| H2 balancing | M1 versus M4, paired seeds, CE plus entropy, maximum share, and inactive experts in each MoE layer over training | Higher entropy without lower CE supports only the utilization prediction; report each part separately |
| H3 schedule | M6 versus both M1 and M5, paired seeds, endpoint CE/PPL and routing trajectories | Beating only M1 does not establish an advantage over a low fixed coefficient; check expert neglect as a separate trade-off |
| Expert count | M2 versus M1 at seed 0 | Exploratory capacity/router-cost result; not a multi-seed robustness claim |
| Top-k | M3 versus M1, and M3 versus D2 at seed 0 | M3 executes more expert work than M1; D2 is its active-FFN-compute control |
| Practical cost | D1/M1, D2/M3, and M1/M2 where available | Similar analytical FLOPs do not imply similar speed; profile before attributing the slowdown to a particular operation |

The existing gates are **selected probabilities from the full expert softmax, without renormalizing the selected subset**. Keep this convention for every MoE variant. Top-k therefore changes both active expert computation and selected gate mass; mention that qualification in the top-k interpretation. All models remain under the proposal's 20M stored-parameter limit; measure actual parameter counts rather than assuming the limit is met.

## 3 Frozen protocol and evidence contracts

### Common settings

| Setting | Required final protocol |
| --- | --- |
| Inputs | Existing `data/processed/tinystories_10m_bpe4096/` with validated hashes |
| Data identity | Original metadata SHA-256 `6f7ac8da8f4244be8bd887febb9b5c652aba14501b2a24c9bdfa759f75405809`; verify against local bytes |
| Dataset size | Train 45,852 stories / 10,000,138 stored tokens; dev 1,047 / 200,143; test 1,042 / 200,132 |
| Evaluation coverage | Dev/test each 1,563 windows and 200,064 predicted targets; record excluded tails separately |
| Tokenization and windows | Frozen 4,096-entry byte-level BPE; context 128; shifted targets; EOS-separated packed stories, no attention reset at EOS |
| Training budget | 5,000 successful optimizer updates; microbatch 16, accumulation 2; 4,096 predictions/update; 20,480,000 target-token exposures/run |
| Optimizer | AdamW, peak LR 0.001, minimum LR 0.0001, warmup 200, cosine decay, betas 0.9/0.95, epsilon 1e-8, weight decay 0.1, clipping 1.0; retain existing parameter decay groups |
| Regularization | Existing dropout 0.1; z-loss coefficient 0.001 for every MoE, including M4; dense auxiliary losses zero |
| Numerics | One matched T4-class CUDA setup, FP16 training with scaling, FP32 router/loss calculations; save actual hardware and library versions |
| Seeds | 0, 1, 2; identical deterministic training order for a given seed across variants |
| Evaluation opportunities | Stage every run at update 200, then finish to 5,000; evaluate at 200 and each multiple of 500, with diagnostic step 0 excluded from selection |
| Saved models | `last.pt` at 5,000 for the fixed endpoint; `best.pt` for the lowest trained development CE, with earliest minimum on a tie |

20.48M exposures are repeated training targets, not 20.48M unique dataset tokens. Changing GPU type, precision, batch shape, horizon, tokenizer, or optimizer creates a protocol amendment and potentially a new matched study. Do not shorten one model's schedule or compare a partial run with another model's full-budget result.

Record the mathematical contract in `docs/final_protocol.md`: input/target shapes `[B,128]`, logits `[B,128,4096]`, shifted next-token targets, and mean negative log likelihood. For a MoE microbatch with `N` tokens, use `f_i = assignments_i/(N*k)`, `P_i = mean_n softmax(router_logits_n)_i`, `L_bal = E*sum_i(f_i*P_i)`, and `L_z = mean_n(logsumexp(router_logits_n)^2)`. Average auxiliary losses over the two MoE layers and accumulation microbatches. The optimized objective is `CE + alpha(u)*L_bal + 0.001*L_z`; reported CE/PPL exclude both auxiliary terms.

For M6 use the successful, zero-based optimizer-update index `u`:

```text
alpha(u) = 0.01 - 0.009 * min(2*u/5000, 1)
alpha(0) = 0.01
alpha(1250) = 0.0055
alpha(2500) = alpha(4999) = 0.001
```

The first log row, completed step 1, uses `u=0`. Overflow retries, restarts, pilot stops, and new attempt directories must not reset or advance the schedule incorrectly. M4 removes balancing only; it still uses the same z-loss.

### Endpoint and selection policy

Preserve both endpoint and selected-checkpoint measurements. **The primary H1–H3 comparison is the fixed 5,000-update endpoint.** Development endpoint results support analysis during implementation; the frozen final-test endpoint comparison assesses generalization. This directly tests the schedule after its late phase. Record best-development CE and its selected step separately, retaining the milestone's selection convention as a secondary result.

Before B5 evaluates test, freeze the complete list of endpoint and best-development checkpoints for every included run. Evaluate both roles on test; when they identify the same model state, one inference result may serve both roles with explicit aliases. Detect this using a canonical digest of named model tensors, shapes, dtypes, and values; checkpoint-file hashes can differ because best/last payloads differ. Retain both file hashes for provenance. Never choose a checkpoint, seed, configuration, or decoding setting using test performance. Do not take the better of endpoint-test and selected-test CE as the reported policy.

Freeze the active matrix, objectives, selection rules, and analysis policy in Part A. B5 adds actual checkpoint identities after the runs finish; it does not reopen those scientific decisions.

Test evaluation is one predeclared batch of comparisons, not a restriction to one model. Retries for interrupted evaluation must preserve the checkpoint hashes and protocol. Integrity checks may read/hash test arrays before this freeze; training, smoke checks, and development analysis must not score real test targets.

### Run organization and strict guards

The current `experiment.run_to_step` retains seed, expert count, top-k, and architecture fields in its common protocol. Use **separate strict groups**, rather than putting all 18 cells in one directory and deleting mismatches:

```text
runs/final/final_v1/
  core_seed0/{D1,M1,M4,M5,M6}/attempt_.../
  core_seed1/{D1,M1,M4,M5,M6}/attempt_.../
  core_seed2/{D1,M1,M4,M5,M6}/attempt_.../
  experts8_seed0/M2/attempt_.../
  top2_seed0/M3/attempt_.../
  dense2_seed0/D2/attempt_.../
```

Each group retains `protocol.json`; each model retains its frozen configuration and all parent attempts. Cross-group comparisons must validate the matrix's intentional differences explicitly. Allow only declared model/regularizer changes for that comparison; require equal seed, data, horizon, optimizer, batch, numerical setup, and evaluation opportunities. D2's declared width change is permitted only for its specified control comparisons. Verify the forward-FLOP match separately.

**Finish all changes to `src/moe_transformer/*.py` needed by either block before A's training freeze.** `source_identity` hashes every Python file in that package, including analysis-related modules. Put B's new analysis, qualitative, and profiling tools in `scripts/` so they do not change the frozen training identity. Snapshot and hash those scripts too for their own outputs. If a real bug requires a package change later, William owns the fix, records a new implementation/protocol version, and regenerates affected evidence; no return dependency on Karan and no guard bypass. Do not resume old training under corrected source. Restart affected training cells when training behavior changed, or use the unchanged pinned source for unaffected continuations. An evaluation-only correction still requires consistent reevaluation and explicit provenance.

### Required paths and records

These are **implementation deliverables**, not files that already exist. Keep the current raw run filenames (`config.yaml`, `environment.json`, `code_identity.json`, `source/`, `train.jsonl`, `evaluations.json`, `results.json`, `best.pt`, `last.pt`). Add a small, explicit layer around them:

| Path | Purpose |
| --- | --- |
| `configs/final/study.yaml` | All 18 cells, owner, group, variant settings, required comparisons, and budget |
| `configs/final/{d1,d2,m1,m2,m3,m4,m5,m6}.yaml` | Human-readable base configurations; no reliance on inherited milestone output paths |
| `artifacts/final/protocol.json` | Frozen settings, checkpoint/evaluation policy, matrix, code/data identities, amendments |
| `artifacts/final/resolved_configs/` | Exact generated seed-specific configurations used by the runner |
| `artifacts/final/run_registry.json` | One logical row per model/seed, attempt lineage, paths, status, hashes, completion and selection metadata |
| `artifacts/final/validation/` | Preflight, tests, data audit, model-cost audit, comparison audit, and acceptance records |
| `artifacts/final/person1/` | Initial collected results, workload estimate, and handoff completion record |
| `artifacts/final/evidence/` | Unrounded per-run/aggregate tables, paired comparisons, routing, profiling, qualitative outputs, figures and manifests |
| `artifacts/final/evaluation_freeze.json` | B5's exact test checkpoint list, hashes, roles, split, and frozen analysis policy |
| `docs/final_protocol.md` | Operational explanation of the choices and any amendments |
| `docs/final_handoff.md` | Exact takeover commands, completed work, remaining queue, known issues, and artifact index |
| `handoff/final_person1_files.zip` | Part A's ignored data and complete final run folders, sent separately with the GitHub checkout; checksum inventory is `handoff/final_person1_files.json` |
| `output/final_project_complete.zip` | Complete final project archive generated at the end of Part B |

The registry must distinguish missing, running, resumable, failed, partial, and complete cells. A queued or smoke-tested cell is not complete. Record full resolved config, source/config/data/tokenizer hashes, environment, successful updates, exposures, best/endpoint steps, pure CE/PPL, target count, per-layer routing counts, and all checkpoint/attempt locations. Store checkpoint and parent references relative to the project when exporting; retain original absolute provenance as an additional field when useful.

Collection must merge resumed raw logs by successful update, reject gaps/conflicting duplicates, and preserve parent provenance. Cumulative training time already includes parents; do not add it again. Throughput is session-specific; memory for a multi-attempt run is the maximum across segments. Keep training-update time, end-to-end elapsed time, and profiling time as separate quantities.

## 4 Part A Karan establishes the final study

Complete A1–A7 in order in the same working copy. A is done when William can start B1 without implementing a missing shared prerequisite or making an unresolved experimental choice.

### A1 Accept the existing project and freeze the study specification

- [ ] Inspect Git status and preserve existing uncommitted work. Leave milestone evidence, source snapshots, archived ZIPs, and original run directories unchanged.
- [ ] Validate the frozen tokenizer/arrays/story disjointness using `validate_processed_data`. Confirm local checkpoint files against `local_checkpoint_manifest.json`; load representative dense and MoE checkpoints on CPU without scoring test.
- [ ] Record exact stored tokens, evaluated targets, unused tails, story counts, source/license/revision, tokenizer hash, normalization, deduplication, selection order, and packing behavior in `artifacts/final/validation/data_audit.json`.
- [ ] Create the eight base configurations and `study.yaml`, specifying the complete matrix, owner, groups, seed generation, run roots, endpoint/selection rules, and H1–H3 comparisons above.
- [ ] Write `docs/final_protocol.md` and the initial machine-readable protocol. Keep test unopened for model evaluation. Record fresh/reused milestone cell decisions explicitly.

**Acceptance:** no scientific setting or run ownership is left implicit. The final data remains identical to the inherited data, and the original milestone pair remains reproducible.

### A2 Implement the missing compute control and final evaluation interface

Modify the existing `config.py`, `model.py`, `runtime.py`, and `evaluate.py`; retain default behavior and old checkpoint compatibility.

- [ ] Add a validated per-layer dense-FFN-width option, such as `dense_ffn_widths`, defaulting to the current scalar `d_ff` in all blocks. Require a positive width per block when supplied. D2 uses `[768,1536,768,1536]`; do not widen all four blocks or change attention width.
- [ ] Instantiate the widths in the actual dense FFNs and include them in config serialization and resume identity. MoE experts remain width 768; reject ambiguous combinations that inadvertently change them.
- [ ] Update `forward_flops` to sum actual dense widths and selected expert widths, including router projections and the vocabulary head. Preserve the documented exclusions: backward, dispatch/indexing, scalar activations/norms/softmax, and embedding lookup.
- [ ] Assert the current D1/M1 costs remain 5,505,024 / 5,508,096 forward matmul FLOPs/token. D2 should be 6,684,672; M3 should be 6,687,744. Verify these against the instantiated architectures and enforce the 5% pair tolerance. Measure stored parameters for every variant.
- [ ] Add `--split dev|test` to the evaluation CLI, with default `dev`. Require `--freeze-manifest` for real test evaluation, validating the split, data identity, checkpoint hash, and allowed checkpoint role. Reject missing test data; never fall back to dev.
- [ ] Add complete evaluation provenance: split, target count, checkpoint SHA-256, model/seed, completed and selected step, code identity, evaluation-tool identity, device, precision, and data identity. Preserve token-weighted pure CE and `PPL=exp(CE)` with dropout off.
- [ ] Support both full training checkpoints and evaluation-only best checkpoints. Keep `last.pt` as the only training-resume source.

**Acceptance:** default dense/MoE regression checks pass; D2 is a real, reproducible architecture; split-selection tests use synthetic sentinel data and cannot accidentally consume real test results.

### A3 Build a usable final experiment runner and collection layer

Implement `scripts/run_final_study.py` and `scripts/collect_final_results.py`, reusing `run_to_step` and the existing training/evaluation functions.

- [ ] Generate deterministic seed-specific configs and stable model/seed IDs from `study.yaml`. Validate every matrix cell and comparison before launch; reject directory collisions and unrecognized changes.
- [ ] Support `--owner person1|person2`, `--stage pilot|complete`, `--device`, `--dry-run`, `--status`, and optional `--only MODEL_seedN`. Dry-run/status must not train or evaluate test.
- [ ] A pilot targets absolute step 200; complete targets 5,000 while retaining the original 5,000-step horizon. An existing pilot resumes via `last.pt` in a fresh attempt directory. A completed cell is skipped after validation.
- [ ] Use strict per-seed/per-architecture groups from Section 3. Reject data, source, hardware, numeric-library, or config drift before starting another attempt. Keep the existing model-ID/frozen-config checks.
- [ ] Collect a registry and per-run CSV/JSON for all variants, including M5 and D2. Existing `evidence.model_id` labels every dense model D1 and does not give M5 its own ID; correct final labeling explicitly. Preserve historical export behavior or route the new final export through the new scripts.
- [ ] Collect endpoint and best-development metrics separately, routing histories, complete timing scope, costs, hashes, and parent logs. Exclude step 0 from selection and report partial status honestly.
- [ ] Emit a comparison audit for H1, H2, H3, M1/M2, M1/M3, and D2/M3, naming intentional differences and rejecting unintended ones. Do not use the old dense-versus-MoE exporter alone as an audit of balancing comparisons.
- [ ] Produce a first development learning curve, alpha trace, routing trajectory, and per-run results table from collected real outputs. Generalize plotting where necessary before the package freeze.

**Acceptance:** repeated commands resume/skip safely; mismatched protocols fail; a synthetic interrupted run can be collected from multiple attempts without duplicated updates or cumulative time.

### A4 Validate and freeze the implementation

Extend the existing test suite where the new behavior creates a meaningful correctness risk:

| Area | Required checks |
| --- | --- |
| Architecture | Default model/state compatibility, D2 layer shapes, invalid widths, config round trip, actual parameters and FLOPs |
| Routing | Existing top-1/top-2 oracle, causality, empty-expert handling, CE-to-router gradients, FP32 routing under autocast; exercise 8 experts too |
| Objectives | M4 zero balancing with nonzero z-loss; M5 fixed 0.001; M6 boundary/interior coefficients and total-loss accounting |
| Continuation | Existing uninterrupted/resumed equivalence and overflow retry; final wrapper's idempotence, immutable horizon, and source/data/environment rejection |
| Evaluation | Dev/test sentinel split selection, missing-test failure, freeze-manifest mismatch failure, uneven-batch token weighting, no test fallback |
| Collection | Correct model IDs, seed pairing, endpoint versus selected metrics, partial/missing cells, duplicate/conflicting logs, and relative lineage |

- [ ] Run the full CPU suite locally; record the CUDA-only skip rather than claiming CUDA coverage.
- [ ] On the target Colab GPU run the full suite including CUDA FP16 and short real-data dense/MoE/M6 checks using training/development data only.
- [ ] Freeze package source, resolved configs, dependencies/environment, and protocol before retained experimental pilots/full training. If pilot debugging changes hashed source, regenerate affected pilots under the final implementation before continuing. Save source files as well as hashes; a Git commit does not capture uncommitted edits.
- [ ] Create `notebooks/Final_Colab.ipynb` using the existing reliable setup/upload/checksum/persistence flow. Expose owner and stage selection; real test scoring remains a separate B5 action.

**Acceptance:** the notebook and CLI operate on the same frozen source and settings. No planned Part B feature requires another change to the training package.

### A5 Pilot the study and record an actual resource budget

- [ ] Run D1/M1/M4/M5/M6 seed-0 pilots to 200 with the frozen 5,000 horizon. Continue from those exact pilots, rather than launching disposable full-horizon variants with different evaluation opportunities.
- [ ] Record update throughput, peak allocated memory, FP16 retries, end-to-end pilot time, full-dev evaluation/checkpoint cost, and remaining-runtime estimate. Use the old 125/247-second D1/M1 training-update totals only as historical context; they exclude important overhead.
- [ ] Check all core losses and routing counts for finiteness/conservation. Inspect near-zero expert use over whole development intervals. A collapsed but finite M4 is an experimental outcome, not a reason to silently retune only M4.
- [ ] Estimate the entire remaining matrix including evaluations, checkpoint writes, profiling, downloads, validation, and a recovery margin of at least 25% of projected runtime. Report resource concerns for manual review without changing scope or budgets. Do not extrapolate GPU wall-clock solely from analytical FLOPs.
- [ ] Inspect D2/M2/M3 construction and a short training-data forward/backward memory check now. Leave their staged full experimental pilots/runs to B; label these checks as implementation checks.

**Acceptance:** save `artifacts/final/person1/resource_plan.json` with measured assumptions, remaining costs, and full-scope status. If the default matrix appears infeasible, document the concern; any reduction requires an explicit human decision recorded under Section 7 before later results influence it.

### A6 Finish the first experimental block

Complete these cells, preferably in this order, saving each run locally after GPU execution:

1. D1 seed 0 and M1 seed 0, using the validated inheritance decision or fresh final pilots.
2. M4, M5, and M6 seed 0, completing the first full balancing comparison.
3. D1/M1 seed 1, then D1/M1 seed 2, establishing the replicated dense/reference comparison.

- [ ] Every fresh cell goes through the same 200-step stage and 5,000-step completion. Preserve all attempt parents and initial/pilot/evaluation records.
- [ ] Reevaluate selected and endpoint checkpoints on **dev**, using recorded precision/device. Record tolerance and investigate mismatches instead of overwriting saved values.
- [ ] Collect complete logs and generate the preliminary H1 paired table plus explicitly single-seed H2/H3 results. Include equal-budget curves, alpha, per-layer utilization, and cost columns.
- [ ] Record observations and open questions in `artifacts/final/person1/findings.md`, linking every numerical claim to a generated result. State when a hypothesis is unsupported; do not invent a success claim to justify the next block.

**Acceptance:** nine complete run cells, traceable checkpoints and dev results, a working collection pipeline, and all nine remaining cells already configured. No final-test inference has occurred.

### A7 Deliver and verify the sequential handoff

Use GitHub for this roadmap, `artifacts/final/`, final docs/configs/scripts/notebook and the working source. Prepare `handoff/final_person1_files.zip` with `scripts/build_bundle.py --files-only --require-data --include-run runs/final/final_v1`: only ignored frozen data/tokenizer and final run groups with all parent attempts go in the partner ZIP. The regular full-bundle mode remains available for Colab setup and the final project archive. Keep historical source/evidence unchanged. Preserve hashed evidence bytes through `.gitattributes`; arrays/checkpoints and generated ZIPs remain ignored by Git.

- [ ] Write `docs/final_handoff.md`: frozen identity, nine completed cells, nine remaining cells, exact commands, run cost, expected outputs, known issues, and recovery steps. Include the complete matrix and any amendment.
- [ ] Prepare the GitHub checkout plus one files-only ZIP in `handoff/`. Together they must contain everything William needs without Karan's Drive permissions or original absolute paths. Use the existing `DeepLearningProject/` ZIP root and checksum manifest; do not duplicate repository README/docs/working source in this transfer ZIP.
- [ ] Include necessary milestone checkpoints only if referenced as reused evidence; include every final-study best/last checkpoint and all resume parents required by the registry. Do not rely on `git push` to transfer ignored data/runs.
- [ ] Copy/clone the Git-visible repository into a new directory inside the workspace and restore the files-only ZIP with `scripts/restore_final_handoff.py`. Verify hashes, validate processed data, load one final dense and one final MoE checkpoint, perform a small dev check, run status/dry-run, and regenerate a representative table. Ensure paths resolve from that restored root.
- [ ] Save `artifacts/final/validation/person1_acceptance.json` and `artifacts/final/person1/completion.json`. State precisely whether implementation and experimental acceptance each passed.

**Part A ends here.** Commit/push the repository and send the ZIP once. William restores it into the GitHub checkout and continues there; Karan has no remaining implementation obligation in Part B. Do not begin William's experiments or invent completed GPU work when no GPU is available.

## 5 Part B William completes the experiments and project evidence

William owns this entire block after takeover, including routine fixes and any necessary reruns. New analysis tools belong in `scripts/`; their execution metadata must identify the frozen training package and their own source versions.

### B1 Accept the handoff and finish the balancing repetitions

- [ ] Clone/pull the completed Part A commit and restore `handoff/final_person1_files.zip` using the handoff guide. Verify the archive manifest, data identity, nine complete cells, source/environment compatibility, local checkpoint loading, and status/dry-run from that checkout. Read the source and A's findings, not just the output table.
- [ ] Continue with the same code, data, library versions, precision, batch settings, and target GPU class. A hardware mismatch requires a documented new matched protocol or reacquiring the matching runtime; do not suppress the error.
- [ ] Run M4/M5/M6 for seed 1, then seed 2, with 200-step pilots and 5,000-step completions. Save all six cells and parents locally.
- [ ] Recollect the five core variants at all three seeds. Investigate failed/inconsistent results. Preserve unstable/no-balance behavior as evidence; any method change must be a named additional variant, not a replacement under the same ID.

**Acceptance:** 15 complete core cells support paired H1–H3 analysis, or the explicit Section 7 fallback records exactly which evidence is missing.

### B2 Run the architecture experiments

- [ ] Train D2, M2, and M3 at seed 0 using the staged protocol and exact A-defined architectures.
- [ ] Recheck instantiated parameters, analytical costs, batch/precision, exposure counts, checkpoint opportunities, and memory feasibility before interpreting results.
- [ ] Compare M2/M1 for expert count, M3/M1 for changing top-k, and M3/D2 for its dense active-compute control. Keep each comparison's intentional differences in the audit.
- [ ] Label all three as exploratory single-seed results. A gain against D1 alone is insufficient to claim a top-2 compute advantage.

**Acceptance:** the planned 18 cells are complete, and all architecture claims have a valid declared comparator. If M3 cannot run, do not substitute an unmatched microbatch/numerical protocol into the primary table.

### B3 Implement the final statistical and routing analysis

Implement `scripts/analyze_final_results.py` over A's registry/collector, with small fixture-based tests for aggregation and comparison rules.

- [ ] Generate an unrounded per-run table containing endpoint and best-dev CE/PPL, selected step, exposures, cost, status, identities, and target counts. Keep one row per actual model/seed/role/split.
- [ ] For core variants, report mean and **sample standard deviation across three seeds**, plus every seed's result. Pair seeds for M1−D1, M1−M4, M6−M1, and M6−M5. Validate coverage against the explicitly activated matrix; reject unexpected missing/duplicate seeds. Under a recorded fallback, pair only matching-seed intersections, state their size, and do not compute sample SD for a single paired seed.
- [ ] Define negative CE difference as improvement for the first named model. Compute PPL from each run's CE, then report mean/sample SD of those PPL values; do not label `exp(mean CE)` as mean PPL. Preserve per-seed relative changes when reporting percentages.
- [ ] Plot dev CE against target-token exposures with all seeds or mean/spread on the common grid. Add CE against accumulated **estimated forward matmul work** (`exposures × forward FLOPs/token`), clearly labeling that proxy's exclusions.
- [ ] Produce per-layer expert-share trajectories, normalized assignment entropy, maximum share, and inactive-expert counts for M1/M4/M5/M6. Sum counts before normalization; fractions are `counts/(k*N)` and entropy is `-sum(f*log(f))/log(E)`.
- [ ] Operationalize persistent neglect as the same expert receiving zero assignments in at least two consecutive full recorded dev evaluations; also show shares/max-share so severe low use is not hidden by this definition. Use trained evaluations, not one microbatch or initialization, for these conclusions.
- [ ] Show early, midpoint, and endpoint routing, with M6's alpha trace aligned to the actual update convention. Do not interpret balanced aggregate usage as evidence of semantic specialization.
- [ ] Write `hypotheses.json` and `findings.md`, separating quality, routing, and cost outcomes. With three seeds, emphasize effect sizes, seed differences, and spread; avoid strong significance claims or treating batches/checkpoints as independent repetitions.

**Acceptance:** conclusions can be reconstructed from machine-readable data. Endpoint and dev-selected results, split labels, single-seed ablations, and uncertainty are unambiguous.

### B4 Implement practical cost and qualitative error analysis

Implement `scripts/profile_final_models.py` and `scripts/final_qualitative.py` without editing frozen training source.

**Cost analysis**

- [ ] Compare at least D1/M1 and D2/M3; include M2/M1 if time permits. Use the same GPU, precision, context 128, microbatch 16, accumulation 2, and full optimizer-update scope.
- [ ] Use independent in-memory benchmark copies of saved models/optimizer state. Do not modify experiment checkpoints. Fix LR/alpha to their last valid training-update values (`u=4999`) during copied updates, recording this benchmark convention rather than extending the real schedule past its horizon. Warm up 20 updates, time 100 successful updates per block, repeat three blocks, record overflow retries, synchronize correctly, and save raw timings plus summaries. If memory requires a smaller common shape, report it as a separate benchmark protocol for every compared model.
- [ ] Report target tokens/s, update latency, peak allocated CUDA memory including optimizer state, and the exact excluded costs. Record end-to-end run time separately, including evaluation/checkpointing where measured. Do not call allocated memory total GPU usage.
- [ ] Capture a short separate PyTorch profiler trace for D1/M1. Inspect expert FFN operations, routing/indexing, launches, and CPU/GPU activity. Profiler-instrumented timings do not replace clean throughput measurements; avoid double-counting overlapping events when attributing overhead.
- [ ] Preserve the distinction between total stored parameters, estimated active expert work, analytical whole-model forward FLOPs, and measured runtime. A measured slowdown is valid even when the arithmetic estimate is matched. Report observations without asserting an unisolated cause.

**Qualitative and error analysis**

- [ ] Commit six fixed prompts to `configs/final/qualitative_prompts.json` before comparing generated outputs. Use authored story starts or predetermined development prefixes, never test examples selected after scoring.
- [ ] Compare seed-0 D1/M1/M4/M5/M6 using dev-selected checkpoints and the same tokenizer/settings. Use greedy decoding, at most 64 new tokens, EOS stopping, and a documented rolling 128-token context/position convention. Save all outputs, prompt IDs, checkpoint hashes, and decoding settings.
- [ ] Analyze a deterministic set of at least 16 development windows chosen by a fixed rule independent of model scores. Save target text/token IDs, per-window CE, and representative prediction errors. If also inspecting the worst windows, use the same disclosed ranking rule for every model and keep this separate from the fixed sample.
- [ ] Include at least one clear success and one failure illustration, where present: repetition, local grammar, names/entities, incoherence, or boundary/context effects. Retain the full machine-readable sample pool so selected report examples are traceable.
- [ ] Write a brief technical interpretation of observed errors and feasible fixes. This is evidence annotation for both writers, not an assigned report section. Do not claim qualitative fluency scores or semantic expert roles from these small examples.

**Acceptance:** `profiling.csv`/JSON, raw benchmark data and profiler traces, `qualitative.json`, and an error-analysis table are saved with reproducible commands and provenance.

### B5 Freeze and execute the final test evaluation

- [ ] Finish model/configuration decisions and pre-test development analysis. Freeze `evaluation_freeze.json` with protocol version, completed run IDs, endpoint/best-dev checkpoint paths and hashes, selected steps, target split/count, precision, comparisons, and the checkpoint roles from Section 3.
- [ ] Implement `scripts/run_final_evaluation.py` to validate this manifest and call the guarded evaluator for every declared checkpoint role. Support resume/skip of already verified evaluation records without changing the frozen list. Attach the resulting evaluation paths, hashes, roles, and split labels to the registry so the analysis/export commands can discover them.
- [ ] Evaluate the real final-test partition using only the frozen checkpoints. Record pure token-weighted CE, PPL, target count, routing counts/metrics, and full evaluation provenance. Do not perform new training or change method choices in response to these scores.
- [ ] Regenerate endpoint and selected-checkpoint test tables, paired seed summaries, and the H1–H3 assessment. Show development and test results separately and describe a disagreement as a result rather than tuning it away.
- [ ] If a technical evaluation bug is discovered, preserve the failed result, fix it under a documented evaluation revision, and rerun the affected declared evaluations consistently. Do not silently revise the checkpoint selection rule.

**Acceptance:** every final claim identifies its split and checkpoint policy. All core comparisons have the declared seed coverage; omitted or failed cells remain explicitly visible.

### B6 Produce and validate the complete project evidence packet

Implement `scripts/validate_final_packet.py` and `scripts/export_final_evidence.py`. The exporter assembles a versioned final release from the registry and preserved analysis outputs; its manifest identifies all source records and generation commands. Generate static publication-quality plots with the existing plotting stack, saving PDF and PNG plus source data. Do not fabricate results to fill a missing panel.

| Required output under `artifacts/final/evidence/release_v1/` | What it must establish |
| --- | --- |
| `results.csv`, `aggregate_results.csv`, `paired_comparisons.csv`, `comparisons.json` | Exact per-run results, seed spread, allowed differences, budgets, and comparison validity |
| `test_results.csv`, `hypotheses.json`, `findings.md` | Final split-specific outcomes for H1–H3, supported/unsupported parts, limitations, and observed failures |
| `routing_metrics.json` and routing figures | Counts, shares, entropy, maximum share, inactive experts, and change over training by layer |
| `profiling.csv`, raw timing records, trace files | Measured practical costs and the scope of overhead evidence |
| `qualitative.json` and `error_analysis.csv` | Fixed-prompt examples and traceable errors/successes with plausible fixes |
| Architecture and teaser figures | Dense/MoE blocks, token-choice gate, training objective, and a concise quality/cost summary grounded in results |
| Learning and balancing figures | Dev CE versus exposures/forward-work proxy, alpha schedule, core comparisons with seed variability |
| Main and ablation tables | D1/M1/M4/M5/M6 multi-seed results; separate D2/M2/M3 exploratory comparisons and appropriate costs |
| `reproducibility.json`, `data_summary.json`, `contributions.json` | Actual framework/hardware/settings, preprocessing/splits/biases, and each member's technical work with evidence paths |
| `artifact_manifest.json` and validation result | Checksum coverage and a reproducible link from each exported number/figure to its inputs |

- [ ] Ensure model labels, axes, units, uncertainty definitions, evaluated target counts, checkpoint policy, and captions agree across outputs. Keep unrounded source numbers beside rounded presentation tables.
- [ ] Include a dataset description addressing English synthetic children's stories, source-order subset bias, narrow domain/scale, finite context, exact deduplication limits, train-only tokenizer fitting, no augmentation, and EOS packing. For language modeling, describe the vocabulary as the label space and token-frequency distribution rather than inventing balanced classes.
- [ ] Generate a brief source/positioning note connecting the six existing bibliography entries to the backbone, sparse routing/balancing, stability, alternative routing, and TinyStories setting. This supports the guide's three related-work lines; implementing expert-choice or adding a new SOTA reproduction is unnecessary. Any new literature claim must be checked against its primary source when written.
- [ ] Record technical contributions for both members from completed tasks/commits/artifacts. Include actual analysis and implementation; do not fill contribution rows with administrative work.
- [ ] Run full appropriate tests and the final evidence validator. The validator must reject missing required core runs without an amendment, duplicate seeds, incomplete budgets presented as complete, untraceable checkpoints, invalid pairing, test/dev substitution, and missing artifacts.
- [ ] Build `output/final_project_complete.zip` with source/configs/scripts/notebooks/docs, frozen data/tokenizer, all necessary best/last checkpoints and parent logs, final evidence, and manifests. Extract and validate it from a fresh directory; regenerate representative final tables/figures and reevaluate a small dev sample. Confirm continued work does not require shared Drive access.
- [ ] Update README and `docs/final_handoff.md` with final project status, exact regeneration commands, limitations, and remaining report-only tasks. Save `artifacts/final/validation/final_acceptance.json`.

**Part B ends when the project is complete and the evidence packet passes validation.** Both authors can then split the report without needing another experiment, reconstructing lost logs, or guessing which numbers to cite. Do not claim the report itself has been written or submitted.

## 6 Interfaces for independent implementation conversations

The following commands are **target interfaces to implement in A3/A7 and B3–B6**. They are not all available in the starting checkout. Keep these exact interfaces, or update this roadmap and the handoff together if an equivalent interface is necessary. Commands use the local Windows environment; in Colab use the active Python executable.

```powershell
# A supplies these commands before handoff.
.\.venv\Scripts\python.exe scripts/run_final_study.py --plan configs/final/study.yaml --owner person1 --dry-run
.\.venv\Scripts\python.exe scripts/run_final_study.py --plan configs/final/study.yaml --owner person1 --stage pilot --device cuda
.\.venv\Scripts\python.exe scripts/run_final_study.py --plan configs/final/study.yaml --owner person1 --stage complete --device cuda
.\.venv\Scripts\python.exe scripts/collect_final_results.py --plan configs/final/study.yaml --output artifacts/final/person1/collected
.\.venv\Scripts\python.exe scripts/run_final_study.py --plan configs/final/study.yaml --status
.\.venv\Scripts\python.exe scripts/build_bundle.py --files-only --require-data --include-run runs/final/final_v1 --output handoff/final_person1_files.zip

# B continues in the transferred working copy.
.\.venv\Scripts\python.exe scripts/run_final_study.py --plan configs/final/study.yaml --owner person2 --stage pilot --device cuda
.\.venv\Scripts\python.exe scripts/run_final_study.py --plan configs/final/study.yaml --owner person2 --stage complete --device cuda
.\.venv\Scripts\python.exe scripts/collect_final_results.py --plan configs/final/study.yaml --output artifacts/final/evidence/dev_collection
.\.venv\Scripts\python.exe scripts/analyze_final_results.py --registry artifacts/final/run_registry.json --split dev --output artifacts/final/evidence/dev_analysis
.\.venv\Scripts\python.exe scripts/profile_final_models.py --plan configs/final/study.yaml --device cuda --output artifacts/final/evidence/profiling
.\.venv\Scripts\python.exe scripts/final_qualitative.py --registry artifacts/final/run_registry.json --prompts configs/final/qualitative_prompts.json --device cuda --output artifacts/final/evidence/qualitative
.\.venv\Scripts\python.exe scripts/run_final_evaluation.py --freeze artifacts/final/evaluation_freeze.json --device cuda --output artifacts/final/evidence/test
.\.venv\Scripts\python.exe scripts/analyze_final_results.py --registry artifacts/final/run_registry.json --split test --output artifacts/final/evidence/test_analysis
.\.venv\Scripts\python.exe scripts/export_final_evidence.py --registry artifacts/final/run_registry.json --output artifacts/final/evidence/release_v1
.\.venv\Scripts\python.exe scripts/validate_final_packet.py --root . --stage complete
.\.venv\Scripts\python.exe scripts/build_bundle.py --require-data --include-run runs/final/final_v1 --output output/final_project_complete.zip
```

Collectors/analysis exports must protect existing evidence: use new versioned output directories or validate and return identical completed exports, rather than silently overwriting a packet. Record the actual final commands and paths in the handoff, including manifest creation and ZIP inclusion arguments. Local CPU checks can replace `cuda` with `cpu` and FP32 where appropriate, but those checks do not count as the CUDA experiments or timing evidence.

### Prompt for Karan's implementation conversation

> Read MoE_Final_Roadmap.md and its source documents. Implement Part A only, in order, preserving existing work and milestone evidence. Complete A1–A7, including the nine assigned final-study cells when the GPU workflow is available, tests, Colab notebook, collection outputs, and the GitHub handoff with a separate files-only ZIP. Do not implement William's Part B or write the report. If this environment cannot execute CUDA runs, finish the implementation and prepare exact GPU commands, but mark experimental acceptance pending and list the remaining cells. Never manufacture completed experiments or use the real test split for development.

### Prompt for William's implementation conversation

> Read MoE_Final_Roadmap.md and docs/final_handoff.md in the GitHub checkout. Restore the supplied handoff/final_person1_files.zip with scripts/restore_final_handoff.py and verify Part A before continuing. Implement Part B only: finish the remaining nine cells, statistical/routing/architecture/cost/qualitative analysis, the frozen test evaluation, all final figures/tables, and the validated final project archive. Prepare one Colab upload bundle from this restored checkout when needed. Preserve frozen training identity and original evidence. Own necessary fixes and reruns without depending on further implementation by Karan. Do not write or submit the report; leave both authors a complete evidence packet and exact regeneration commands. Report any incomplete experiments honestly.

## 7 Resource reductions and failure handling

The default completion target is the 18-cell matrix. The options below are for **manual decisions by Karan or William**, not automatic fallbacks. Dates, elapsed time, GPU availability, and runtime estimates must never trigger a scope change in code or in a future Codex conversation. A reduction requires an explicit human instruction, with the decision, reason, and exact included cells recorded in the protocol and registry. Without that instruction, preserve all 18 cells and keep incomplete work visible.

| Priority | Scope decision | Consequence |
| --- | --- | --- |
| First reduction | Omit M2 seed 0, then omit the D2/M3 seed-0 pair together | Retains the 15 replicated core cells and H1–H3; mark deferred architecture promises explicitly |
| Alternative 14-cell fallback | D1/M1/M6 seeds 0/1/2; M4/M5 seed 0; D2/M2/M3 seed 0 | Matches the proposal's original coverage, but H2 and the M6/M5 control comparison have only one paired seed; label those exploratory |
| Severe shortage | D1/M1/M4/M5/M6 seed 0, then add complete matched seed blocks as possible | A usable core analysis with clear replication limits; no three-seed claims or untested H3 claim |
| Unstable runs | Preserve logs/checkpoints, classify failure, diagnose losses/gradients/routing and retry only under a documented rule | Never drop a bad seed from averages without disclosing it |
| Changed hardware or code | Reacquire the frozen environment or version a new matched study and rerun affected comparisons | Do not relabel incompatible results as a controlled pair |
| No GPU in the implementation chat | Finish reversible code/tests/configs/notebook/export work and provide exact execution instructions | Implementation can pass; experimental handoff/project completion remains pending |

Prefer the 15 replicated core cells over a superficially larger table with weak controls. Keep at least the full M1/M4/M5/M6 balancing comparison before spending time on extra prompt sets or decorative plots. Never sacrifice source/data provenance, final-test discipline, error analysis, or a usable transfer archive merely to fill another ablation row.

## 8 Evidence coverage for the later shared report

This table is a completeness check on project outputs, **not an assignment of report sections**. The supplied guide requires an ICLR-format report with 6–8 main-text pages, abstract at most 300 words, and separate references/contributions. Essential evidence belongs in the eventual main report; an optional supplement is not guaranteed review.

| Later report requirement | Project work that supplies it |
| --- | --- |
| Research question, success criteria, headline metrics | Frozen comparisons and checkpoint policy; B3/B5 hypothesis outcomes and exact effect sizes |
| Teaser and architecture explanation | B6 architecture/quality-cost figures; A2 model and FLOP audit |
| Mathematical inputs/outputs, objectives, regularization, H1–H3 | A1/A2 protocol and current routing/loss implementation, with B3 outcome assessment |
| Reproducible model/training/evaluation details | Resolved configs, source/environment records, schedules, seed/exposure counts, split/selection policy |
| Data source, size, label space, balance, bias, preprocessing and augmentation | A1 data audit and B6 data summary, including evaluated-target denominators and packing limits |
| Strong justified baselines and ablations | D1, fixed M1, low-fixed M5; M4/M6 balancing study; D2/M2/M3 if retained |
| Quantitative plots, seed variability, qualitative examples, failures and fixes | B3–B6 tables/figures, fixed-prompt outputs, error examples, profiler evidence, failure records |
| Three related-work lines and explicit positioning | Existing six-paper bibliography and B6 source/positioning note; explain compact one-GPU scope and fixed-control schedule study |
| Limitations and concrete future work | Hypothesis findings, seed/domain/compute limits, gate convention, profiler limits, observed errors and feasible fixes |
| Technical contributions from both members | Completed Part A/Part B task and artifact records in `contributions.json` |

The project is ready for that writing phase when these outputs exist, all required results are traceable, every omission is explicit, and the final archive reproduces the evidence. A favorable schedule result is not required for completion; a fair, complete, and honestly analyzed experiment is.
