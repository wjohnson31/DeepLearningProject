# MoE Transformer: milestone work roadmap

Prepared October 30, 2026. Two consecutive implementation halves, followed by joint report writing.

**Execution order: Person 1 completes Days 1-2 and hands off a working dense-language-model pipeline. Person 2 completes Days 3-4 by adding MoE routing and producing the remaining milestone evidence. Both people then write and review the report together.** The plan does not require parallel development.

This roadmap follows the saved proposal and `MoE_Project_Roadmap.md`: TinyStories, a small decoder, dense versus MoE comparisons at similar forward FLOPs, and a gradually reduced balancing coefficient. It uses the original subword/BPE plan. No current repository or experiment logs were supplied, so check off existing work by its outputs and continue from the first unfinished task. Reconcile any changes in your actual submitted proposal or implementation during the initial setup task.

## 1. What must be ready for the milestone

The uploaded milestone instructions, particularly the detailed rubric, determine the required evidence. The following is the completion target for this roadmap.

| Item | Milestone target | Priority |
| --- | --- | --- |
| Data | Fixed TinyStories subset, tokenizer, development/test split assignments, cached training inputs, and actual counts | Required foundation |
| Dense baseline D1 | A trained checkpoint, development CE and perplexity, a learning curve, and recorded training cost | Required baseline result |
| Fixed-balancing MoE M1 | Integrated model with checked routing/losses; preferably a trained checkpoint and development results at the same budget as D1 | Main target for Person 2 |
| Proposed schedule M6 | Schedule implemented and exercised in the shared training loop; full comparative training is optional before the milestone | Method implementation evidence |
| Diagnostics | Expert-use visualization from a trained M1 run if available; otherwise clearly labeled implementation checks and measured pipeline status | Required evidence of method progress |
| Technical formulation | Architecture, inputs/outputs, loss, actual training settings, splits, metrics, and three testable hypotheses | Required for the 7643 rubric |
| Report | 4-5 main-text pages in the ICLR template, five specified sections, at least five research citations, and a teaser/draft figure | Required submission |
| Remaining project | Dated next steps covering the remaining comparisons, ablations, repetitions, risks, and final success criteria | Required submission |

**Protect the trained dense baseline first.** The instructions' general purpose section permits discussing implementation effort when results are unavailable, but the specific Experiments section and rubric require evaluated baseline results. The rubric permits implementation evidence in place of results for your proposed method. A working dense baseline plus substantial, documented MoE/schedule progress is therefore the fallback if MoE training runs late.

The detailed rubric asks for at least five citations even though the section overview says to aim for three. Retain the six relevant papers already in the proposal. Include H1-H3 to cover the rubric for teams containing a 7643 student.

### Deadline and working calendar

- Uploaded PDF: **November 4, 2026, 11:59 p.m. ET**.
- Public course page checked October 30: **November 6, 2026, 11:59 p.m.** for the milestone.
- Work toward **November 4 readiness** and confirm the actual submission deadline in Gradescope/latest course announcement. Do not depend on the later date until it is confirmed.
- The calendar below assumes Day 1 is October 30. If starting later, retain the sequence and shorten optional MoE experiments before cutting baseline evaluation or report preparation.

| Dates | Who works | Completion target |
| --- | --- | --- |
| Oct 30-31: Days 1-2 | Person 1 | Data, shared decoder/trainer, evaluated dense baseline, and complete handoff |
| Nov 1-2: Days 3-4 | Person 2 | MoE implementation, integration, M1 trial, diagnostics, and consolidated evidence |
| Nov 3 | Both | Write the complete report using the frozen evidence |
| Nov 4 | Both | Review technical claims and figures, check format, and submit by the applicable deadline |
| Nov 5-6, only if the extension is confirmed | As available | Extra validation or an optional schedule/control trial; finish submission checks |

As an initial planning allowance, reserve approximately 12-18 focused hours for each implementation half, plus GPU run time, and a separate joint writing/review block. These are workload estimates; existing code and measured throughput determine actual effort. Keep the halves comparable by transferring a complete baseline pipeline, not just preprocessing, and having the second person own MoE integration, validation, and the finished experiment evidence.

## 2. Freeze the common setup before building

Person 1 completes this short setup task at the start of Day 1 and records the decisions in one configuration file. Person 2 inherits it.

| Setting | Starting plan |
| --- | --- |
| Data | Original TinyStories; approximately 10M selected training subword tokens |
| Held-out data | Official validation stories divided into development and final-test subsets, approximately 200K tokens each |
| Tokenizer | Byte-level BPE, 4096 total vocabulary entries including special tokens; fitted on training text only |
| Decoder | 4 pre-normalized causal Transformer blocks; model width 192; 4 attention heads |
| Initialization | Train model weights from scratch, using the shared implementation |
| FFN | Linear(192, 768), GELU, Linear(768, 192) |
| Context | 128 input tokens, with one-position-shifted targets |
| Embeddings | Learned token/position embeddings; tied input-token/output weights |
| MoE placement | Replace FFNs in blocks 2 and 4; keep blocks 1 and 3 dense |
| M1 reference | 4 experts, top-1 routing, fixed balancing coefficient 0.01, router z-loss coefficient 0.001 |
| M6 proposed method | Same architecture; balancing coefficient declines from 0.01 to 0.001 during the first half of planned training |
| Hardware | One T4-class GPU; record the actual device |
| Main training length | Start from 5000 updates, or choose the shared 2500-update fallback using the dense pilot and available time |
| Effective batch | 32 sequences x 128 predictions = 4096 target-token exposures per update |
| Primary milestone seed | 0; retain other seeds for the final-project stage |

If a working project implementation already differs in tokenizer, width, weight tying, or context, record and agree on the actual configuration before continuing. Do not mix results across those settings as though only routing changed. Avoid rebuilding a correct existing backbone solely to match a suggested file layout.

### Small codebase and ownership

Use an equivalent existing structure if one already exists. These are functional boundaries, not a requirement to create many files.

| Component | Person 1 delivers | Person 2 adds |
| --- | --- | --- |
| Data preparation/loading | Selected stories, tokenizer, split metadata, cached tokens, batches | Uses unchanged artifacts |
| Decoder/model | Embeddings, causal attention, residuals, dense FFN, output head; replaceable FFN interface | MoE FFN at the agreed blocks |
| Training/evaluation | Shared optimizer, loss aggregation, schedules, checkpointing, CE/perplexity evaluation | MoE loss terms and schedule selection through the same trainer |
| Diagnostics/results | Dense logs, checkpoint, run settings, parameter count, throughput/memory measurements | MoE logs, expert-use summaries, comparison table, and finished figures |
| Handoff documentation | Exact working commands, outputs, assumptions, and any open issues | Updates the same documentation with final milestone status |

### Interface that makes the sequential handoff work

Agree on this contract in Person 1's code and write it in the handoff notes:

```python
# tokens: [batch, context]
# logits: [batch, context, vocabulary]
logits, auxiliary = model(tokens, collect_router_stats=False)

# auxiliary exposes scalar, differentiable routing losses when applicable:
# auxiliary["balance_loss"]
# auxiliary["router_z_loss"]
# auxiliary["routing_stats"]  # detached diagnostic counts, grouped by layer
```

For D1, return zero routing losses and empty routing statistics. For MoE, average the routing losses over the two MoE layers, not all four decoder blocks. The trainer computes next-token CE from logits/targets and adds routing losses only when applicable. Preserve autograd for the auxiliary losses; detach diagnostic values before logging.

An equivalent return structure is fine. The important handoff is that Person 2 can replace FFNs without rewriting the dataset, output head, optimizer, evaluator, or checkpoint logic.

## 3. First half: Person 1, Days 1-2

**Goal:** hand over a pipeline that trains and evaluates D1 on the real selected data, together with evidence the report can already use.

### A1. Establish the runnable project and record the configuration

- [ ] Reuse existing project code where it is already correct; identify what remains unfinished.
- [ ] Record Python/library versions, actual device, and the code version used for the baseline.
- [ ] Create the shared configuration containing the table above, optimizer settings, seed, output directory, and data/tokenizer locations.
- [ ] Keep model type, expert count, top-k, balancing policy, and z-loss weight configurable so Person 2 can add MoE without creating another trainer.
- [ ] Record any intentional difference from the proposal, with the reason.

**Done when:** the configuration and environment are recorded, the project imports/runs, and the FFN/model contract is clear.

### A2. Prepare the actual TinyStories experiment data

1. Obtain the original TinyStories release and record its revision/source files.
2. Select a deterministic training-story pool large enough for roughly 10M subword tokens. Record the selected story identifiers or hashes.
3. Remove exact duplicate stories and direct training/held-out overlaps. Divide official validation stories into separate development and final-test subsets before packing sequences.
4. Fit the 4096-entry byte-level BPE tokenizer on training text only, including special tokens in that vocabulary size. Freeze and save it.
5. Encode the splits, add end-of-story tokens, and cache each split separately. Record actual retained stories, token totals, duplicate/overlap removals, and split sizes.
6. Create batches from 129-token slices: first 128 tokens as inputs and last 128 as targets. Use consistent treatment of incomplete final windows.
7. Save the deterministic training-window order, or sufficient sampler seed/state to reproduce it, for D1 and later MoE runs.

**Outputs:** tokenizer, cached token files, split/selection metadata, actual-count summary, and a batch-loading function.

**Checks before moving on:** batches have the expected shapes and token-ID range; input/target shifting is correct; no story crosses split assignments; repeated loading with the recorded settings produces the same batches. The final-test partition is created now but is not evaluated for milestone tuning/results.

### A3. Finish the dense decoder with replaceable FFNs

- [ ] Implement/reuse the four-block causal decoder, pre-normalization, residual connections, dense FFNs, learned positions, tied token/output weights, and dropout.
- [ ] Make the FFN slot replaceable in blocks 2 and 4 without changing attention or the surrounding residual structure.
- [ ] Return logits and the agreed zero/empty auxiliary fields for dense mode.
- [ ] Count actual unique trainable parameters, avoiding double-counting tied weights.
- [ ] Keep the relevant architecture values in the shared configuration rather than scattering model-specific constants through the trainer.

**Meaningful checks:**

- Logit shape is `[B, 128, 4096]` and CE is finite on a real batch.
- With dropout disabled, changing a later input token does not change earlier-position logits.
- Several updates on a repeated tiny batch reduce CE and update model weights. This is a correctness check, not the main baseline experiment.
- The checkpoint can be saved and reloaded to reproduce evaluation predictions.

**Done when:** a real-data forward/backward pass and these checks work. Do not expand this into a large general testing framework.

### A4. Complete the one shared trainer and evaluator

Use the earlier plan's starting settings unless pilot evidence warrants a documented change:

| Training item | Initial value |
| --- | --- |
| Optimizer | AdamW, betas (0.9, 0.95), epsilon 1e-8 |
| Weight decay | 0.1; consistently exclude bias and normalization parameters |
| Learning rate | Peak 1e-3, warmup, cosine decay to 1e-4 |
| Warmup | About 4% of the chosen total updates: 200 for 5000, 100 for 2500 |
| Dropout | 0.1 with common placement across model types |
| Gradient clipping | Global norm 1.0 |
| Precision | FP16 mixed precision with gradient scaling on T4; routing computations will use float32 |
| Effective batch | 32 sequences; use microbatch 16 with two accumulation steps if needed |
| Evaluation | Fixed development set, e.g. every 500 updates and at the final update |
| Checkpoint selection | Lowest development CE from the completed evaluations |

Implementation tasks:

- [ ] Compute mean next-token CE consistently across valid predictions and scale accumulated gradients correctly.
- [ ] Evaluate CE by summing token NLL and dividing by the total number of valid target tokens. Compute perplexity as `exp(CE)` afterward.
- [ ] Keep training/evaluation modes separate and disable dropout during evaluation.
- [ ] Record update number, processed target-token exposures, CE, development CE/perplexity at evaluation points, elapsed training time, and learning rate.
- [ ] Leave fields for balancing loss, z-loss, alpha, and expert counts so Person 2 can add them without changing metric definitions.
- [ ] Save the actual configuration and data/tokenizer identity with each run.
- [ ] Save last and best-development checkpoints. For resumable runs, retain optimizer, scheduler, gradient-scaler state where used, RNG state, and data/sampler position.

Keep CE separate from total MoE training loss in the log schema. Later changes in alpha must not change what your prediction-quality columns mean.

### A5. Profile and train the required dense baseline

1. Run a roughly 200-update dense pilot after correctness checks. Measure complete-update training throughput and peak GPU memory, excluding initial warmup/compilation effects from the steady-state timing.
2. Estimate one run's training time as `target_tokens / measured_tokens_per_second`, then allow for evaluation/checkpoint overhead. Person 2 will measure MoE overhead separately.
3. Choose and save the main planned horizon: normally 5000 updates (20.48M exposures) or the 2500-update fallback (10.24M). Keep a fixed planned horizon for learning-rate and balancing schedules.
4. Train D1, seed 0, using the real fixed training subset. Save development evaluations throughout and the final/best checkpoints.
5. Produce a baseline results record containing actual parameter count, updates completed, processed token exposures, selected checkpoint step, development CE, development perplexity, throughput, peak GPU memory, and elapsed training time.
6. Save raw logs and a quick inspectable loss curve. Person 2 can produce the final report-quality comparison figure from those logs.

**Completion criterion:** the handoff contains a trained and evaluated baseline with a real learning trajectory. Random initialization, a repeated-batch correctness check, or a profiler-only run is not the intended baseline result.

If the full planned horizon cannot finish during this half, hand over the resumable run and an evaluated preliminary checkpoint with its actual exposure count. Keep the planned scheduler horizon unchanged. Person 2 can resume it or compare MoE at matching recorded checkpoints. Clearly distinguish a partial trial from a completed full-budget run.

### A6. Finish the handoff before stopping work

Person 1 writes a short `handoff.md` containing:

- [ ] Code version and actual environment/dependencies.
- [ ] Exact successful commands for preparing/loading data, training D1, evaluating a checkpoint, and resuming a run.
- [ ] Paths to tokenizer, cached splits, baseline configuration, logs, checkpoints, and the results record.
- [ ] Model/FFN interface and the exact locations Person 2 should edit to enable MoE.
- [ ] Chosen training horizon, evaluation cadence, batch/accumulation settings, and seed/data-order conventions.
- [ ] Completed correctness checks and actual baseline results.
- [ ] Differences from the proposal and any unresolved issues or partial run.
- [ ] Approximate GPU time already spent, so the remaining project budget is meaningful.

**Handoff acceptance:** Person 2 must be able to load the saved baseline, evaluate it to the recorded result within expected numerical tolerance, and run one training update using these instructions. That is the first task of the second half, rather than a parallel dependency during the first half.

## 4. Second half: Person 2, Days 3-4

**Goal:** build on the first half, integrate the reference MoE and schedule, and deliver the complete experiment evidence that both people will use to write the report.

### B1. Verify the handoff, then preserve the baseline

- [ ] Follow the exact baseline loading/evaluation command and reproduce the stored development result.
- [ ] Confirm data/tokenizer IDs, context, planned training horizon, seed, batch size, and precision settings.
- [ ] Check that D1's saved code/configuration remains recoverable before changing model code.
- [ ] Resume any unfinished required D1 training if needed; retain both the preliminary and completed results with clear labels.
- [ ] Keep one shared evaluator and training loop as MoE is added.

**Done when:** the baseline is reproducible, its evidence is safe, and the code extension points are understood.

### B2. Implement the MoE FFN and correct expert dispatch

For the milestone, prioritize four experts with top-1 routing. A generic top-k implementation can support top-2 now if straightforward, but its full training comparison belongs after the milestone.

1. Give each MoE block its own linear router from width `d` to `E` logits and its own independently initialized FFN experts of width `h`.
2. Compute the router logits/probabilities in float32 and choose top-k experts independently for each token.
3. Gather all tokens assigned to each expert, evaluate that expert only on its assigned tokens, then scatter/add weighted outputs back to the original positions.
4. Weight selected expert outputs by their original full-softmax router probabilities. Do not normalize the single selected probability to 1 in top-1 mode, which would remove its CE gradient through the gate.
5. Process every assignment. There is no capacity-based dropping or batch-level token competition in this implementation. Skip empty expert batches safely.
6. Replace only the FFNs in decoder blocks 2 and 4. Preserve the surrounding attention, normalization, residual structure, and prediction head.
7. Return differentiable loss terms through the inherited interface, and keep diagnostic counts detached.

This is a **Switch-inspired reference**, with the deliberately simpler dropless dispatch from the proposal. Describe that difference accurately in the report.

### B3. Add balancing, stability loss, and the proposed schedule

For each MoE layer with `N` valid tokens, `E` experts, and selected expert set `S_k(t)`, implement:

$$
p_{tj}=\operatorname{softmax}(r_t)_j,\qquad
f_j=\frac{1}{Nk}\sum_{t=1}^{N}\mathbf{1}[j\in S_k(t)],\qquad
P_j=\frac{1}{N}\sum_{t=1}^{N}p_{tj}.
$$

$$
L_{\mathrm{bal}}=E\sum_{j=1}^{E} f_jP_j,\qquad
L_z=\frac{1}{N}\sum_{t=1}^{N}\left(\log\sum_{j=1}^{E}e^{r_{tj}}\right)^2.
$$

Average the auxiliary losses across the two MoE layers. The total MoE training objective is:

$$
L=L_{\mathrm{CE}}+\alpha(s)L_{\mathrm{bal}}+0.001L_z.
$$

- [ ] M1 uses fixed `alpha = 0.01`.
- [ ] M6 uses `alpha(s) = 0.01 - 0.009 * min(2*s/T, 1)` with the recorded planned update horizon `T`.
- [ ] The alpha-zero control still retains the z-loss; it removes balancing, not every regularizer.
- [ ] Use stable log-sum-exp and float32 routing calculations.
- [ ] Preserve gradients through `P_j` and the gate weights; hard assignment counts are not differentiated.
- [ ] With gradient accumulation, calculate routing losses/statistics per microbatch consistently. Do not claim they were computed over the full accumulated batch unless actually aggregated that way.

**Checks that provide meaningful implementation evidence:**

- Dispatch returns the expected `[B, S, d]` shape, and every token receives exactly k expert assignments.
- Per-layer normalized assignment fractions sum to 1, including if top-2 is enabled.
- Forward/backward losses and gradients are finite; selected experts and router weights receive gradients. Check router CE gradients with auxiliary weights disabled to verify the gate implementation itself.
- Empty expert batches do not crash or silently drop other assignments.
- The integrated causal check still passes with dropout disabled.
- The schedule returns 0.01 at the start, 0.001 halfway through, and 0.001 at the end.
- A short real-data training check in M6 mode logs the expected alpha and applies the routing losses in the actual trainer. Label this as a smoke check if it is not a full experiment.

Save a concise record of these checks, shapes, and current module status. They can support the milestone's method-progress requirement if full M6 results are not available.

### B4. Add expert-use and compute instrumentation

- [ ] Log CE, balancing loss, z-loss, total loss, alpha, and token exposures separately.
- [ ] For each MoE layer, accumulate expert assignment counts over the fixed development evaluation interval.
- [ ] Convert summed counts to fractions using all evaluated assignments: `counts / (k * total_valid_tokens)`. Do not average unweighted batch fractions if batch token counts differ.
- [ ] Compute normalized load entropy `-sum(f_j * log(f_j)) / log(E)`, omitting zero terms, and maximum expert share.
- [ ] Record experts with no assignments over a substantial evaluation interval; avoid diagnosing collapse from one small batch.
- [ ] Capture statistics at several checkpoints if possible, so the report can show how routing changes during training.
- [ ] Profile full training updates and peak memory on the same device/precision/batch setup as D1. Avoid copying every diagnostic tensor to CPU in the timed update loop.
- [ ] Count actual stored parameters and estimate whole-model forward FLOPs using the convention in the revised overall roadmap.

**Outputs:** per-layer count records, an expert-utilization plot, parameter/compute measurements, and a cost comparison with D1. Histogram data from a trained model must be distinguished from untrained or synthetic implementation checks.

### B5. Run the milestone experiment queue in order

| Order | Run | Purpose | What must be saved |
| --- | --- | --- | --- |
| 1 | Finish/re-evaluate D1 if necessary | Secure the required baseline evidence | Checkpoint, actual settings/exposures, development CE/PPL, learning curve |
| 2 | M1 correctness checks and approximately 200-update profile | Verify MoE trains and estimate overhead | Check outcomes, losses, throughput, memory, parameter/FLOP estimates |
| 3 | M1, seed 0, under D1's recorded protocol | Reference sparse baseline and preliminary quality/cost comparison | Same metrics/checkpoints as D1 plus per-layer expert counts |
| 4, optional | M6, seed 0 | Initial result for the proposed schedule | Actual exposure count, alpha trace, CE/PPL, utilization |
| 5, optional | M4 or M5 | One initial fixed-balancing control | Matched-protocol metrics; label as exploratory |

The expected milestone result set is **D1 + M1 with seed 0**. The full eight-configuration matrix and repeated seeds belong to the final-project phase.

Use the same tokenizer, data order, context, effective batch, optimizer/LR schedule, precision, checkpoint-selection rule, and target exposure budget for the primary D1/M1 comparison. Include routing in the whole-model FLOP estimate and verify the paired forward costs are within the planned 5% tolerance; report the actual difference.

If M1 cannot reach D1's completed horizon before the evidence cutoff, show matched earlier checkpoints with the same planned scheduler horizon, or report each run's exposure count and describe M1 as an incomplete trial. For a matched-prefix comparison, use D1's result at that prefix or its best checkpoint within the same allowed prefix, not its best result from later training. Do not silently compare unequal budgets as a final efficiency win. Do not shorten only M1's planned scheduler horizon and label the result a controlled D1/M1 comparison.

If changing the common model size or planned horizon becomes essential after the handoff, record the revision and rerun the relevant dense control under that revised protocol before making a paired endpoint claim. Otherwise retain the original baseline and present the MoE work as preliminary implementation/progress evidence.

### B6. Consolidate the figures, tables, and implementation status

Create these report-ready assets from actual outputs:

1. **Teaser/draft architecture figure.** Show a token sequence, the shared four-block decoder, dense FFNs versus the router/experts in blocks 2 and 4, and next-token prediction. Mark proposed components as proposed if unfinished. This figure is explicitly required by the rubric.
2. **Baseline learning curve.** Development CE versus token exposures for D1; add M1 if available. Use recorded evaluation points. Include training CE if it helps interpret learning or overfitting.
3. **Results table.** D1 and M1, plus any optional method run. Include model ID, seed, stored parameters, exposures completed, development CE/PPL, estimated forward FLOPs/token, throughput, peak memory, and trial status. The prose can carry some setup columns if space is tight.
4. **Expert-utilization figure.** Per-layer expert assignment shares from trained M1, preferably with an early/late comparison. If M1 has not trained sufficiently, use explicitly labeled dispatch/check results as implementation evidence rather than inventing a learned routing conclusion.
5. **Progress summary.** Mark data preparation, dense training/evaluation, dispatch, routing losses, M1 training, schedule wiring, and M6 training as complete/in progress/not started, each with a concrete artifact or observation.

Keep an unrounded machine-readable results table and raw logs alongside the rounded report table. Save exact run/config/code identifiers so every number can be traced to a checkpoint.

### B7. Hand both authors a complete evidence packet

- [ ] All results, logs, checkpoints, figures, and figure-generation steps are collected in known locations.
- [ ] A short findings note states what improved/worsened, the actual compute match, and what remains inconclusive.
- [ ] Any divergence, partial run, or change from the proposal is described honestly.
- [ ] No final-test result has been used to choose the method or report its milestone performance.
- [ ] The original D1 run remains reproducible after integration.
- [ ] The next-experiment queue is recorded using the IDs in the revised overall roadmap.

**Second-half completion:** both authors can now write the milestone from the saved evidence without reconstructing experiments or guessing which results are current.

## 5. H1-H3: carry these into the technical approach and final experiment plan

These are research hypotheses to state and test, not outcomes to claim in advance. The milestone may have evidence only for part of H1; H2 and H3 can remain planned experiments with implemented controls/schedule.

### H1: conditional capacity under similar active computation

**Hypothesis:** a four-expert, top-1 MoE with fixed balancing coefficient 0.01 achieves lower held-out next-token CE/perplexity than the dense D1 model when whole-model forward FLOPs/token are matched within 5%, token exposures are equal, and the data/training protocol is held fixed.

- Comparison: **M1 versus D1**.
- Expected mechanism: extra conditional FFN capacity can improve prediction quality without executing all experts for every token.
- Measurements: CE/PPL at equal exposures; learning curves; estimated FLOPs/token and measured throughput/memory.
- Interpretation: lower CE supports the quality prediction; measured speed is a separate outcome. Total stored parameters intentionally differ. If M1 quality is worse or indistinguishable, say so.
- Milestone evidence: evaluated D1 and, if available, an equal-budget M1 trial. A single seed is preliminary; final repetitions assess variability.

### H2: balancing prevents persistent expert neglect

**Hypothesis:** at four experts and top-1 routing, fixed alpha 0.01 produces higher normalized assignment entropy, less persistent expert neglect, and lower held-out CE than alpha 0, under equal training exposures and otherwise identical settings, including the same z-loss.

- Comparison: **M1 versus M4**.
- Expected mechanism: the balancing term counters the feedback in which frequently selected experts receive more training while others are neglected.
- Measurements: per-layer assignment fractions/entropy across checkpoints, persistent zero-assignment experts where present, and held-out CE/PPL.
- Interpretation: evaluate each predicted outcome. More balanced routing without better prediction quality supports only the utilization part of the hypothesis.
- Milestone status: instrument the quantities now; the full alpha-zero comparison is normally deferred.

### H3: changing balancing pressure adds value beyond a fixed coefficient

**Hypothesis:** decreasing alpha from 0.01 to 0.001 during the first half of training gives lower final held-out CE than fixed 0.01 and fixed 0.001, at the same architecture, exposure budget, and training settings, while avoiding persistent expert neglect.

- Comparisons: **M6 versus M1 and M5**.
- Expected mechanism: initially stronger balancing helps experts receive training, while reduced later pressure permits more useful workload differences.
- Measurements: alpha trace, per-layer expert-use trajectories, held-out CE/PPL, and repeat-run variability for the comparisons supporting the final claim.
- Interpretation: if fixed 0.001 matches or beats the schedule, do not attribute a general benefit to scheduling. If CE improves while persistent neglect worsens, discuss that trade-off rather than treating every part of H3 as confirmed.
- Milestone status: implement and exercise the schedule; a full M6 training comparison is optional at this stage.

The expert-count and top-k ablations remain part of the final project; they are not additional hypotheses that must all be resolved by the milestone.

## 6. Both people: write the report together after the implementation halves

Do not divide the coding halves into separate reports or require either person to finish their own prose half during their two implementation days. Use one shared report with the following five sections.

| Section | Content to include | Evidence/source to use | Approximate space |
| --- | --- | --- | --- |
| Introduction | Problem, motivation, scope, TinyStories next-token inputs/outputs, what has changed since proposal, teaser figure | Actual setup and architecture figure | 0.6 page |
| Related Work | At least five research citations; connect each to the dense/MoE/balancing/stability choices; briefly identify dataset | Reuse and refine the six proposal papers | 0.6 page |
| Problem Decomposition & Detailed Technical Approach | Data processing, decoder/MoE structure, losses, actual optimizer/budgets, evaluation protocol, H1-H3 | Shared configuration, implementation, checks, hypotheses above | 1.5 pages |
| Experiments and Results | Justify D1/M1 baselines; dataset counts; measured baseline results; method progress/results; interpretation and limitations | Raw logs, result table, learning/utilization figures, progress summary | 1.5 pages |
| Next Steps | Remaining runs, timeline to semester end, challenges/mitigations, success criteria | Revised overall roadmap, adjusted to actual completed work | 0.5 page |

These allocations total about 4.7 pages including figures/tables; adjust layout while keeping the required 4-5 main-text pages. References are additional. Use the supplied/current Canvas ICLR template, with both authors named. The instructions permit a figures-only appendix; do not move required explanation or extra narrative into it. Keep the central baseline result and method-progress evidence in the main text.

### Joint writing sequence

1. Freeze the milestone evidence and agree on the actual configuration/results/status before drafting conclusions.
2. Copy reusable proposal content into the proper report sections, then revise future-tense promises into completed work, measured results, and remaining work as appropriate.
3. Write Methods from the actual implementation and configuration. Include exact losses, routing convention, shapes, budgets, splits, checkpoint rule, and the three hypotheses.
4. Insert the results table and figures before writing the results interpretation. Describe what the measurements show and where they do not resolve a hypothesis.
5. Write the remaining experiment plan using the revised overall roadmap and the actual unfinished work. Do not imply all 14 planned runs are already complete.
6. Each author checks the entire report against the code/configuration, not only the component they built.
7. Render the PDF and inspect page count, legibility, figure captions, equations, references, and author names. One person submits the single PDF on Gradescope and adds the other as a group collaborator.

### Research references already available from the proposal

| Work | Connection to explain in the report |
| --- | --- |
| [Vaswani et al., 2017](https://arxiv.org/abs/1706.03762) | Transformer backbone and dense FFN reference |
| [Shazeer et al., 2017](https://arxiv.org/abs/1701.06538) | Sparse gating and conditional expert capacity |
| [Fedus et al., 2022](https://jmlr.org/papers/v23/21-0998.html) | Top-1 reference and load-balancing formulation |
| [Zhou et al., 2022](https://arxiv.org/abs/2202.09368) | Alternative expert-choice routing; background rather than a core implementation |
| [Zoph et al., 2022](https://arxiv.org/abs/2202.08906) | Router stability and z-loss |
| [Eldan and Li, 2023](https://arxiv.org/abs/2305.07759) | TinyStories as the small-model experimental setting |

Cite any actual reused repository/code in addition to the relevant papers, and identify your changes. A paper list alone does not explain how earlier work informs this implementation.

## 7. What to cut first if time runs short

| Situation | Action | Evidence still needed |
| --- | --- | --- |
| First half is slipping | Finish data and one reliable dense configuration before adding extra infrastructure | Trained/evaluated D1 and reproducible inputs/checkpoint |
| Second half has correct MoE but insufficient training time | Run an explicitly partial M1 trial, save losses/counts/checks, and state exact progress | D1 results plus concrete MoE/schedule implementation evidence |
| M6 cannot finish | Keep schedule wiring and smoke-check evidence; move its main training run to the next-steps queue | Methods/H3 remain detailed and testable |
| GPU memory is insufficient | Reduce microbatch and increase accumulation to preserve effective batch where feasible | Record settings and keep comparisons consistent |
| MoE changes the feasible model/budget substantially | Use the smaller shared configuration for a new matched pair, or report the milestone comparison as incomplete | No unsupported equal-budget/equal-FLOP claim |
| Only single-seed results are available | Present them as preliminary and retain the repeat-run plan | No claims of statistical robustness from one trial |
| Training fails near the deadline | Preserve and explain measured failures; prioritize recovering D1 evaluation | Baseline results remain a requirement; absence would leave that rubric item unmet |

Defer top-2 training, eight-expert training, the complete balancing-control suite, repeated seeds, extra generation studies, additional datasets, and expert-choice implementation before sacrificing the baseline, integration evidence, or report quality.

## 8. Submission checklist and handoff to the final project

- [ ] D1 has measured development CE/PPL and a learning curve from real training.
- [ ] The MoE/schedule implementation status is supported by specific checks, logs, figures, or results.
- [ ] Actual data counts, tokenizer, architecture, budgets, and configuration/code versions are recorded.
- [ ] D1/M1 comparison states actual exposures and FLOP estimates; partial trials are labeled.
- [ ] H1-H3 identify comparisons, expected effects, controls, and measurements.
- [ ] The five report sections, teaser figure, and at least five connected research citations are present.
- [ ] The report uses 4-5 main-text pages in ICLR format; references are separate; any appendix contains figures only.
- [ ] The plan to December 4 includes outstanding experiments, dates, risks, and success criteria.
- [ ] Both authors agree that every result/status statement matches saved evidence.
- [ ] Both names appear as authors and both are included in the Gradescope group submission.
- [ ] Data/tokenizer, configurations, checkpoints, raw logs, figure scripts, results, and the code version are saved for reuse.
- [ ] Final-test data remains untouched until final model/configuration decisions are frozen.

After submission, continue from `MoE_Project_Roadmap_Revised.md`. Reuse completed D1/M1 runs if they match the final frozen protocol; resume compatible incomplete runs without resetting their schedules or data order. There is no need to rebuild the pipeline or repeat a completed run solely because it was produced before the milestone.

## Sources and plan status

- Primary milestone requirements: user-supplied `milestone_report_instructions (1).pdf`, especially pages 1-3 and the hypothesis guidance on page 5.
- Project direction: saved `MoE_Project_Proposal_Draft.pdf` and `MoE_Project_Roadmap.md` from October 8-9.
- Public dates checked October 30: [CS 4644/7643 Fall 2026 course page](https://sites.cc.gatech.edu/classes/AY2027/cs7643_fall/). The November 4/6 discrepancy is identified above; December 4 remains the listed final-report date and December 7 the presentation date, with format to follow current course announcements.

This is an execution roadmap, not a claim of completed implementation or measured performance. Mark tasks complete using actual saved outputs.
