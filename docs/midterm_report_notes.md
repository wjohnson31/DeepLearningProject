# Midpoint Report: Complete Writing Notes

**Project:** TinyStories dense versus mixture-of-experts language modeling  
**Evidence cutoff:** November 4, 2026, Eastern Time; Colab archive timestamps use November 5 UTC  
**Purpose:** a writing reference, evidence inventory, and rubric checklist. These notes are longer than the report you submit. The submitted report must use the Canvas ICLR template and contain 4–5 main-text pages.

## 1. Start here: the story your report can tell

Your team has completed an end-to-end next-token prediction pipeline, a trained dense baseline, a working sparse MoE model, matched GPU experiments, routing diagnostics, and correctness checks. The proposed balancing schedule is implemented and has been exercised, but its benefit has not yet been tested by full comparative training.

The central preliminary finding is straightforward: **the four-expert, top-1 MoE predicts held-out next tokens better than the dense baseline at almost identical estimated forward matrix-multiplication FLOPs, but takes about twice as long to train in this implementation.** This is a quality versus measured execution-cost trade-off, based on one seed.

Use the matched **Tesla T4 / FP16 D1 and M1** results as the main comparison. Your partner's earlier CPU/FP32 D1 run is useful handoff and reproducibility evidence, but it belongs to a different hardware/precision protocol.

Recommended working title: **Conditional Capacity and Load Balancing in Small Mixture-of-Experts Language Models**. Avoid a title claiming that scheduled balancing has already improved performance.

Before final submission, fill in information unavailable from this checkout: both authors' full names and affiliations, whether anyone is enrolled in CS7643, the latest Gradescope deadline, and any precise changes from your submitted proposal. The proposal itself and the Canvas ICLR template are not in the repository, so those two documents still need your review.

## 2. Requirements and rubric: what must appear

### Submission and formatting

- Submit **one PDF per group on Gradescope**, using group submission and adding every team member. Include every team member as an author in the PDF.
- Use the **ICLR conference template downloaded from Canvas**. These writing notes use a reading layout; they are not the submission template.
- Target **4–5 pages of main text**, including figures and tables. Logistics impose a maximum of five pages; both rubrics explicitly ask for 4–5 pages. References do not count.
- An appendix is allowed **only for figures**, with their identifying captions; do not move methods, extra results discussion, or other narrative into it. Keep required explanations in the main text.
- Include all five named sections: **Introduction; Related Work; Problem Decomposition & Detailed Technical Approach; Experiments and Results; Next Steps**.
- Include a **teaser/draft figure** in or near the Introduction. This is an explicit rubric item, not an optional decoration.
- Cite **at least five research works** and explain their connection to this project. The section overview says to aim for three, but both detailed rubrics require five. A six-paper bibliography is provided separately.
- If **any group member is a CS7643 student**, include three specific, testable hypotheses H1–H3. These notes include them regardless, so you can use the stricter structure.
- Baseline results are **required**. Results for your proposed method are optional, but implementation progress must be documented. You already have both a trained baseline and a trained reference MoE.

**Deadline discrepancy:** the instructions you pasted say **November 4, 2026, 11:59 p.m. ET**. The public [course schedule](https://sites.cc.gatech.edu/classes/AY2027/cs7643_fall/) currently lists November 6 for the milestone. Treat the pasted deadline as your working requirement unless Gradescope or an instructor announcement confirms the later one. The public schedule lists the final project for December 4 and the video presentation for December 7; use those as planning dates subject to course announcements.

### Where the points come from

| Category | Group with a CS7643 student | Group without a CS7643 student |
| --- | ---: | ---: |
| Formatting | 8 | 8 |
| Introduction | 18 | 18 |
| Related Work | 12 | 16 |
| Technical Approach | 32 | 24 |
| Experiments and Results | 20 | 24 |
| Next Steps | 10 | 10 |
| **Total** | **100** | **100** |

For either rubric, Introduction assigns 8 points to importance/goals, 8 to scope/inputs/outputs/training conditions, and 2 to the teaser. Related Work rewards both the citation count and understanding of connections. Technical Approach assigns 8 points each to a concrete approach, implementation-level detail, and evaluation; the CS7643 rubric adds 8 for H1–H3. Experiments assigns 8 points each to the evaluated baseline and method results/implementation evidence; the dataset contributes 4 points for CS7643 groups or 8 otherwise. Next Steps requires an actual semester-end plan, risks, mitigations, and success criteria.

## 3. A practical 4–5-page outline

| Report section | Approximate space | Main job |
| --- | --- | --- |
| Introduction | 0.6 page | Explain the question, scope, progress, and teaser figure. |
| Related Work | 0.6 page | Connect at least five papers to actual design choices. |
| Technical Approach | 1.5 pages | State task, data, architecture, losses, training, evaluation, H1–H3. |
| Experiments and Results | 1.5 pages | Present the matched table, curve, routing evidence, checks, and interpretation. |
| Next Steps | 0.5 page | Give a dated, feasible completion plan and success criteria. |

These allocations total about 4.7 pages. Include figures and tables within that budget. Use the exact required section names so graders can find the material. Include an abstract if the supplied ICLR template/instructions call for it, but keep it short and include its space in the main-text budget. No separate Conclusion section is required by the pasted instructions.

Write the results table and figure captions first, then Methods, then the interpretation. Finish Introduction and Next Steps after the evidence is fixed. This keeps the story aligned with what actually ran.

## 4. Introduction: what to explain

Answer four questions in connected prose:

1. **What is the problem?** Increasing language-model capacity usually increases cost. Can conditional expert capacity improve prediction quality while keeping active forward computation similar?
2. **Why this setting?** A small decoder on TinyStories makes a controlled, single-GPU comparison practical. This is a focused study of prediction, routing, and cost, not a claim about broad language understanding.
3. **What enters and leaves the model?** Input: batches of 128 subword-token IDs. Output: a 4,096-way next-token distribution at each input position, trained against the sequence shifted by one token.
4. **What has been completed?** A shared dense/MoE pipeline, a matched seed-0 D1/M1 study, routing diagnostics, and schedule implementation. The schedule/control comparisons and repeated seeds remain planned.

Describe training as self-supervised next-token prediction: labels come from the next token in the same text stream, not manual annotations or GPT-generated evaluation scores. TinyStories itself is a published synthetic story dataset; your experimental data are the real downloaded corpus, not the repository's synthetic smoke fixtures. Cite [Eldan and Li, 2023](https://arxiv.org/abs/2305.07759).

**Adaptable opening:** “We study whether sparse conditional capacity improves small language models under a controlled active-computation budget. On TinyStories, we compare a four-block dense decoder with a four-expert, top-1 variant that replaces the feed-forward networks in two blocks. Our initial matched-budget experiment shows lower development perplexity for the sparse model, while measured training throughput exposes a substantial execution overhead. We also implement a decreasing load-balancing schedule whose comparative evaluation remains future work.”

For novelty, frame the contribution as a controlled implementation and investigation of balancing schedules at small scale. Top-1 MoE, load balancing, and z-loss come from prior work; their use here is not a newly invented architecture. Check the original proposal before claiming which choices changed since submission.

## 5. Related Work: six relevant papers and how to use them

Use the entries in [midterm_references.bib](midterm_references.bib). All six primary paper pages were checked. Explain what each paper contributes to your reasoning instead of writing an isolated list of summaries.

| Paper | Connection to your report |
| --- | --- |
| [Vaswani et al., 2017 — Attention Is All You Need](https://arxiv.org/abs/1706.03762) | Establishes the Transformer attention/FFN backbone. Your implementation is a small, pre-normalized, decoder-only model with learned positions; it is not an exact reproduction of the original encoder-decoder architecture. |
| [Shazeer et al., 2017 — Outrageously Large Neural Networks](https://arxiv.org/abs/1701.06538) | Introduces sparse expert capacity and trainable gating. Connect it to the idea that stored capacity can grow without activating every expert for every token. |
| [Fedus et al., 2022 — Switch Transformers](https://jmlr.org/papers/v23/21-0998.html) | Motivates a simple top-1 reference and the assignment/probability balancing loss. Your version is Switch-inspired: it processes every assignment without a capacity limit or token dropping, and uses a different task/scale/backbone. |
| [Zoph et al., 2022 — ST-MoE](https://arxiv.org/abs/2202.08906) | Motivates router stability and the router z-loss. Connect it to FP32 routing and the fixed z-loss coefficient, not to an unmeasured stability improvement in your own experiment. |
| [Zhou et al., 2022 — Mixture-of-Experts with Expert Choice Routing](https://arxiv.org/abs/2202.09368) | Offers an alternative where experts choose tokens. Use it to explain that routing design affects utilization. Your implementation uses token-choice routing; expert-choice is background, not a completed comparison. |
| [Eldan and Li, 2023 — TinyStories](https://arxiv.org/abs/2305.07759) | Justifies a manageable small-model text setting. Their generation evaluation does not automatically become part of your evaluation; your milestone reports next-token CE/PPL. |

A useful paragraph order is backbone → conditional capacity/top-1 routing → balancing/stability/alternative routing → dataset and your narrower research question. The decreasing-alpha schedule is the proposed direction to test; these citations do not establish its novelty or its success. Cite reused external code separately if any was actually incorporated; no external code provenance has been independently supplied beyond the inherited partner repository.

## 6. Technical Approach: verified facts to write from

### 6.1 Task formulation and tensor shapes

Given a token sequence, train a causal decoder to predict the next token at each position. A 129-token slice produces `x = tokens[:-1]` and `y = tokens[1:]`, each of length 128. For microbatch size 16:

- Inputs and targets: `[16, 128]` integer IDs.
- Hidden representations: `[16, 128, 192]`.
- Logits: `[16, 128, 4096]`.
- Supervision: every target position in the complete packed window; no padding tokens are introduced in these windows.

The predicted distribution is a softmax over logits. Training uses mean token cross-entropy; evaluation sums token negative log-likelihood across the full split before dividing by the number of target positions.

$$\mathrm{CE}=-\frac{1}{N}\sum_{n=1}^{N}\log p_\theta(y_n\mid\mathrm{context}_n),\qquad \mathrm{PPL}=\exp(\mathrm{CE}).$$

CE uses natural logarithms, so its unit is nats per target token. Lower CE and lower perplexity indicate better next-token prediction under the common tokenizer. A 5.75% perplexity reduction is not a 5.75-percentage-point accuracy improvement.

### 6.2 Dataset, splits, tokenizer, and packing

Dataset: [`roneneldan/TinyStories`](https://huggingface.co/datasets/roneneldan/TinyStories), pinned revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64`. The loader uses `TinyStories-train.txt` and `TinyStories-valid.txt`; it does not train on the whole release. The saved dataset card identifies the CDLA-Sharing-1.0 license.

| Split | Retained stories | Cached token IDs | Complete 128-target windows | Available targets per pass |
| --- | ---: | ---: | ---: | ---: |
| Training | 45,852 | 10,000,138 | 78,126 | 10,000,128 |
| Development | 1,047 | 200,143 | 1,563 | 200,064 |
| Final test | 1,042 | 200,132 | 1,563 | 200,064 |

The final-test counts describe a prepared partition, **not a model evaluation**. All reported model-quality numbers are development results.

Preparation details worth summarizing:

- Normalize stories by stripping/collapsing whitespace while preserving case. Select deterministic source-order prefixes of whole stories.
- Remove exact normalized-story duplicates and exclude direct training-story overlaps from held-out data. The recorded training scan removed 100 duplicates and 12 empty entries; no direct train/held-out overlap was found in the selected validation scan. This is exact matching, not a semantic near-duplicate audit.
- Select development and final-test story prefixes separately from the official validation stream, before sequence packing. Do not call this a random 80/10/10 split.
- Fit and freeze a byte-level BPE tokenizer using only the retained 45,852 training stories. The preparation code uses an initial training-only candidate pool to select the prefix, then refits the final tokenizer on the retained training set.
- Vocabulary size is 4,096 **including** `<pad>`, `<unk>`, `<bos>`, and `<eos>`. The packing procedure appends `<eos>` between stories; reserving BOS/PAD does not mean those tokens are inserted into every training window.
- Concatenate each split separately and take 129-token slices with stride 128; drop an incomplete final window. A window may span a story boundary. EOS marks that boundary; there is no separate story-boundary attention reset.
- Shuffle training windows deterministically per epoch, using seed plus epoch. The batcher drops an incomplete final microbatch before reshuffling. Development windows are evaluated in fixed order, including the final shorter batch.
- Reuse identical frozen arrays, tokenizer, and sampler settings for every controlled comparison. Ten million stored training tokens are distinct from **20.48 million processed target exposures**, which include revisiting training windows.

Source of truth: `data/processed/tinystories_10m_bpe4096/metadata.json`, `src/moe_transformer/prepare_data.py`, and `data.py`. The JSON records exact checksums and story assignments; the report can use concise counts rather than printing those records.

### 6.3 Shared dense decoder

| Component | Actual setting |
| --- | --- |
| Backbone | Four pre-normalized causal Transformer decoder blocks |
| Model width / heads | 192 / 4; head dimension 48 |
| Dense FFN | Linear(192, 768) → GELU → Linear(768, 192) |
| Embeddings | Learned token and position embeddings; maximum context 128 |
| Output | Final LayerNorm and tied token-embedding/output projection |
| Dropout | 0.1 on embedding, attention, and residual output paths |
| Initialization | Linear/embedding weights normal with standard deviation 0.02; linear biases zero |
| Dense trainable parameters | 2,590,848 unique parameters, counting tied weights once |

Each block applies a pre-normalized causal attention sublayer with a residual connection, followed by a pre-normalized FFN sublayer with a residual connection. The model is trained from scratch, not fine-tuned from pretrained weights. Do not describe it as GPT-2 or an exact Switch Transformer reproduction.

### 6.4 M1 sparse experts and routing

M1 keeps attention, embedding/head structure, context, hidden dimensions, and the surrounding residual paths unchanged. It replaces the FFNs in **blocks 2 and 4** (zero-based indices `[1, 3]`) with separate MoE modules. Blocks 1 and 3 remain dense.

Each MoE module has a linear router from 192 hidden features to four expert logits and four independently initialized `192 → 768 → 192` GELU FFNs. The two blocks have their own routers and experts; they do not share an expert pool.

For each token, compute full-softmax routing probabilities, choose the largest one, execute only that expert on that token, weight its output by that original probability, and return it to the token's original position:

$$p_n=\mathrm{softmax}(r_n),\qquad e_n=\arg\max_i p_{ni},\qquad o_n=p_{n,e_n}F_{e_n}(h_n).$$

There is **no capacity limit and no dropped assignment**. Tokens are gathered by expert, processed, and scattered back. The gate is not renormalized to one in top-1 mode; retaining its value preserves a CE gradient through the selected probability. The hard expert selection itself is discrete. Router logits, probabilities, balancing loss, and z-loss are computed in FP32 under mixed precision. Expert operations follow autocast.

M1 stores **4,367,624 trainable parameters**, 68.58% more than D1, while activating one expert per token per MoE block. The model has top-2 dispatch correctness coverage, but **no trained top-2 result** is part of the milestone evidence.

### 6.5 Training objective and balancing schedule

For one MoE layer and one microbatch, let `N` be its token count, `E = 4`, `p_ni` the router probability, `r_ni` the router logit, `f_i` the fraction of top-1 assignments sent to expert `i`, and `P_i` the mean routing probability for expert `i`:

$$f_i=\frac{1}{N}\sum_{n=1}^{N}\mathbf{1}[e_n=i],\qquad P_i=\frac{1}{N}\sum_{n=1}^{N}p_{ni}.$$

$$L_{\mathrm{bal}}=E\sum_{i=1}^{E}f_iP_i,\qquad L_z=\frac{1}{N}\sum_{n=1}^{N}\left(\log\sum_{i=1}^{E}\exp(r_{ni})\right)^2.$$

Average each auxiliary loss over the **two contributing MoE layers**, then optimize:

$$L_{\mathrm{train}}=\mathrm{CE}+\alpha(u)\overline{L}_{\mathrm{bal}}+0.001\overline{L}_z.$$

The auxiliary terms are computed per microbatch. Gradient accumulation averages the two microbatch objectives. D1 has zero auxiliary losses. M1 fixes `alpha = 0.01`. This balancing form follows the [Switch Transformer](https://jmlr.org/papers/v23/21-0998.html) reference; router z-loss is motivated by [ST-MoE](https://arxiv.org/abs/2202.08906). The task CE stays separate in logs and all quality tables.

M6 keeps the same model and z-loss, but linearly decreases alpha from 0.01 to 0.001 during the first half of the fixed horizon and holds it there:

$$\alpha(u)=0.01+(0.001-0.01)\min\left(\frac{2u}{5000},1\right).$$

Here `u` is the zero-based update index. The first update uses 0.01 and the second uses 0.0099964; the minimum is reached at index 2,500. Use “by halfway through training” in ordinary report prose. This is a schedule for **the balancing coefficient**, separate from the learning-rate schedule.

**Status:** M6 passed a two-update CUDA/FP16 integration check under the original 5,000-update horizon. That verifies schedule/loss wiring. It is not full training and is not evidence that scheduling improves prediction or expert specialization.

### 6.6 Actual training settings

| Setting | Both GPU D1 and M1 |
| --- | --- |
| Device / numerical protocol | One Tesla T4; FP16 autocast with gradient scaling; FP32 routing/loss computations |
| Seed / initialization | Seed 0; each model trained from scratch |
| Updates / target exposures | 5,000 / 20,480,000 |
| Batch | Microbatch 16 sequences × 2 accumulation steps = 32 sequences |
| Targets per optimizer update | 32 × 128 = 4,096 |
| Optimizer | AdamW; betas (0.9, 0.95); epsilon 1e-8 |
| Weight decay | 0.1; exclude bias and normalization parameters |
| Learning rate | 200-update linear warmup to 0.001; cosine decay toward 0.0001 |
| Gradient clipping | Global norm 1.0 |
| Development evaluations | Diagnostic step 0; trained steps 200, 500, 1,000, …, 5,000 |
| Checkpoint selection | Lowest development CE among trained evaluations; exclude step 0 |
| Pilot and continuation | Stop at 200, then resume to 5,000 without changing horizon or data position |

Both selected checkpoints happened to be at update 5,000; that was the result of the development-selection rule, not a rule to select the final checkpoint automatically. The complete trajectory contains 5,000 updates, not 200 plus another 5,000. Warmup and schedules retain the original horizon across resumption.

The numerical environment was Python **3.13.16**, PyTorch **2.11.0+cu130**, NumPy **2.4.6**, and tokenizers **0.23.3**. These are the actual Colab records, which differ from the local CPU environment. FP16 autocast does not mean every parameter and operation is stored/computed in FP16. The shared code seeds relevant generators and preserves RNG/sampler state; do not promise bitwise equivalence across different GPUs or software versions.

### 6.7 Evaluation and compute conventions

Evaluate the entire development set with dropout disabled. Sum token NLL over **200,064 targets**, divide once to obtain CE, and compute `exp(CE)` for PPL. Never add auxiliary penalties to the reported prediction CE/PPL. No final-test inference has been run for this milestone.

Collect raw assignment counts for each expert/layer across all development batches, including the final short batch, before normalizing. Report assignment fractions, normalized entropy, maximum expert share, and zero-assignment experts. For four experts:

$$H_{\mathrm{norm}}=-\frac{\sum_{i=1}^{4}f_i\log f_i}{\log 4}.$$

Use `0 log 0 = 0`. Entropy near one means balanced assignment counts, not proven semantic specialization. A zero-assignment expert in one evaluation is a diagnostic; persistent neglect requires observing that behavior across evaluations.

The analytical forward **matmul** estimate uses two FLOPs per multiply-add, counts the full square attention convention, projections, FFNs, routing projections, and the vocabulary head. It excludes backward computation, activations, normalization, softmax/scalar gates, embedding lookup, dispatch/indexing, and hardware utilization. The estimator is:

$$F_{D1}=L(8d^2+4Sd+4dh)+2dV.$$

For two top-1 MoE layers, only the router projections are added to that matmul count: `F_M1 = F_D1 + 2(2dE)`. Therefore D1 is **5,505,024** and M1 **5,508,096** FLOPs/token, a **0.0558%** difference, within the planned 5% tolerance. Label these as estimated forward matmul FLOPs, not measured total training FLOPs.

Timing measures synchronized complete training updates. The exported throughput comes from the final resumed session after 20 warmup updates, covering 4,780 profiled updates. Training seconds are cumulative across pilot and continuation; evaluation and checkpoint overhead are excluded. GPU memory is peak allocated tensor memory, not total reserved memory or all GPU usage. These distinctions explain how to label the cost columns honestly.

## 7. Three testable hypotheses to include

Hypotheses should identify the changed variable, expected measured outcome, and controls. They are prospective research statements. The fact that one now has supporting evidence does not turn the others into completed findings.

### H1: conditional capacity at similar active computation

**Statement:** “At equal target-token exposures and matched whole-model forward matmul FLOPs/token within 5%, a four-expert, top-1 MoE with fixed balancing coefficient 0.01 will achieve lower development next-token CE/perplexity than the dense decoder under the same data, context, optimization, and numerical protocol.”

- **Comparison:** M1 versus D1; the changed variable is conditional FFN capacity and routing. Stored parameter counts intentionally differ.
- **Outcomes:** CE/PPL, learning curves, analytical forward matmul FLOPs, measured throughput and memory.
- **Current evidence:** matched seed-0 results support the prediction-quality direction. Wall-clock cost is worse for M1.
- **Remaining test:** repetitions across seeds to estimate variability. There are no confidence intervals or significance results yet.

### H2: balancing versus persistent expert neglect

**Statement:** “For the same four-expert top-1 architecture and token budget, fixed alpha 0.01 will produce higher normalized assignment entropy, less persistent zero-assignment expert behavior, and lower held-out CE than alpha 0, holding the z-loss and all other settings fixed.”

- **Comparison:** M1 versus planned M4 (zero balancing); independently vary alpha only.
- **Outcomes:** per-layer entropy/fractions across evaluations, repeated zero-assignment events, and CE/PPL.
- **Current evidence:** M1 uses all experts and has high assignment entropy. M4 has not been trained, so this does not yet test the causal comparison.
- **Interpretation:** improved balance without improved CE would support only the utilization component. Do not treat every prediction as established by one favorable metric.

### H3: scheduled versus fixed balancing pressure

**Statement:** “Decreasing alpha from 0.01 to 0.001 over the first half of training will give lower final held-out CE than both fixed 0.01 and fixed 0.001, without persistent expert neglect, under the same architecture, exposure budget, z-loss, and training protocol.”

- **Comparisons:** planned full M6 versus completed M1 and planned M5 (fixed alpha 0.001).
- **Outcomes:** final CE/PPL, alpha trace, routing trajectories, and repeated-seed variability.
- **Current evidence:** only schedule implementation and a two-update GPU smoke test. No quality conclusion is available.
- **Interpretation:** M5 is essential: if a fixed low alpha matches M6, improvement over M1 alone does not show that changing alpha over time adds value.

These hypotheses concern mechanisms and measurable outcomes. Avoid vague substitutes such as “MoE is better,” “balancing helps,” or “our schedule improves training.” Top-2/eight-expert studies are later architecture ablations, not substitutes for the three control comparisons above.

## 8. Experiments and Results: the numbers and interpretation

### 8.1 Explain your baselines

**D1** is a lightweight dense causal Transformer that fits the language-modeling task and gives a direct reference for adding conditional expert capacity. It shares the data, context, backbone dimensions, optimizer, exposure budget, evaluation rule, and numerical protocol with M1. One evaluated baseline is within the instructions' 1–3-baseline range; you do not need to invent two more.

**M1** is the fixed-balancing sparse reference for the planned scheduled-balancing method. It measures the effect of introducing sparse expert capacity now and provides the control against which M6 will later be evaluated. Make the distinction explicit: M1 is a completed MoE experiment; M6 is the proposed schedule whose full comparative evaluation is pending.

### 8.2 Main report table

| Metric | D1: dense | M1: four experts, top-1 |
| --- | ---: | ---: |
| Seed | 0 | 0 |
| Completed updates | 5,000 | 5,000 |
| Target-token exposures | 20,480,000 | 20,480,000 |
| Selected checkpoint update | 5,000 | 5,000 |
| Development CE (nats/token) | **2.441404** | **2.382156** |
| Development perplexity | **11.489166** | **10.828220** |
| Trainable stored parameters | 2,590,848 | 4,367,624 |
| Forward matmul FLOPs/token (estimate) | 5,505,024 | 5,508,096 |
| Final-session profiled target tokens/s | 164,111.56 | 83,507.26 |
| Cumulative training-update time (s) | 124.69 | 246.71 |
| Peak allocated CUDA memory across segments (MiB) | 237.85 | 278.42 |

For the space-constrained report, keep CE/PPL, parameters, exposures, forward matmul FLOPs, throughput, and memory in one compact table; put shared seed/update/hardware settings in the caption or surrounding paragraph. Raw unrounded results remain in the saved CSV/JSON.

**Memory convention:** the automatically exported `evidence/results.csv` contains final-session peaks, **234.97 MiB for D1 and 274.60 MiB for M1**. The table above uses the maximum over pilot plus continuation: **237.85/278.42 MiB**, from `validation.json`. Either is usable when labeled; do not combine values from different conventions. Allocated-memory differences are not a claim that these values equal all memory used by Colab or CUDA.

### 8.3 Useful derived statements

- **CE change, M1 minus D1:** `2.382155665509303 − 2.4414044964107577 = −0.05924883090145494` nats/token.
- **Relative PPL reduction:** `(1 − 10.82821974303318 / 11.489165908556561) × 100 = 5.7528%`.
- **M1/D1 throughput:** `83,507.26 / 164,111.56 = 0.5088`, about 49.12% lower throughput.
- **M1/D1 training-update time:** `246.71 / 124.69 = 1.9786`, about twice as long.
- **Stored parameter increase:** 68.58%; **analytical forward matmul increase:** 0.0558%.

**Adaptable results paragraph:** “At 20.48M target-token exposures, M1 achieved development CE 2.3822 and perplexity 10.8282, compared with 2.4414 and 11.4892 for D1. This is a 0.0592-nat CE decrease and a 5.75% relative perplexity reduction. Estimated forward matmul cost differed by only 0.0558%, but measured throughput fell from 164.1k to 83.5k target tokens/s, and training-update time increased from 124.7 to 246.7 s. These single-seed results provide preliminary support for the conditional-capacity quality hypothesis while showing a substantial execution-cost trade-off.”

Similar arithmetic counts do not capture every operation or how efficiently kernels run. Dispatch and smaller expert matrix multiplications are plausible sources of overhead, but the present measurements **do not isolate causes**. Describe profiling them as a next step, rather than presenting a measured bottleneck attribution.

### 8.4 Routing observations

| MoE block at update 5,000 | Expert shares, experts 1–4 | Normalized entropy |
| --- | --- | ---: |
| Block 2 | 26.71%, 22.09%, 24.87%, 26.32% | 0.9981 |
| Block 4 | 22.95%, 28.39%, 26.67%, 21.99% | 0.9960 |

All four experts received assignments at every saved development evaluation, including initialization. At the first trained evaluation (update 200), entropies were 0.9994 and 0.9891 for blocks 2 and 4. Each evaluated layer conserves 200,064 top-1 assignments. These observations show broadly balanced aggregate usage; they do not establish semantic specialization, eliminate per-token routing failure, or show that alpha 0.01 caused the behavior without M4.

### 8.5 Implementation evidence worth reporting briefly

- **27/27 Colab tests passed**, with no skips or failures; the actual CUDA FP16 expert / FP32 routing test ran.
- Real-data M1 checks passed for `[2,128,4096]` output shape, causality, CE-only router gradients, and identical predictions after checkpoint reload.
- With dropout disabled, changing later tokens produced at most `5.96e-7` change in earlier logits in the real-data GPU check (tolerance `1e-5`).
- Repeated-batch CE decreased from 8.3313 to 2.6543 over 20 updates. This establishes learning behavior on a check batch; it is not the trained M1 quality result.
- The M6 GPU check ran exactly two updates with alpha 0.01 then 0.0099964 and verified separate loss accounting.
- Complete D1 and M1 logs contain every update 1–5,000. Loss accounting and schedules were audited; neither main run logged an FP16 overflow retry.
- Selected checkpoint CE was reevaluated **in Colab** and matched its saved value exactly for both models. The local review checked those records and source/data identities; it did not download or reevaluate the GPU `.pt` files.

Keep this to a short implementation-progress paragraph in the report; the main experiment table and plots carry the research evidence. Passing tests supports correctness, not the research hypotheses by itself.

### 8.6 Limitations to acknowledge

One seed; one small synthetic-story domain; one GPU/numerical setup; an analytical forward-matmul proxy rather than all training cost; no full M6/M4/M5 comparison; no semantic specialization analysis; and no final-test evaluation. The fixed development set is used for checkpoint selection, so call these **development** results. Do not report standard deviations, significance, unseen-task generalization, or final-test performance that were never measured.

The inherited CPU/FP32 D1 achieved CE 2.4375125 / PPL 11.4445370. If mentioned, label it separately as an earlier baseline/reproducibility record. The primary M1 comparison must use the new matched GPU D1 values above, especially for cost. Do not silently substitute whichever dense CE makes a preferred narrative.

## 9. Figures: what to insert, with draft captions

Use vector PDF assets in the ICLR source when possible. The notes below embed PNG previews for convenience. Every figure should define its model IDs, axes, checkpoint, and measurement protocol in a caption. Curves currently include initialization; identify step 0 as diagnostic.

### Figure 1: teaser / architecture, in the Introduction

Asset: `artifacts/person2/colab_results/evidence/architecture.pdf`.

**Draft caption:** “Shared four-block causal decoder for TinyStories next-token prediction. D1 uses dense feed-forward networks in every block; M1/M6 replace the FFNs in blocks 2 and 4 with four-expert, top-1 token-choice modules while retaining the remaining architecture. Selected experts are weighted by full-softmax router probabilities and every assignment is processed. M1 uses fixed balancing; M6 changes its balancing coefficient over training and is implemented but not fully evaluated.”

![Architecture preview; use the PDF asset in the submitted report.](../artifacts/person2/colab_results/evidence/architecture.png)

### Figure 2: development learning curve, in Results

Asset: `artifacts/person2/colab_results/evidence/learning_curve.pdf`.

**Draft caption:** “Development cross-entropy against processed target-token exposures for D1 and M1 on the same frozen TinyStories split. Both runs use seed 0, Tesla T4/FP16, the same 5,000-update schedule, and 20.48M total target exposures. Points are recorded development evaluations; the zero-exposure point is diagnostic initialization. Quality curves exclude balancing and router z-loss penalties. This is a single-seed comparison.”

![Development learning curve preview.](../artifacts/person2/colab_results/evidence/learning_curve.png)

### Figure 3: expert use, in Results or a figures-only appendix

Asset: `artifacts/person2/colab_results/evidence/expert_utilization_M1.pdf`.

**Draft caption:** “M1 development assignment fractions in MoE blocks 2 and 4 at updates 200 and 5,000. Each panel aggregates 200,064 top-1 token assignments; the dashed line marks uniform share 0.25. Reported entropy is normalized by log 4. Usage is broadly balanced at both stages, but a causal benefit from balancing requires the planned alpha-zero control.”

![M1 expert-use preview.](../artifacts/person2/colab_results/evidence/expert_utilization_M1.png)

In a tight layout, prioritize the teaser, main results table, and learning curve. Include a compact routing result in main text and put the full utilization figure in the figures-only appendix if needed. Do not shrink all figures until their labels are unreadable. The notes' image previews are not a requirement to use three full-size figures in the five-page report.

## 10. Progress since the proposal: completed versus pending

| Work item | Honest status for the midpoint |
| --- | --- |
| Frozen text pipeline and tokenizer | Complete; exact data/split identities recorded. |
| Dense baseline and handoff | Complete; inherited checkpoint reproduced locally and preserved. |
| Shared MoE architecture and trainer | Complete; dropless token-choice dispatch and FP32 routing losses integrated. |
| Matched D1/M1 GPU study | Complete for seed 0 at the full 5,000-update budget. |
| Routing/cost diagnostics and figures | Complete for the current comparison. |
| Scheduled alpha implementation | Complete; CPU and CUDA/FP16 smoke checks passed. |
| Full scheduled-alpha experiment | Not run. |
| Zero/low fixed-alpha controls | Not run. |
| Repeated seeds / top-2 / expert-count training ablations | Not run; dispatch correctness tests do not count as trained ablations. |
| Final-test evaluation / broad generation assessment | Not run. |

Describe Person 1's contributions as data/tokenizer/backbone/trainer/dense baseline and Person 2's as handoff verification, MoE/loss/schedule integration, diagnostics, paired GPU experiments, and evidence consolidation. Both authors write and review one report. Use actual names when giving credit; file paths do not establish authorship beyond the handoff history.

The original proposal is unavailable in this checkout. Compare it manually before writing “we changed X from the proposal.” Verified present decisions are BPE-4096, a four-block decoder, block-2/4 experts, dropless dispatch, FP16 GPU paired runs, and a scheduled balancing coefficient. Some may already have been promised; do not invent a change narrative.

## 11. Next Steps: a concrete semester-end plan

This is a **suggested plan**, not a list of completed work or a commitment from the course staff. The public course schedule lists December 4 for the final project and December 7 for the video; confirm the latest instructions. New intensive runs belong in Colab, after checking pilot timing and available quota. No additional training is required to write the present midpoint comparison.

| Proposed dates | Work and deliverable |
| --- | --- |
| Before the milestone deadline | Freeze current evidence, complete the five report sections, review ICLR formatting/citations, and submit one group PDF. |
| Nov 7–10 | Train M4 (alpha 0), M5 (fixed 0.001), and full M6 under the same frozen protocol. Save CE, counts, loss/alpha traces, timing, and checkpoints. These controls directly address H2/H3. |
| Nov 11–17 | Repeat D1/M1 and the most consequential balancing comparisons using additional seeds (suggested seeds 1 and 2). Report seed-level results and mean/dispersion when enough runs exist. |
| Nov 18–22 | Profile routing overhead and run the highest-priority expert-count/top-k ablations if budget permits. If active FLOPs differ, label the new comparison or choose an explicitly matched configuration. |
| Nov 23–29 | Resolve failed/inconclusive runs, document limitations, freeze final configurations and decision rules, and prepare final figures. Optional generation examples are qualitative unless a separate evaluation protocol is defined. |
| Nov 30–Dec 3 | Once choices are frozen, perform planned final-test evaluation, write/review the final report, and verify reproducibility and figure provenance. |
| Dec 4 / Dec 7 | Submit the final project and prepare/submit the video according to the latest course logistics. |

M4/M5 configuration files and full-control jobs are not part of the already executed notebook queue; they must be added and checked before those future runs. Keep the same z-loss, data, horizon, batch, and precision when changing alpha. A fresh balancing policy needs a distinct model ID/configuration, not resuming M1 under new settings.

**Success criteria:** reproducible evaluation with traceable data/config/code; repeated-seed quality comparisons at equal exposure and stated active-computation budgets; separately reported measured time/memory; a tested M1–M4 utilization comparison; and an M6–M1/M5 comparison that can distinguish scheduling from simply choosing low alpha. If a hypothesis fails, report that result and its limits rather than redefining success after inspecting test data.

| Risk | Practical mitigation |
| --- | --- |
| Colab disconnect or changing GPU | Retain all Drive checkpoints and parent attempts; resume compatible runs. Use a new matched study when hardware/protocol changes. |
| Expert collapse, unstable losses, or memory pressure | Inspect per-layer usage, CE/auxiliary loss traces, gradient/overflow logs; use checked FP32 routing. Change microbatch with accumulation only under a recorded, consistently applied protocol. |
| Single-seed noise | Prioritize repeated seeds for claims that matter before spending all budget on extra architectures. |
| Limited compute/time | Complete M4/M5/M6 controls and key repetitions before optional top-2, eight-expert, additional-dataset, or expert-choice studies. |
| Misleading efficiency claim | Separate forward-matmul estimates, wall-clock throughput, cumulative training time, and allocated memory. |
| Development-set overuse | Freeze final decisions before final-test evaluation; keep development results labeled and do not tune to final-test numbers. |

## 12. Evidence and file map

All paths below are relative to the project root. Read the curated results instead of extracting numbers from screenshots or reconstructing them from memory.

| Need | Source |
| --- | --- |
| Short audited findings | `artifacts/person2/colab_results/summary.md` |
| Exact comparison table | `artifacts/person2/colab_results/evidence/results.csv` |
| Configurations, results, evaluation histories | `artifacts/person2/colab_results/evidence/runs.json` |
| Paired-protocol/FLOP audit | `artifacts/person2/colab_results/evidence/comparisons.json` |
| Local audit and across-segment memory peaks | `artifacts/person2/colab_results/validation.json` |
| Colab tests, M1 real-data check, M6 smoke | `artifacts/person2/colab_results/checks/` |
| Complete merged 1–5,000 update logs | `artifacts/person2/colab_results/runs/D1/train.jsonl` and `runs/M1/train.jsonl` |
| Original pilot/continuation provenance | Each curated run's `provenance.json` |
| Architecture, learning curve, expert-use figures | `artifacts/person2/colab_results/evidence/` (`.pdf` and `.png`) |
| Frozen split counts / story hashes | `data/processed/tinystories_10m_bpe4096/metadata.json` |
| Model / losses / training / evaluator | `src/moe_transformer/model.py`, `train.py`, `evaluate.py`, `schedules.py` |
| Configurations | `configs/milestone.yaml`, `m1.yaml`, `m6.yaml` |
| Experiment workflow / current status | `docs/person2_guide.md`, `artifacts/person2/progress.md` |
| Paper citation entries | `docs/midterm_references.bib` |
| Original returned evidence ZIP | `output/person2_results_20261105T024341018357Z.zip` |

The `.pt` checkpoints remain under `MyDrive/MoE_Person2/milestone_seed0/` in Google Drive, in the original model/attempt directories. Their local download is not needed to write the report. Keep them for resumption and fresh checkpoint evaluations. The small ZIP is an evidence packet, not the final report PDF or a substitute for required prose.

Source identity for the matched GPU experiment:

```text
5a0930bfd18bb09cb7113dd4a4d6d0bf963b11febd99aa9d4f9400c2661d18b1
```

Frozen data identity:

```text
6f7ac8da8f4244be8bd887febb9b5c652aba14501b2a24c9bdfa759f75405809
```

A source-content hash is available even though the Colab checkout had no Git commit identity. Do not describe an unstaged local commit as the exact published experiment version.

To regenerate report assets from the curated records into a **new** output directory, without training:

```powershell
.\.venv\Scripts\python.exe -m moe_transformer.evidence artifacts/person2/colab_results/runs/D1 artifacts/person2/colab_results/runs/M1 --output output/report_evidence_copy
```

The PDF asset files can be uploaded directly with your ICLR LaTeX source to Overleaf or another LaTeX environment. You do not need to upload the training dataset or large checkpoints merely to compile the written report.

## 13. A practical writing and review sequence

1. Open the Canvas ICLR template; add the project title, authors, and required five sections. Add an abstract only as appropriate to the template.
2. Insert the main results table, teaser, learning curve, and citations. Choose and label one memory convention.
3. Draft Methods from Section 6 of these notes; prioritize data/splits, exact model/loss, optimizer/budget, evaluation, and H1–H3.
4. Draft Results from Section 8. Tie every number to the curated records; keep the quality gain and time penalty together.
5. Draft Related Work with at least five connected citations; upload the `.bib` file. Compare the content with your proposal rather than assuming it is unchanged.
6. Draft Introduction and Next Steps. State what is complete, what remains, and how the remaining comparisons test the hypotheses.
7. Both partners read the whole draft for technical accuracy and credit. Condense duplication to fit 4–5 pages without changing template margins or shrinking text aggressively.
8. Compile and visually review the PDF. Check author names, equations, figure labels, caption units, citations, page count, and the transition into references.
9. Submit one PDF on Gradescope, add all group members, and inspect the uploaded copy. Keep the LaTeX source, bibliography, figure assets, and experiment records together for the final project.

## 14. Final rubric checklist

### Formatting and logistics

- [ ] Correct Canvas ICLR template; 4–5 main-text pages, at most five.
- [ ] References outside the main-text count; any appendix contains figures rather than extra narrative.
- [ ] Both authors named; one PDF; all group members added on Gradescope.
- [ ] Current deadline confirmed against the November 4/November 6 discrepancy.

### Introduction and related work

- [ ] Clear problem importance, goal, limited scope, inputs/outputs, and self-supervised training conditions.
- [ ] Teaser/draft architecture figure included and explained.
- [ ] At least five research citations actually cited in text, with their connections and differences explained.
- [ ] TinyStories and the subset used are identified; prior-work ideas are distinguished from your investigation.

### Technical approach

- [ ] Data preparation, train/dev/test source, tokenizer, counts, context, and target shifting are specified.
- [ ] Four-block decoder, widths/heads, tied head, expert placement/count/top-k, and dropless dispatch are stated.
- [ ] Full-softmax selected gates, balancing loss, z-loss, layer averaging, alpha policies, and mixed precision are accurate.
- [ ] Optimizer, schedule, batch/accumulation, seed, exposures, selection rule, and evaluation cadence are reproducible.
- [ ] CE/PPL are separate from training penalties; routing and compute metrics are defined.
- [ ] H1–H3 are specific/testable and included if the group contains a CS7643 student.

### Experiments and next steps

- [ ] D1 baseline is justified and evaluated; the matched GPU D1/M1 results and readable visuals are shown.
- [ ] The 5.75% PPL reduction, roughly doubled update time, and single-seed limitation are presented together.
- [ ] M1 usage observations are not represented as causal M4 evidence or proof of semantic specialization.
- [ ] M6 smoke evidence is labeled as two updates; full schedule/control benefits remain unclaimed.
- [ ] No final-test results, repetitions, significance estimates, or ablations are invented.
- [ ] The plan contains dates, deliverables, risks/mitigations, and explicit final success criteria.
- [ ] Final PDF has been checked after compilation, not only in the source editor.

## 15. Terms and wording to keep straight

**Dense:** every token uses the same FFN in a block. **MoE:** a router chooses which expert FFN handles each token. **Top-1:** one selected expert per token at each MoE block, not one expert for the whole sequence. **Stored capacity:** all trainable parameters, including experts not selected for a particular token. **Active computation:** operations actually performed for that token.

**Development perplexity:** exponentiated average negative log probability on the development targets; lower is better, and it is not classification accuracy. **Exposure:** one target prediction processed during training, including repeated use of the same cached data. **Assignment entropy:** how evenly aggregate token assignments are spread across experts, not how meaningful the experts' roles are.

**Fixed balancing:** M1 uses alpha 0.01 throughout. **Scheduled balancing:** M6 changes alpha over time. **Smoke test:** a short integration/correctness run, not evidence of full training. **Reproduced checkpoint metric:** the saved weights were reevaluated; in this project that reevaluation happened in Colab, while the resulting records were audited locally.

The main conclusion should stay modest and precise: **“Our initial controlled comparison shows a prediction-quality gain from sparse conditional capacity at similar estimated forward matmul cost, accompanied by lower measured throughput. Whether decreasing balancing pressure adds value remains an open experimental question.”**

## 16. Sources used to prepare these notes

The primary requirements are the complete five-page milestone-instruction text you supplied in `Pasted text.txt`, including both rubrics and the hypothesis guidance. Research links appear beside their associated claims in Section 5 and the methods notes. The [public course schedule](https://sites.cc.gatech.edu/classes/AY2027/cs7643_fall/) supports the separately labeled planning dates, not a definitive resolution of the private submission deadline. Project facts come from the local source/configuration, frozen metadata, and audited Colab records listed in Section 12. The submitted proposal, private announcements, and actual Canvas template were not independently available.
