# Final study protocol

The fixed study is defined by `configs/final/study.yaml` and [the final roadmap](../MoE_Final_Roadmap.md). Karan completes the nine Person 1 cells; William then completes the nine Person 2 cells. Both use Colab T4/FP16. Report writing is shared separately after the project work.

## Scope and ownership

| Variant | Setting | Seeds | Owner |
| --- | --- | --- | --- |
| D1 | Dense FFNs of width 768 | 0, 1, 2 | Karan |
| M1 | Four experts, top-1, fixed alpha 0.01 | 0, 1, 2 | Karan |
| M4 | Same MoE, alpha 0, z-loss retained | 0, 1, 2 | Karan: 0; William: 1, 2 |
| M5 | Same MoE, fixed alpha 0.001 | 0, 1, 2 | Karan: 0; William: 1, 2 |
| M6 | Same MoE, declining alpha | 0, 1, 2 | Karan: 0; William: 1, 2 |
| D2 | Dense FFN widths 768, 1536, 768, 1536 | 0 | William |
| M2 | Eight experts, top-1, fixed alpha 0.01 | 0 | William |
| M3 | Four experts, top-2, fixed alpha 0.01 | 0 | William |

There are no automatic calendar, runtime, or quota cutoffs. Resource estimates are informational. Reductions require an explicit human instruction and a plan amendment with `human_scope_decision.approved_by` and `human_scope_decision.instruction`. Missing runs remain missing; their absence never activates a fallback or reduces the planned budget.

The final study uses fresh runs. The completed milestone pair remains preserved in its original locations. This avoids combining source versions without a separate training-equivalence audit; no old checkpoint is resumed or overwritten.

## Task and objective

Inputs and one-position-shifted targets have shape `[B,128]`; logits have shape `[B,128,4096]`. The task is autoregressive next-token prediction. Pure CE is the mean negative log probability of target tokens; PPL is `exp(CE)`.

The decoder has four pre-normalized blocks, width 192, four attention heads, learned positions, tied token/output embeddings, GELU FFNs, and dropout 0.1. MoE replaces FFNs in zero-based layers `[1,3]`. Every token reaches exactly `k` experts with no dropping/capacity limit. Selected outputs retain their probabilities from the full expert softmax, without top-k renormalization.

For one MoE layer and microbatch containing `N` tokens, `E` experts, probabilities `p`, logits `r`, and top-k selections:

```text
f_i = assignments_i / (N*k)
P_i = mean_n p_ni
L_bal = E * sum_i f_i * P_i
L_z = mean_n (logsumexp_i r_ni)^2
L_train = CE + alpha(u) * mean_layers(L_bal) + 0.001 * mean_layers(L_z)
```

Microbatch objectives are averaged over the two accumulation steps. Router probabilities and auxiliary losses remain FP32 under FP16 autocast. M4 removes only balancing, retaining the z-loss. Dense models return zero auxiliary losses.

M6 uses `alpha(u) = 0.01 - 0.009*min(2*u/5000,1)`, where `u` counts successful zero-based optimizer updates. Thus completed log step 1 uses alpha 0.01, update index 1,250 uses 0.0055, and indices 2,500 through 4,999 use 0.001. Retries do not advance the schedule or batch order.

## Inputs and training

Reuse the frozen TinyStories data under `data/processed/tinystories_10m_bpe4096/`, metadata SHA-256 `6f7ac8da8f4244be8bd887febb9b5c652aba14501b2a24c9bdfa759f75405809`. Its original release/revision, license, whitespace normalization, exact deduplication, whole-story source-order selection and train-only tokenizer fit remain in metadata. EOS-separated packed windows can cross story boundaries; attention does not reset there. There is no augmentation.

| Split | Stories | Stored tokens | Windows | Predicted targets |
| --- | ---: | ---: | ---: | ---: |
| Train | 45,852 | 10,000,138 | 78,126 | 10,000,128 per full window traversal |
| Development | 1,047 | 200,143 | 1,563 | 200,064 per evaluation |
| Final test | 1,042 | 200,132 | 1,563 | 200,064 per evaluation |

Train for 5,000 successful updates with microbatch 16, accumulation 2 and context 128: 4,096 target exposures/update, 20,480,000 exposures/run. Exposures include repeated targets. All variants share the deterministic seed-specific order, AdamW groups, betas `(0.9,0.95)`, epsilon `1e-8`, weight decay 0.1, clipping 1.0, and LR warmup 200 to 0.001 followed by cosine decay toward 0.0001.

Every run retains a 200-update pilot with the original 5,000-update horizon, then resumes into a fresh attempt directory. Dev evaluations occur at 0, 200, 500, 1,000, ..., 5,000. Step 0 is diagnostic and cannot win checkpoint selection. The first minimum trained dev CE wins ties.

## Hypotheses and evaluation

H1 compares M1 with D1 at paired seeds: lower endpoint CE is the quality prediction. Verify matched analytical forward cost within 5%; speed and memory are independent outcomes.

H2 compares M1 with M4: lower endpoint CE, greater normalized aggregate expert-assignment entropy, and less persistent neglect. Evaluate quality and utilization predictions separately. Entropy is `-sum_i f_i*log(f_i))/log(E)` per layer over a whole evaluation, not entropy of a token's hard choice.

H3 compares M6 with both M1 and M5: the schedule must outperform both fixed coefficients to support its quality prediction. Inspect neglect separately. Three-seed comparisons use paired differences, individual values, mean and sample SD; seed-0 architecture ablations remain exploratory.

The primary checkpoint is the fixed 5,000-update endpoint (`last.pt`). The secondary checkpoint is the minimum-development-CE model (`best.pt`), selected without test. Preserve both roles and metrics. CE/PPL exclude routing losses, dropout is disabled, and NLL is summed over all evaluated targets before dividing.

Person 1 never scores real test targets. Before B5, William creates `artifacts/final/evaluation_freeze.json` with schema version 1, `root: ../..` relative to that file, protocol ID, selection policy, split `test`, precision `fp16`, target count 200064, data identity, and a `checkpoints` list. Each entry has `run_id`, `model_id`, `seed`, `role` (`endpoint` or `best_dev`), project-relative `path`, checkpoint-file `sha256`, canonical tensor `model_state_sha256`, and `step`. The guarded evaluator checks all identities before scoring. The endpoint must finish its configured horizon. File hashes and tensor-state hashes serve different purposes; best/last containers can differ while weights match.

## Cost and provenance

The forward matmul estimate counts two FLOPs per multiply-add in attention projections, square QK/AV, active FFNs, routers and the vocabulary head. It excludes backward, dispatch/indexing, activations, norm/softmax, embedding lookup and smaller operations. D1/M1 costs are 5,505,024/5,508,096 FLOPs/token; D2/M3 are 6,684,672/6,687,744. D2 matches active FFN computation, not stored parameters.

Strict groups separate seeds and architecture changes. Package byte hashes, data hashes, common settings and the actual numerical environment are checked before continuation. The first training runtime records package versions and hardware; the notebook preserves an exact package lock for the next person. A real implementation fix needs a documented version and regeneration of affected evidence, rather than resuming old training with changed source.

Raw updates are joined through saved parent lineage, preserving every attempt. Cumulative training time is not summed twice; memory uses the maximum across saved segments, and throughput retains its session scope. Tables preserve endpoint versus selected results and raw values. New Part B analysis scripts stay outside the frozen package.
