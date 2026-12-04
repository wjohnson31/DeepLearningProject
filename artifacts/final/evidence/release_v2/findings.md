# Evidence for the final report

Primary results use the frozen 5,000-update endpoint. Reported uncertainty is sample SD across three independent training seeds; it is not a confidence interval.

## H1: conditional capacity

M1 mean held-out test PPL is 11.876862 versus D1 12.481499. The mean paired relative change is -4.844%; paired CE change is -0.049683 +/- 0.009251 nats/token. All three seeds improve on both development and test. This supports the quality prediction at matched analytical active compute.

D1/M1 use 2,590,848/4,367,624 stored parameters and 5,505,024/5,508,096 estimated forward matmul FLOPs/token. More stored capacity at nearly equal estimated active work is the intended comparison; parameters and measured runtime are not matched.

## H2: balancing quality and utilization

Balanced M1 has test PPL 11.876862 versus no-balancing M4 12.057244; mean paired relative change -1.490%, paired CE change -0.015022 +/- 0.006023. All three seeds improve.

Endpoint normalized assignment entropy (mean across seeds) is M1/M4 0.9978/0.8623 in block 2 and 0.9949/0.9205 in block 4. Balancing yields more uniform usage. No expert is inactive in the recorded full development evaluations, so the predicted reduction in persistent neglect is not demonstrated. Low usage remains visible in the share and maximum-share source tables. Usage balance does not establish semantic specialization.

## H3: balancing schedule

M6 test PPL 11.871136 essentially ties strong-fixed M1 11.876862: mean paired change -0.0485%, paired CE change -0.000485 +/- 0.000660. Test direction slightly favors M6 in all three seeds, whereas development slightly favors M1 in all three seeds (mean CE delta +0.000520). M6 beats weak-fixed M5 (test PPL 12.015356; paired CE delta -0.012086 +/- 0.004553). The held-out directional criterion against both controls is met, but a robust practical advantage over strong fixed balancing is not established. Do not tune the schedule after inspecting test outcomes.

## Architecture comparisons

Use the seed-0 architecture table: M2/M1 isolates expert count (8 versus 4); M3/M1 changes top-k and active work; M3/D2 compares approximately matched active compute. These are exploratory single-seed observations with no sample SD, not established rankings. M2 gives the lowest observed seed-0 test PPL but also the highest measured runtime and allocated memory.

## Measured cost and trace inspection

On a T4/FP16, D1/M1 clean update latency is 25.414/51.053 ms: M1 is 2.009x slower and uses 1.176x peak allocated CUDA memory. Values include full optimizer updates at microbatch 16 and accumulation 2, after 20 warmups, over three blocks of 100 successful updates. Evaluation, checkpoint writing, setup and profiler instrumentation are excluded. This is allocated memory, not total GPU usage.

M1 exhibits additional router/indexing operations, more linear calls and more CUDA launches. These are consistent with implementation overhead, but are not an isolated causal attribution of the clean timing gap.
Inclusive CPU ranges and overlapping GPU events must not be added as a wall-clock decomposition. Use clean repeated benchmarks for speed claims.

## Qualitative successes and failures

The saved pool contains six fixed prompts for five seed-0 models and the same 16 predetermined development windows per model. The first fixed prompt provides a traceable repetition example: dense and MoE generations can loop despite lower average CE. The success/failure table uses D1's minimum/maximum CE within those fixed windows, then shows every model on those same windows. It is an illustration, not a separate random evaluation or fluency score. Repetition and loss of earlier context suggest evaluating longer context or a separately declared decoding protocol in future work; no penalty or model choice was changed using test scores.

## Interpretation limits

Three seeds and one synthetic English story domain support effect-size comparisons, not broad significance or generalization claims. Architecture ablations have one seed. The 128-token window, packed story boundaries, source-order subset and exact-only deduplication limit the setting. The full-softmax selected-gate convention differs from renormalized top-k gating. Runtime is specific to this implementation and T4; traces do not isolate every cause of overhead.

All best-development selections occurred at update 5,000, so endpoint and best-dev weights/results coincide here. The 36 test-role records cover 18 trained models, not 36 independent repetitions.
