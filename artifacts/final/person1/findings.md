# Part A development findings

All nine assigned final-study cells completed 5,000 successful updates and
20,480,000 token exposures on Tesla T4/FP16. The local importer verified 692
archive payloads without replacing source or frozen inputs. Acceptance passed;
all 18 endpoint/best development evaluations reproduced exactly, and the
Colab suite passed all 65 tests without skips. Real test inference remains
reserved for Part B.

The measurements below use the fixed 5,000-update endpoint and 200,064 dev
targets. Sources: [per-run results](collected_20261129T034950/results.csv),
[paired comparisons](collected_20261129T034950/preliminary_hypotheses.json),
[complete histories](collected_20261129T034950/runs.json), and
[dev reproduction](collected_20261129T034950/dev_reproduction.json).

## Replicated dense/reference comparison

| Model | Seeds | Dev CE mean +/- sample SD | Dev perplexity mean +/- sample SD |
| --- | --- | --- | --- |
| D1 dense | 0, 1, 2 | 2.440108 +/- 0.001402 | 11.474283 +/- 0.016086 |
| M1 fixed alpha 0.01 | 0, 1, 2 | 2.390012 +/- 0.008707 | 10.913905 +/- 0.095133 |

M1 improves CE in every paired seed: differences M1 minus D1 are
-0.059249, -0.040925, and -0.050112. Mean paired difference is -0.050095
with sample SD 0.009162. The arithmetic mean perplexity is 4.884% lower;
this percentage compares means, rather than averaging per-seed percentages.
Three seeds support a consistent observed effect but limited uncertainty
estimation; final inference remains subject to the frozen test evaluation.

## Seed-0 balancing and schedule comparisons

| Model | Balance policy | Dev CE | Dev perplexity |
| --- | --- | --- | --- |
| M1 | Fixed 0.01 | 2.382156 | 10.828220 |
| M4 | Zero balance, z-loss retained | 2.392952 | 10.945759 |
| M5 | Fixed 0.001 | 2.399283 | 11.015273 |
| M6 | Scheduled 0.01 to 0.001 | 2.382322 | 10.830019 |

M1 improves CE over M4 by 0.010796. M6 improves over M5 by 0.016961,
but is 0.000166 worse than M1: essentially tied in this seed. These results
do not establish an advantage for scheduling over strong fixed balancing.
William's remaining seeds are required before judging H2/H3 across seeds.

At the endpoint, M1 normalized assignment entropies are 0.9981 and 0.9960
in layers 2 and 4; M4's are 0.9701 and 0.9244. M4's largest shares are
37.33% and 39.14%, versus M1's 26.71% and 28.39%. Balancing improves
uniformity in this seed. Every expert receives assignments at every recorded
post-initialization dev evaluation in all six MoE runs; there is no observed
inactive-expert collapse or persistent zero-assignment neglect. Aggregate
usage alone cannot establish semantic specialization.

## Training and practical cost

All nine merged training histories contain steps 1 through 5,000 with no gaps,
nonfinite metrics, or FP16 overflow retries. All recorded dev CEs decrease
through step 5,000, so selected best and endpoint states coincide. There is no
observed dev overfitting within this budget; longer training was not tested.

M1 uses 4,367,624 stored parameters versus D1's 2,590,848 (68.58% more).
Analytical forward matmul cost is 5,508,096 versus 5,505,024 FLOPs per token
(0.056% higher). Mean measured training-update time is 260.53 versus 132.62
seconds (1.96 times as long). Similar active arithmetic therefore does not
deliver equal wall time in this implementation. Part B profiling should
explain this difference without equating the FLOP proxy with total execution.

The nine runs total 32.60 minutes of training updates and 34.84 minutes of
internal elapsed time. These scopes exclude setup, transfer, and later
analysis. The [resource plan](resource_plan.json) preserves the full remaining
matrix and a 25% estimate margin; no work was dropped automatically.

## Sequential takeover

William trains M4/M5/M6 at seeds 1 and 2, then D2/M2/M3 at seed 0.
Part B also supplies final statistical/routing analysis, profiling,
qualitative examples, checkpoint-role freeze, test evaluation, and the final
evidence package. No anomaly requiring a Part A rerun was found in this
review. Follow [the handoff guide](../../../docs/final_handoff.md) and
[roadmap](../../../MoE_Final_Roadmap.md); both authors split report writing
after project implementation.
