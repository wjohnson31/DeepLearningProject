# Audited midpoint experiment results

Both D1 and M1 completed the planned **5,000 updates / 20,480,000 target-token exposures** on a Tesla T4 using FP16, seed 0, the same frozen TinyStories data/tokenizer, and the same optimizer, learning-rate horizon, and development-evaluation opportunities. Both selected checkpoints are at update 5,000. No protocol mismatch was found.

## Quality and cost

| Measurement | Dense D1 | Fixed-balancing MoE M1 |
| --- | ---: | ---: |
| Development CE (nats; excludes auxiliary losses) | 2.441404 | 2.382156 |
| Development perplexity | 11.489166 | 10.828220 |
| Stored trainable parameters | 2,590,848 | 4,367,624 |
| Analytical forward matmul FLOPs/token | 5,505,024 | 5,508,096 |
| Final-session profiled target tokens/s | 164,111.56 | 83,507.26 |
| Cumulative training-update time (seconds) | 124.69 | 246.71 |
| Peak CUDA allocated across saved training segments (MiB) | 237.85 | 278.42 |

M1 lowered CE by **0.059249 nats** and perplexity by **5.75%** in this seed. Its forward matmul FLOPs/token increased by only **0.0558%**, while stored parameters increased by **68.58%**. Measured M1 throughput was **50.88%** of D1's, and training-update time was **1.98 times** as long. This supports H1's quality prediction provisionally; it does not show a wall-clock speed advantage.

The FLOP estimate counts matrix multiplications in the whole model, including routing and selected experts. It excludes scalar operations, dispatch overhead, and backward computation. Similar forward matmul counts do not imply similar execution time; the measurements do not isolate individual causes of overhead.

Training seconds include the pilot and resumed segment, excluding development evaluation and checkpoint overhead. Do not add pilot training time again. Throughput describes the final resumed segment after 20 warmup updates. The automatically exported evidence table reports that segment's peak allocation (234.97/274.60 MiB); the table above takes the maximum over both pilot and continuation. Memory measures allocated tensors, not total GPU capacity or reserved memory.

## Expert use and validation

At update 5,000, M1's block-2 assignment shares were **26.71%, 22.09%, 24.87%, 26.32%**, with normalized entropy **0.9981**. Block 4 shares were **22.95%, 28.39%, 26.67%, 21.99%**, with entropy **0.9960**. All experts received assignments at every recorded development evaluation. Without the alpha-zero M4 control, this observation does not establish H2's causal balancing claim.

All **27 Colab tests passed**, including the CUDA FP16 test; none were skipped. The real-data M1 correctness check and two-update M6 CUDA/FP16 schedule/loss check passed. Full M6 training was not run, so H3 remains untested.

The local audit verified the original evidence manifest, all five saved source snapshots against local source, identical frozen data/code identities, complete update logs 1–5,000, parent continuation paths, learning-rate and loss accounting, routing conservation, and matched evaluation steps. Colab's selected-checkpoint reevaluations match both saved CE values exactly. The `.pt` files remain in Drive; no checkpoint inference was rerun locally. The final-test split remains unevaluated.

## Report assets and provenance

- [Exact results CSV](evidence/results.csv), [run/configuration records](evidence/runs.json), and [comparison audit](evidence/comparisons.json).
- [Learning curve](evidence/learning_curve.pdf), [M1 expert utilization](evidence/expert_utilization_M1.pdf), and [architecture figure](evidence/architecture.pdf), each also available as PNG.
- [Local validation record](validation.json), [Colab test results](checks/tests.xml), and complete merged raw training logs under `runs/D1/` and `runs/M1/`.

Original archive: `output/person2_results_20261105T024341018357Z.zip`, SHA-256 `8bdb7809abc0d573082dd660179c16f79952f5d7d427d29705acf730ea2b5f81`. It is retained unchanged; the extracted original packet remains beside it in `output/`. Curated logs join the pilot and continuation without duplicating updates; each run's `provenance.json` identifies both originals. Regenerated figures use D1/M1 labels and preserve the measured values.

To regenerate figures/tables into a new directory:

```powershell
.\.venv\Scripts\python.exe -m moe_transformer.evidence artifacts/person2/colab_results/runs/D1 artifacts/person2/colab_results/runs/M1 --output output/midpoint_evidence_regenerated
```

The experiment evidence needed for the roadmap's D1/M1 midpoint target is ready. Joint report writing, the course-format check, and submission remain. Repeated seeds, M4/M5 balancing controls, full M6, and later architecture ablations belong to the remaining project work.
