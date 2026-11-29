# Milestone implementation progress

Status as of November 4, 2026. Intensive experiments run in Colab.

| Component | Status | Evidence |
| --- | --- | --- |
| Frozen data/tokenizer | Complete and recovered | `data/processed/tinystories_10m_bpe4096/`; import hashes verified. |
| Trained D1 baseline | Complete; original result reproduced locally | `artifacts/person1/baseline_results.json`, `output/person1_local_verification.json`, `artifacts/person2/dense_regression.json`. |
| Sparse dispatch and gate gradients | Validated on CPU and CUDA | `model.py`, `tests/test_moe.py`, `colab_results/checks/m1_real_data_checks.json`. |
| Balancing and router z-loss | Validated on CPU and CUDA | Closed-form tests and separate loss accounting checked across all 5,000 M1 updates. |
| M6 schedule wiring | Implemented and exercised | CPU and CUDA/FP16 two-update smoke checks; not a method-quality result. |
| CUDA/FP16 validation | Complete | `colab_results/checks/tests.xml`: 27 passed, none skipped; GPU M1 checks and M6 trainer smoke passed. |
| Matched GPU D1/M1 trials | Complete | Tesla T4/FP16, seed 0, 5,000 updates and 20,480,000 target exposures each; selected checkpoint CE reproduced in Colab. |
| Full M6/control trials | Deferred/optional | M6 full training is disabled by default; controls/repetitions remain future work. |
| Expert-use and compute instrumentation | Implemented | `routing_stats.py`, evaluator output, runtime FLOPs, utilization plots. |
| Figures/tables | Trained comparison exported and audited | `colab_results/evidence/`; architecture, D1/M1 learning curves, M1 utilization, exact CSV/JSON, and protocol checks. |
| Final report | Pending joint writing | The completed single-seed comparison and measured GPU costs are ready in `colab_results/summary.md`. |

M1 achieved development CE **2.382156** / perplexity **10.828220**, versus D1's **2.441404** / **11.489166**: 5.75% lower perplexity in this seed. Its analytical forward matmul cost is 0.0558% higher, but measured final-session throughput is 83,507 versus 164,112 tokens/s, and cumulative training time is 246.71 versus 124.69 seconds. The result supports H1 provisionally; repeated seeds and H2/H3 controls remain pending. The final-test partition remains unevaluated.

Next: write the midpoint report jointly using the audited evidence. No additional training is needed for the roadmap's D1/M1 experiment target. Keep all checkpoint/parent attempt directories in Drive; full M6 and control experiments remain later work.
