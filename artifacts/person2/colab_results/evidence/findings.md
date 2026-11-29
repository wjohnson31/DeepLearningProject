# Milestone evidence

Packet purpose: **experiment**.

| Model | Status | Parameters | Exposures | Dev CE | Dev PPL | FLOPs/token | Tokens/s | GPU MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D1 | complete | 2,590,848 | 20,480,000 | 2.441404 | 11.489166 | 5,505,024 | 164111.6 | 235.0 |
| M1 | complete | 4,367,624 | 20,480,000 | 2.382156 | 10.828220 | 5,508,096 | 83507.3 | 274.6 |

The CSV and runs.json retain unrounded values and run/configuration identities. CE/PPL exclude routing penalties. Null timing/memory values are unmeasured.

## Comparison interpretation

Matched completed-budget MoE minus D1 CE: -0.059249. This is single-seed evidence, not a robustness claim.

Expert-use figures summarize development assignments at the labeled checkpoints. Step 0 on learning curves is diagnostic initialization. The final-test split is unevaluated.
