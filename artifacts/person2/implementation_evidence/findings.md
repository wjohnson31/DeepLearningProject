# Milestone evidence

Packet purpose: **implementation-check**.

| Model | Status | Parameters | Exposures | Dev CE | Dev PPL | FLOPs/token | Tokens/s | GPU MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D1 | complete | 2,590,848 | 20,480,000 | 2.437512 | 11.444537 | 5,505,024 | 10028.3 | unmeasured |
| M6 | partial | 4,367,624 | 8,192 | 8.326878 | 4133.491782 | 5,508,096 | unmeasured | unmeasured |

The CSV and runs.json retain unrounded values and run/configuration identities. CE/PPL exclude routing penalties. Null timing/memory values are unmeasured.

## Comparison interpretation

Partial/synthetic runs in this packet demonstrate implementation behavior; they do not establish MoE or scheduling improvements.

No controlled completed-endpoint claim for this pair. Protocol differences: environment.device_name, trained_evaluation_exposures_within_prefix; budget/status and any matched-prefix metrics are in comparisons.json.

Expert-use figures summarize development assignments at the labeled checkpoints. Step 0 on learning curves is diagnostic initialization. The final-test split is unevaluated.
