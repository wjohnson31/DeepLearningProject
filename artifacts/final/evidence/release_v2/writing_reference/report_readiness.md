# Final report evidence guide

The project is ready for manuscript writing after the checks recorded in
`artifacts/final/validation/final_acceptance.json`. The current report packet is
`artifacts/final/evidence/release_v2/`; the compact writing download is
`output/final_report_packet.zip`. Original results remain in `release_v1/`.
This closeout completes evidence preparation, not the manuscript or submission.

## Keep the report focused

The course requires an ICLR-format PDF with 6–8 main-text pages, an abstract of
at most 300 words, both authors, references, and a technical contribution table.
References and contributions do not count toward the main-text page limit.
See `docs/course/final_report_guidelines.md` for the complete rubric.

Use four substantive figures at most as the initial layout. Each is exported
as vector PDF and a PNG preview. Use `figure_captions.json` for the exact scope
and uncertainty definitions, then edit captions to fit the manuscript.

| Figure | Why it belongs | Report use |
| --- | --- | --- |
| `quality_cost_teaser` | States the central quality/runtime tradeoff with measured numbers | Introduction teaser; the rubric awards explicit credit for a teaser |
| `architecture` | Explains the shared decoder, sparse gate, and training objective | Method |
| `learning_curves` | Combines CE versus exposures and estimated forward work, with seed spread | Experiments; two panels, one figure |
| `routing_analysis` | Combines early/middle/final share illustrations and three-seed entropy trajectories | Balancing analysis; one figure |

The routing heatmaps use seed 0 to keep expert IDs interpretable within a run;
entropy curves use all three seeds. Every seed's raw counts, shares, maximum
share and inactive-expert counts are retained in the adjacent source CSVs.
The bands show **sample SD across seeds**, not confidence intervals. Do not
pool arbitrary expert identities across seeds and interpret them as shared
semantic roles.

Use three compact main tables: `tables/main_results.tex`,
`tables/architecture_ablation.tex`, and `tables/qualitative_examples.tex`.
Their CSV counterparts keep unrounded numbers and checkpoint provenance.
The paired-effects, fixed-window success/failure, data-split and contribution
tables are supporting material for writing; include their essential content
where it fits rather than inserting every table in the report. The LaTeX files
are `tabular` fragments using `booktabs`; wrap them in the template's table
environment and add captions/labels. Do not replace all essential evidence
with a supplement, since the course does not guarantee supplement review.

## Evidence for each required section

| Required content | Evidence in `release_v2/` or the repository |
| --- | --- |
| Abstract and headline metrics | `findings.md`, `report_outcomes.json`, `tables/main_results.csv`; write the abstract last |
| Question, success criteria and intended comparisons | `docs/final_protocol.md`; H1–H3 and the declared checkpoint policy |
| Related work and positioning | Verified primary sources below, `writing_reference/midterm_references.bib`, and the positioning note |
| Mathematical inputs, outputs and losses | `docs/final_protocol.md`, architecture figure, and frozen resolved configurations |
| Training/evaluation implementation and settings | `reproducibility.json`, `inputs/training_environment.json`, `inputs/resolved_configs/` |
| Data source, sizes, label distribution, preprocessing and bias | `data_summary.json`, `data_token_frequencies.csv`, `tables/data_splits.*` |
| Baselines, ablations and uncertainty | Main/architecture/paired tables, `aggregate_results.csv`, per-run development/test CSVs |
| Hypothesis conclusions and limitations | `findings.md`, `report_outcomes.json`, `comparisons.json` |
| Quality versus practical efficiency | Teaser, `profiling.csv`, `profiling_interpretation.json`, raw timings and traces under `inputs/profiling/` |
| Qualitative successes, failures and feasible fixes | Example/window tables, full `qualitative.json` pool, `error_analysis.csv` and findings |
| Team contributions | `contributions.json`, `tables/contributions.tex`; add actual manuscript-writing contributions after writing |
| Reproducibility and numerical traceability | `inputs/` snapshots, source CSVs, artifact manifest and final acceptance record |

## Conclusions supported by this study

- **H1:** Main MoE improves mean test perplexity from 12.4815 to 11.8769,
  approximately 4.8%, with all three seeds improving. Analytical active forward
  matmul cost is almost equal, while stored parameter counts differ.
- **H2:** Balanced MoE improves mean test perplexity from 12.0572 to 11.8769
  relative to no balancing, and has more uniform expert usage. No inactive
  experts were observed in full development evaluations in either control;
  the predicted reduction in persistent neglect is therefore not demonstrated.
- **H3:** Scheduled and strong-fixed balancing essentially tie on test
  (11.8711 versus 11.8769). Test direction favors the schedule slightly in each
  seed; development favors fixed balancing in each seed. The schedule beats
  the weak-fixed control. Its test-direction criterion is met, but a robust
  practical advantage over the strong-fixed setting is not established.
- **Cost:** Main MoE takes approximately 51.1 ms per update versus dense
  25.4 ms, with about 18% more peak allocated CUDA memory on this T4 benchmark.
  Similar analytical active work does not establish a runtime saving here.
- **Architecture:** Eight experts and top-2 routing look promising at seed 0;
  these exploratory results have no across-seed uncertainty estimate. Compare
  M2/M1, M3/M1, and M3/D2 as specified; a comparison of M3 against D1 alone
  does not establish an advantage at matched active compute.

Report mean and sample SD of **per-run PPL**, not `exp(mean CE)`. Paired effect
tables use matched seeds; a mean paired percentage and a ratio of two means
are slightly different summaries, so label the chosen one. Keep endpoint
primary and best-dev secondary. All best-dev selections occurred at step
5,000 here, so the two roles coincide in weights/results. There are 18 trained
models and 36 checkpoint-role test records, not 36 independent repetitions.

The qualitative excerpts are illustrations from six fixed prompts and 16 fixed
development windows per model. The same D1-ranked success/failure windows are
shown for every model. They establish observed repetition/context failures,
not a quantitative fluency ranking or semantic expert specialization. State
the greedy decoding rule, 64-token limit and rolling 128-token context.

## Related work: verified source connections

Primary paper pages and the relevant ST-MoE/Expert Choice full texts were checked
on December 4, 2026. These are positioning notes, not claims that this project
reproduces the papers' full architectures or reported large-scale speedups.

| Line of work | Primary reference and connection | Position of this study |
| --- | --- | --- |
| Attention backbone | [Vaswani et al., 2017](https://arxiv.org/abs/1706.03762) introduce the Transformer | Small causal decoder with a shared backbone across comparisons |
| Conditional capacity | [Shazeer et al., 2017](https://arxiv.org/abs/1701.06538) introduce a sparse gated expert layer | Controlled small-scale capacity/active-work comparison |
| Sparse Transformer routing | [Fedus et al., 2022](https://jmlr.org/papers/v23/21-0998.html) study simplified sparse routing and training | Four/eight experts, dropless token choice and full-softmax selected weights; no claimed implementation equivalence |
| Router stability | [Zoph et al., 2022](https://arxiv.org/html/2202.08906v2) discuss router z-loss and precision/stability | Retain z-loss in every MoE variant, including the zero-balancing control |
| Alternative routing | [Zhou et al., 2022](https://arxiv.org/abs/2202.09368) let experts choose tokens | This study uses token choice; expert choice is related work, not an implemented baseline |
| Small-model story setting | [Eldan and Li, 2023](https://arxiv.org/abs/2305.07759) introduce TinyStories | Frozen source-order subset, next-token CE/PPL and fixed examples; no GPT-4 fluency-grading reproduction |

The existing six-entry bibliography is copied into the writing packet. In the
manuscript, cite every used entry in text and remove unused bibliography entries
from the rendered references. Do not present these papers' published scores
as directly comparable baselines on this custom tokenizer/split/budget.

## Writing ownership and notes for William

William is writing sections 1 (Abstract), 2 (Introduction),
3 (Problem Formulation + Related Work), and 7 (Conclusion). Other section ownership and final integration
are not assigned by this record. The closeout derives presentations and checks
from the completed study; it does not add new training or test experiments.

| His section | Useful updates since the experimental handoff |
| --- | --- |
| 1. Abstract | Use three-seed mean test PPL: D1 12.4815 versus M1 11.8769 (about 4.8% lower). Pair the quality result with the practical cost: roughly twice the update latency and 18% more peak allocated CUDA memory. |
| 2. Introduction | The new `figures/quality_cost_teaser.pdf` supports the rubric's teaser requirement. Frame the question as quality from conditional capacity at nearly matched analytical active work; measured runtime does not improve. |
| 3. Problem Formulation + Related Work | Use the verified primary-source connections above and the frozen protocol's next-token formulation. Distinguish this small dropless token-choice implementation from large-scale sparse-model speed claims and unimplemented expert-choice routing. |
| 7. Conclusion | H1's quality prediction is supported; balancing improves quality/usage uniformity but no inactive experts were observed; the schedule essentially ties strong fixed balancing, with opposite development/test directions. Architecture comparisons are single-seed. Use `findings.md` for limitations and feasible future work. |

All asset paths in this table are relative to
`artifacts/final/evidence/release_v2/`. The main numerical results are unchanged;
the added value is complete report assets, uncertainty summaries, precise
interpretations and a section-to-evidence map.

## Remaining manuscript work

Write and edit the required sections, select the final examples, add captions
and citations, include both authors and actual writing contributions, compile
the ICLR PDF, and check the page/abstract limits and course rubric. Writing
ownership is recorded above; writing completion has not been recorded. Optional
codebase improvements are recorded in `docs/deferred_work.md`; none is a missing planned
result or a required report section.
