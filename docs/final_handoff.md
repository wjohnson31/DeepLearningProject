# Final project handoff for report writing

The frozen 18-cell study has completed training, held-out evaluation, CUDA
profiling and qualitative collection. The report closeout supplies the planned
statistics, uncertainty, routing presentation, tables, teaser and interpretations.
The manuscript has not been written or submitted by this workflow.

## Current packet and verification

Use `artifacts/final/evidence/release_v2/` and
[the report guide](report_readiness.md). The report packet is
`output/final_report_packet.zip`; its manifest covers all included files.
`artifacts/final/validation/final_acceptance.json` records the actual closeout
checks, test results and scope. Existing `release_v1/` is preserved unchanged.

There are 18 completed runs, each with 5,000 updates and 20,480,000 training
exposures. Both frozen checkpoint roles were evaluated for every run, yielding
36 test records at 200,064 target tokens each. All best-development selections
occurred at step 5,000, so the roles coincide in weights/results; they are not
independent training replicates. The core five variants have three seeds;
D2/M2/M3 are single-seed exploratory architecture comparisons.

The partner archive `handoff/final_person2_handoff (1).zip` contains 1,355 verified
payload files. A fresh extraction passed the complete evidence check,
regenerated development/test tables and figures, and loaded dense/MoE models
for small CPU/FP32 development samples. Those samples establish portability;
the saved T4/FP16 runs establish the reported scores and timings.

Frozen package SHA-256:
`0c6b3ccdebd2708f7fd3dcf619b13f14bae7de56c445e98f7bdeacc4337f3d63`.
Frozen metadata SHA-256:
`6f7ac8da8f4244be8bd887febb9b5c652aba14501b2a24c9bdfa759f75405809`.
The report work only changes scripts/documents/derived exports; training package
bytes, data, checkpoints, real test scores and selection rules are preserved.

## Read or regenerate

From the project root with the existing environment:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_final_report.py --check-only --output artifacts/final/evidence/release_v2
.\.venv\Scripts\python.exe scripts/validate_final_packet.py --stage complete --release artifacts/final/evidence/release_v2
.\.venv\Scripts\python.exe -m pytest --junitxml=output/report_closeout_tests.xml
```

Regenerate only into a new directory:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_final_report.py --output artifacts/final/evidence/release_v3
.\.venv\Scripts\python.exe scripts/prepare_final_report.py --check-only --output artifacts/final/evidence/release_v3 --package output/final_report_packet_v3.zip
```

The generator reads existing test evaluations and benchmark records. It does not
train, reselect checkpoints or score test targets. Its input reconciliation also
checks all 15,000 saved M6 alpha values against the zero-based schedule.

The new export carries raw-input snapshots, source tables, separate primary and
secondary roles, exact aggregate/paired statistics, four PDF/PNG report figures,
qualitative examples, data-token frequency counts, measured-cost interpretation,
contributions, bibliography and a course-requirement coverage map. See
`figure_captions.json` and `tables/` before selecting manuscript content.

## Fresh checkout or transfer

Git supplies code, documents and evidence. The separate partner ZIP supplies the
ignored frozen data and all final runs:

```powershell
.\.venv\Scripts\python.exe scripts/restore_final_handoff.py "handoff/final_person2_handoff (1).zip"
.\.venv\Scripts\python.exe scripts/prepare_final_report.py --check-only --output artifacts/final/evidence/release_v2
```

The restoration verifies payload hashes and refuses conflicting frozen files.
It does not replace repository source or evidence. Preserve the saved parent
attempts and original line endings. The older `handoff/final_person1_files.zip`
contains only Part A and does not replace the complete partner archive.

The report packet is designed for writing and inspection. Share current
repository changes plus the verified full handoff when transferring the full
training working copy. Rebuilding another multi-gigabyte duplicate is optional
engineering work under the user's report-focused scope.

## Conclusions and remaining work

Use `release_v2/findings.md` for exact H1?H3 conclusions, qualitative failures,
measured runtime, limitations and feasible future directions. Headline test PPL
is 12.4815 for D1 and 11.8769 for M1; the schedule essentially ties strong fixed
balancing; main MoE has roughly twice the update latency in this implementation.

All intended report evidence is supplied. Both authors still need to write,
edit, cite, format and submit the ICLR report and add actual manuscript-writing
contributions. William is writing sections 1 (Abstract), 2 (Introduction),
3 (Problem Formulation + Related Work), and 7 (Conclusion); see the report guide
for section-specific closeout notes. Other section ownership is not recorded.
Broader validator hardening
and production-code refactoring are documented in
[deferred work](deferred_work.md), not presented as missing experiment results.
