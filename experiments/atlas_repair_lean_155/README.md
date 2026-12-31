# `#155` Lean cohort audit (`COORD-0705-atlas`)

Read-only in-region audit of the `#155` seed-pool Lean rows (`Goedel v3` and
`marcusm117/ProofNet-Verified (fuzzed)`) and of the Lean references they freeze,
against the toolchain `lean.Dockerfile` pins (`Lean 4.34.1`, Mathlib
`d13f23b7`). Nothing here runs on a workstation: every entry point is an Iris
CPU job step, and each writes its evidence to object storage.

| Module | Purpose |
| --- | --- |
| `pool_rows.py` | Read the `#155` pool parquet, select the Lean sources, and recover each row's grader kind, frozen contract (`prefix`, `statement`, `target`) and frozen statement file. |
| `image_toolchain.py` | Copy the pinned toolchain out of the grader image's layers, since the Mathlib cache hosts are unreachable from CoreWeave; canary-compile it. |
| `compile_references.py` | Compile frozen references exactly as the grader's first step does, and classify each outcome. |
| `pool_statements.py` / `statement_audit.py` | Compile the statement file each pool row freezes. |
| `cohort_audit.py` | Compile every reference of a pinned published cohort (`open-athena/seed155-*`), with each task's source evidence. |
| `dispositions.py` | Join the pool-row and cohort verdicts into one disposition per key: ready, rebuild, no grader, source defect, or unmatched. |
| `rollout_evidence.py` | Read the recorded rollouts of the cohorts: who graded what, and the grader's reason when a grade failed. |
| `live_evidence.py` | Read the campaign's per-key evidence parquet: each pool key's outcome and the harness's recorded error. |
| `show_report.py` | Print part of a written report from an in-region job, so evidence never has to be copied to a workstation. |

The audits answer one question: is the fault in the frozen reference (the source),
or in the reply (the teacher)? A reference that does not validate is the source's
defect, because `lean_grade.py` raises an infrastructure error before it reads an
answer, so no reply can be graded for that key at all.
