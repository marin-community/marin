---
license: other
pretty_name: Structured Outputs V2 (TaskCompendium, reply contract)
tags:
- reinforcement-learning
- taskcompendium
- structured-outputs
task_categories:
- text-generation
language:
- en
---

# Structured Outputs V2: the reply is the answer

TaskCompendium conversion of the nemotron-gym structured-outputs source at recipe
version 3. This cohort supersedes the native release the November 27 run consumed
(`tasktrove-native-structured-nop-qualified-image-pinned-20261127-v1`, 53,766
workspace-state tasks): those tasks demanded a terminal file write — "You MUST write
your XML document to `/app/answer.txt` by RUNNING A SHELL COMMAND" — while the run
executed them on a no-tool exact-chat path, so nothing could ever pass (#12718: 0/880
records passed, every reply scored 0 regardless of correctness).

> **Private pending release.** This repository is private. It is used for training and
> auditability within Marin and is not a public dataset release; do not cite it as one.

> **Research artifact.** These tasks are training data for reinforcement learning on
> software agents. They are not a benchmark, they carry no leaderboard, and their
> graders are the original tasks' own verifiers, not a reviewed specification. Scores
> produced from them are not comparable across sources or over time.

## What the repair changes

| Change | Detail |
| --- | --- |
| Answer contract | the reply is the answer: the file-delivery demand and the "Submitting your answer" footer are replaced by "Return your final answer in the assistant response"; the runtime writes the reply to the verifier's answer file |
| Schema rendering | the source's Python dict reprs — single quotes, `True`/`False`, mixed JSON fragments — are rewritten to the JSON they denote (8,332 rows, 16.5%; zero repr markers remain) |
| Judge grounding | the composition's grounding judge reads its reference through the repaired instruction, not the source's stale file-contract text (all 50,606 rows) |
| Missing-data convention | every instruction closes with the `__MISSING__` convention the grading schemas permit |

## Provenance

| Field | Value |
| --- | --- |
| Upstream source | `laion__nemotron-gym-structured-outputs-v4` @ TaskTrove `02923004` |
| Recipe | `experiments/post_training/task_curation/datasets/tasktrove/structured_outputs.py` version 3 |
| Format | TaskCompendium reply-contract tasks (one envelope row per task) |

## Cohort

| Outcome | Count |
| --- | --- |
| Released | 50,606 |
| Rejected: null grader (schema checks nothing) | 2,438 |
| Rejected: unsupported schema variant | 523 |
| Rejected: unsatisfiable schema | 302 |
| Rejected: reviewed defect | 1 |
| Source rows in | 53,870 |

## Validation (audit sample re-grade)

The 880-record audit sample's stored replies, written to the verifier's answer file and
graded through the shipped composed grader (format gate, then the grounding judge over
the campaign's substitute judge profile):

- The audit's named false negative (`ed82bab5…`, schema-valid XML in the reply) now
  **passes the format gate** (reward 1.0, 47 required names present) — as-run it scored
  0.0 with empty diagnostics because no tool channel ever wrote the file.
- All 846 mapped records receive real verdicts: 844 fail the format gate with
  informative diagnostics (parse_error 445, schema_violation 162, missing_columns 45,
  missing_elements 31, …) — the as-run replies were composed for a chat protocol that
  was never graded.
- Two records pass the format gate and reach the judge; both score 0 because their
  answers omit values their documents state. A grounded control for one of those same
  tasks — every fact taken from its document, `__MISSING__` for the values the document
  does not state — scores **1.0** through the same composed grader, and a contradicted
  copy of the control scores **0.0**. The cohort's reward is reachable and the judge
  discriminates; the control graders are recorded in `evidence/grounded-control.json`
  (`zai-org/GLM-5.3-Flash` through Together, temperature 0).

## SAMPLE QA

100 released rows reviewed by the repair's agent (deterministic sample, plus 12 full
instruction reads across the JSON/YAML/XML families): no converter-level findings.

## License

The upstream tasks carry their own license and terms; this conversion inherits them and
adds no new grant. The conversion code is Apache-2.0, as with the rest of this
repository.

## Contents

`tasks.parquet` holds one row per released task: `path` (the task id) and
`lowered_task_spec` (the TaskCompendium envelope the rollout consumes: the reply-contract
task, no agent machine, and the grader machine shape).

`evidence/release-manifest.json` records the release census and a per-task outcome:
50,606 rows carry the delivery rewrite, the 8,332 schema-repaired rows carry both that
rewrite and the schema-text repair, and every released row records the judge-reference
repair.
