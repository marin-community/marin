---
license: other
pretty_name: Competitive Coding V2 (TaskCompendium)
tags:
- agentic
- reinforcement-learning
- taskcompendium
- competitive-programming
task_categories:
- text-generation
language:
- en
---

# Competitive Coding V2: the instruction and the grader agree

TaskCompendium repair of the competitive-coding cohort. This cohort supersedes
`open-athena/tasktrove-competitive-coding-v1-taskcompendium-20261112`, whose every
prompt demanded a ```python chat answer while the grader only ever ran
`python3 /app/solution.py` and never read the conversation — 70% of the audited
verified rows followed the instructed chat protocol and scored 0 regardless of
correctness (#12727).

> **Private pending release.** This repository is private. It is used for training and
> auditability within Marin and is not a public dataset release; do not cite it as one.

> **Research artifact.** These tasks are training data for reinforcement learning on
> software agents. They are not a benchmark, they carry no leaderboard, and their
> graders are the original tasks' own verifiers, not a reviewed specification. Scores
> produced from them are not comparable across sources or over time.

## What changed from V1

| Change | Detail |
| --- | --- |
| Instruction | the chat-answer protocol block (verbatim in 13,973/13,973 V1 rows, after the `---` separator) is dropped; the workspace contract — write `/app/solution.py`, the verifier runs each hidden case — is the only stated protocol |
| Multi-answer rejection | problems whose statement allows printing any of several correct outputs are rejected at conversion: exact line comparison grades one canonical answer, so such a task fails every valid alternative (1,694 rows, 12.1%) |
| Repair revision | `importer_revision` 3 on every row |

The grader, hidden cases, environment and fixtures are unchanged from V1.

## Provenance

| Field | Value |
| --- | --- |
| Parent cohort | `open-athena/tasktrove-competitive-coding-v1-taskcompendium-20261112` @ `5a7b7a75` |
| Upstream source | `laion__nemotron-gym-competitive-coding-v2` @ TaskTrove `02923004` |
| Repair code | `experiments/post_training/task_curation/datasets/tasktrove/competitive_coding_reconvert.py` |
| Format | TaskCompendium task specs (one row per task) |

## Cohort

| Outcome | Count |
| --- | --- |
| Re-published with the repaired instruction | 12,279 |
| Rejected: multi-answer problem with an exact-compare grader | 1,694 |
| V1 rows in | 13,973 |

## Validation (audit sample re-grade)

The 50-record audit sample (v2-mix-028) contains 31 records whose response is a
chat ```python answer — the instructed format that scored 0.0 for every one of them
as-run. Re-grading the same answer written to `/app/solution.py` through the shipped
grader, contract unchanged:

| Re-grade outcome | Records |
| --- | --- |
| Pass (reward 1.0, every hidden case) | 21 |
| Fail (reward 0.0, wrong solution) | 7 |
| Task rejected as multi-answer | 3 |
| No chat block in the response (file-writers and errors) | 19 |

The auditor's named false negatives behave exactly this way: the island-bridges
answer passes all 50 hidden cases; the alarm-clock problem states "If there are
multiple answers, you can print any" and is correctly rejected. A deliberately wrong
solution still scores 0.0.

## License

The upstream tasks carry their own license and terms; this repair inherits them and
adds no new grant. Consult the upstream release at the pinned revision before
redistribution or commercial use. The repair code is Apache-2.0, as with the rest of
this repository.

## Contents

`tasks.parquet` holds one row per kept task: `path` (the V1 task id) and
`lowered_task_spec` (the TaskCompendium spec the rollout consumes), with the repaired
instruction and `importer_revision` 3.
