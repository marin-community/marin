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
prompt demanded a fenced Python answer in chat while the grader only ever ran
`python3 /app/solution.py` and never read the conversation — 70% of the audited
verified rows followed the instructed chat protocol and scored 0 regardless of
correctness (#12727).

> **Private pending release.** This repository is private. It is used for training and
> auditability within Marin and is not a public dataset release; do not cite it as one.

> **Research artifact.** These tasks train software agents through reinforcement
> learning. They use the original verifiers and have no leaderboard or reviewed
> grading specification. Scores are specific to each source and cohort version.

## What changed from V1

| Change | Detail |
| --- | --- |
| Instruction | the chat-answer protocol block (verbatim in 13,973/13,973 V1 rows, after the `---` separator) is dropped; the workspace contract — write `/app/solution.py`, the verifier runs each hidden case — is the only stated protocol |
| Multi-answer rejection | problems whose statement promises any of several correct outputs are rejected at conversion: exact line comparison grades one canonical answer, so such a task fails every valid alternative (1,678 rows, 12.0%) |
| Repair revision | `importer_revision` 4 on every row |

The rejection reads an output clause that is not negated: "If you cannot find any
arrangement, print -1" and "do not print any spaces" describe the operation, not a
choice among answers, and stay in the cohort. Of the 1,694 rows the previous rule
rejected, 16 were such negated clauses (0.9%); a 30-row hand-checked sample of the
1,678 rejects found every one promising several valid outputs, and the narrowed rule
rejects no row the previous rule kept.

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
| Re-published with the repaired instruction | 12,295 |
| Rejected: multi-answer problem with an exact-compare grader | 1,678 |
| V1 rows in | 13,973 |

## Validation (audit sample re-grade)

In the 50-record audit sample (v2-mix-028), 31 responses followed the instruction
to submit a fenced Python answer in chat. All 31 scored 0.0 as run. The audit
re-graded the same answers as `/app/solution.py` files with the shipped grader.

| Re-grade outcome | Records |
| --- | --- |
| Pass (reward 1.0, every hidden case) | 22 |
| Fail (reward 0.0, wrong solution) | 6 |
| Task rejected as multi-answer | 3 |
| No chat block in the response (file-writers and errors) | 19 |

The island-bridges answer passes all 50 hidden cases. The filter rejects the
alarm-clock problem, which says "If there are multiple answers, you can print
any." A deliberately wrong solution still scores 0.0.

## License

The upstream tasks carry their own license and terms; this repair inherits them and
adds no new grant. Consult the upstream release at the pinned revision before
redistribution or commercial use. The repair code is Apache-2.0, as with the rest of
this repository.

## Contents

`tasks.parquet` holds one row per kept task: `path` (the V1 task id) and
`lowered_task_spec` (the TaskCompendium spec the rollout consumes), with the repaired
instruction and `importer_revision` 4.
