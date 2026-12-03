---
license: other
pretty_name: CalibForge V2 rebuilt (TaskCompendium)
tags:
- agentic
- reinforcement-learning
- taskcompendium
- calibforge
task_categories:
- text-generation
language:
- en
---

# CalibForge V2, rebuilt with verifier execution receipts

TaskCompendium-format rebuild of the CalibForge V1 cohort at repair revision 4: the
file-delivery defect is fixed and every verifier reports a structured executed-test
count. This cohort supersedes `calibforge-v1-rebuilt`
(`open-athena/calibforge-v1-rebuilt-taskcompendium-20261111`), whose grader argv
pointed at `/tests/test.sh` while the runtime staged the verifier at
`/tests/tests/test.sh` — every graded episode exited 127 before any test ran.

> **Private pending release.** This repository is private. It is used for training and
> auditability within Marin and is not a public dataset release; do not cite it as one.

> **Research artifact.** These tasks are training data for reinforcement learning on
> software agents. They are not a benchmark, they carry no leaderboard, and their
> graders are the original tasks' own verifiers, not a reviewed specification. Scores
> produced from them are not comparable across sources or over time.

## What changed from V1

| Change | Detail |
| --- | --- |
| Verifier staging | the archive's `tests/test.sh` is staged unmodified as `test.source.sh`; the generated `test.sh` wrapper runs it, preserves its exit status, and writes the reward receipt |
| Executed-test receipts | when the archive's `reward.txt` parses as a JSON number, the wrapper writes `reward.json` (`{"reward": <number>, "total": <CTRF summary.tests>}`) beside the numeric `reward.txt`; the reward contract is JSON_METRICS-first with the NUMBER fallback. A verifier that writes no reward file leaves no receipt, so the fallback reports the grading failure (`missing_reward`) rather than a graded 0.0, and an unparseable reward reaches the fallback's `invalid_reward` instead of being replaced by zero. The executed-test count is read from the CTRF report without an interpreter, so the three pinned bases that ship no `python3` report their counts too |
| Repair revision | `importer_revision` 4; recipe `calibforge_rebuild.py` in this repository |

Every task's own instruction, fixture bytes, file modes and verifier script are
preserved unchanged inside the wrapper. The rebuild changes staging and receipts,
not the task.

## Provenance

| Field | Value |
| --- | --- |
| Upstream source | CalibForge V1, `smartie-continuation-20261016/calibforge` |
| Upstream revision | `6a6429ccba098e11ea9f6297a70cb43a34670c0f` |
| Admission set | V1's published 1,357-task set (the decontamination exclusion list is unrecoverable; the complement of the published cohort is the admission set) |
| Rebuild code | `experiments/post_training/task_curation/calibforge_rebuild.py` |
| Format | TaskCompendium task specs (one row per task) |

Every task's own instruction, fixture bytes, file modes and verifier are preserved. The
rebuild changes the environment and the staging mechanism, not the task.

## Cohort

| Outcome | Count |
| --- | --- |
| Rebuilt | 1,357 |
| Deferred | 0 |
| Excluded (V1 complement) | 848 |

**Seven** distinct snapshot identities over digest-pinned bases; zero snapshot-build
failures.

## Qualification

The cohort ships no oracle solutions, so execution was qualified without one:

- **Delivery** — the verifier runs at the path the grader argv reads: the revision-3
  run's 76 of 76 sampled tasks graded with verifier exit 0 (V1 exited 127 on every
  graded row), and revision 4 changes only the wrapper's receipt-writing logic.
- **Verifier liveness with receipts** — each sampled task's verifier runs in a real
  sandbox against the untouched workspace. For revision 4, a 47-of-76 sample was
  graded before the run was stopped by directive: 44 negative verdicts with
  structured executed-test counts of 1–37 tests (388 tests total), reward 0.0,
  verifier exit 0, no infrastructure error; one `unverified_execution` (the known
  non-CTRF verifier family); two machine-level timeouts that the revision-3 run had
  graded as negative verdicts and that were not retried by directive. The
  receipt-writing logic itself is covered by the wrapper's execution tests (crash
  writes no receipt, `1.0` passes through, `nan` writes no receipt, the CTRF count
  reads without an interpreter, a missing CTRF reports total 0).
- **Reward contract** — every sampled grader wrote the JSON receipt beside the numeric
  reward file; the composition reads JSON_METRICS first. A verifier that writes no
  reward file leaves no receipt, and the fallback reports the grading failure rather
  than a graded 0.0.

## License

The upstream CalibForge V1 tasks carry their own license and terms; this rebuild
inherits them and adds no new grant. Consult the upstream release at the pinned
revision before redistribution or commercial use. The rebuild code is Apache-2.0, as
with the rest of this repository.

## Contents

`tasks.parquet` holds one row per admitted task: `path` (the upstream task id) and
`lowered_task_spec` (the TaskCompendium spec the rollout consumes). The spec carries
the instruction as its context, the archived tests as verifier resources, the fixtures
as `all` resources, the pinned base image, and the setup command that stages them.

