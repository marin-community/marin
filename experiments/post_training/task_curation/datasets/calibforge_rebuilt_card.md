---
license: other
pretty_name: CalibForge V1 rebuilt (TaskCompendium)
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

# CalibForge V1, rebuilt for a bounded snapshot budget

TaskCompendium-format rebuild of the CalibForge V1 cohort, published so the RL data
Atlas points at a converted artifact rather than at the deprecated native release.

> **Private pending release.** This repository is private. It is used for training and
> auditability within Marin and is not a public dataset release; do not cite it as one.

> **Research artifact.** These tasks are training data for reinforcement learning on
> software agents. They are not a benchmark, they carry no leaderboard, and their
> graders are the original tasks' own verifiers, not a reviewed specification. Scores
> produced from them are not comparable across sources or over time.

## Provenance

| Field | Value |
| --- | --- |
| Upstream source | CalibForge V1, `smartie-continuation-20261016/calibforge` |
| Upstream revision | `6a6429ccba098e11ea9f6297a70cb43a34670c0f` |
| Decontamination | curated exclusion list from #10832 (115 tasks) |
| Rebuild code | `experiments/post_training/task_curation/calibforge_rebuild.py` |
| Format | TaskCompendium task specs (one row per task) |

The upstream cohort names its own prebuilt registry image in every task's `task.toml`,
so a run provisions 2,205 snapshots. This rebuild lowers each task onto a fixed,
digest-pinned base set and stages its fixtures through the task resources and
`environment_requirements.setup_commands` that the rollout runner executes.

Every task's own instruction, fixture bytes, file modes and verifier are preserved. The
rebuild changes the environment and the staging mechanism, not the task.

## Cohort

| Outcome | Count |
| --- | --- |
| Rebuilt and admitted (including 8 verifier-dependency image bakes) | 1,346 |
| Deferred | 732 |
| Excluded by the decontamination list | 115 |
| Excluded because its own setup fails | 1 |
| Excluded because its verifier fails to produce a CTRF receipt within budget | 10 |
| Excluded because its untouched workspace already grades 1.0 | 1 |

**Fifteen** distinct snapshot identities — the seven digest-pinned registry bases plus
the eight verifier-dependency image builds — measured through the production path
(`shellbox.snapshot_request_for_spec` / `snapshot_name` with rollout's `machine_spec`)
over all 1,346 published specs; zero measurement failures and zero tasks refused by
`check_execution_requirements`.

### Deferred tasks, by reason

| Reason | Count |
| --- | --- |
| Unsupported `RUN` step | 615 |
| Multi-stage pipeline | 64 |
| Environment too large for the normalized shape | 18 |
| Machine shape larger than 2 CPU / 4 GiB / 10 GiB | 17 |
| Dynamic `COPY` source | 8 |
| Unsupported `COPY` flags | 6 |
| Heredoc | 2 |
| Unreadable instruction | 1 |
| Missing source file | 1 |

Within the unsupported `RUN` steps: python3 build scripts 220, verifier interpreters 51,
`uv` 40, `gcc` 32, `useradd` 24, `cd` 23, and others. A step the lowering cannot
express defers the task instead of approximating it, because running a task in an
environment other than the one it specifies is not admissible.

### Excluded tasks

| Task | Reason |
| --- | --- |
| `contrastive_solver/software-engineering_20260507_093408_007` | `setup_failure: segfault during pip install, reproducible at 1 worker` |
| `contrastive_solver/mathematics_20260507_170244_001` | `verifier_failure: tests run but the archive verifier writes no CTRF report` |
| `contrastive_solver/model-training_20260604_144210_001` | `verifier_failure: tests crash at collection, no module named torch` |
| `contrastive_solver/software-engineering_20260603_181444_011` | `verifier_failure: tests crash at collection, no module named table_format` |
| `contrastive_solver/system-administration_20260420_020307_002` | `verifier_failure: tests run but the archive verifier writes no CTRF report` |
| `contrastive_solver/system-administration_20260606_172554_003` | `verifier_failure: verifier base ships no Python interpreter for pytest` |
| `contrastive_solver/system-administration_20260610_111702_001` | `verifier_failure: verifier base ships no Python interpreter for pytest` |
| `contrastive_solver/software-engineering_20260509_154924_024` | `verifier_failure: the archive verifier runs past its own declared 600 s timeout` |
| `multi_solver/software-engineering_20260416_020953_023` | `verifier_failure: the archive verifier runs past its own declared 600 s timeout` |
| `contrastive_solver/system-administration_20260604_194036_001` | `verifier_failure: tests run but the archive verifier writes no CTRF report` |
| `contrastive_solver/data-processing_20260503_182123_004` | `verifier_failure: tests run but the archive verifier writes no CTRF report` |
| `multi_solver/software-engineering_20260416_020953_009` | `pre_solved: the untouched workspace already grades 1.0` |

## Qualification

The cohort ships no oracle solutions, so execution is qualified without one:

- **Payload preservation** — every file the native recipe copies appears in the
  rebuilt setup payload with identical bytes and mode (1,346 of 1,346 pass).
- **Setup execution** — each task's own setup command runs in its declared base image
  and reproduces the native recipe's files at their native destinations.
- **Verifier liveness** — `verify_empty_submissions` provisions each sampled task's
  `AgentMachine`, stages its resources, runs `setup_commands`, and grades the untouched
  machine in place via `grade_empty_in_agent_machine`, requiring exit code 0, reward
  below 1.0, and a positive CTRF executed-test count. The eight tasks whose archived
  verifier installs packages at grade time carry those packages pinned in their
  `environment_requirements.docker_build` image build instead, so grading works under
  the denied machine network the qualification and Stage 6 controls use. The
  TaskCompendium pipeline controls grade the same way. In
  the stratified `US-EAST-02A` sample across all 7 bases, 43 of 43 retained tasks returned
  `negative_verdict` with reward 0.0 and 389 executed tests recorded via CTRF receipts
  (0 infrastructure errors, 0 verifier errors, 0 pre-solved; the 1 no-CTRF task found in
  the 44-task sample, `contrastive_solver/data-processing_20260503_182123_004`, is
  excluded above).
- **Verifier-dependency liveness, offline** — each of the eight image-baked tasks was
  provisioned from its build recipe, its packages checked installed in the verifier
  interpreter, and an empty attempt graded with machine network denied: 8 of 8 returned
  `negative_verdict` with reward 0.0, exit code 0, and executed tests recorded.

## License

The upstream CalibForge V1 tasks carry their own license and terms; this rebuild
inherits them and adds no new grant. Consult the upstream release at the pinned
revision before redistribution or commercial use. The rebuild code is Apache-2.0, as
with the rest of this repository.

## Contents

`tasks.parquet` holds one row per admitted task: `path` (the upstream task id) and
`lowered_task_spec` (the TaskCompendium spec the rollout consumes). Each spec carries
the instruction as its context, the fixtures as `all` resources, the pinned base image,
and `environment_requirements.setup_commands` that stage fixtures and (for eight tasks
whose archived `test.sh` declares grade-time installs) pre-install verifier Python
dependencies.

Graders run in place in the agent's machine (`placement=AgentMachine()`,
`answer_type=WORKSPACE_STATE`, `importer_revision="6"`) so system-state deliverables
outside the working directory remain visible to the verifier. Each task's archived
`test.sh` is staged unmodified as `/tests/test.source.sh` behind a `/tests/test.sh`
wrapper that preserves exit status, writes `/logs/verifier/reward.json` with the
numeric reward and its CTRF executed-test total whenever the first line of
`/logs/verifier/reward.txt` is a single number, and emits
the trailing 12 KiB of verifier stdout.
