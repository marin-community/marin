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
| Rebuilt and admitted | 1,337 |
| Deferred | 732 |
| Excluded by the decontamination list | 115 |
| Excluded because its own setup fails | 1 |
| Excluded because its verifier fails or grades correct work at zero | 19 |
| Excluded because its untouched workspace already grades 1.0 | 1 |

**Seven** distinct snapshot identities — one shared offline bake per digest-pinned
base. Every task on a base runs that base's single image build, which unions the
grade-time needs of all the base's graders (see Qualification).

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
| `contrastive_solver/security_20260510_062946_005` | `verifier_failure: a source-text regex matches the docstring and requires the variable names expected_sig and signature_header, which the prompt does not state` |
| `contrastive_solver/system-administration_20260604_003113_009` | `verifier_failure: the test fails on the /lib/ substring of ldd output, so only a statically linked binary passes and the prompt does not ask for one` |
| `multi_solver/software-engineering_20260413_174325_011` | `verifier_failure: the test requires the cursor at (0, 0) on alternate-buffer entry, which the prompt does not state` |
| `contrastive_solver/software-engineering_20260606_172554_011` | `verifier_failure: the prompt says to reject unsafe archive members but the test requires extract() to raise` |
| `contrastive_solver/debugging_20260604_193056_003` | `verifier_failure: the reference vector (b'\x81\x02', -256) contradicts the task's own zigzag varint, which decodes 81 02 to -129, so passing requires a hard-coded special case` |
| `contrastive_solver/data-science_20260606_153537_006` | `verifier_failure: the test reads total revenue from column 1 while the prompt fixes no column order, so the specified platform,total_orders,total_revenue layout scores 0` |
| `contrastive_solver/software-engineering_20260508_161717_003` | `verifier_failure: the tests require that a resource returns to the pool after a user exception, a rule the prompt does not state` |
| `multi_solver/file-operations_20260414_211453_004` | `verifier_failure: the test requires dropping a fix when its GPRMC sentence is malformed while the GPGGA sentence at the same time is valid, a rule the prompt does not give` |
| `contrastive_solver/system-administration_20260611_210349_004` | `verifier_failure: borderline, the test requires ServerSoftware=RetroMuseum/1.0 on one caps.txt line while the prompt gives no caps.txt format and the model split the pair across the two stock keys` |
| `multi_solver/software-engineering_20260416_020953_009` | `pre_solved: the untouched workspace already grades 1.0` |

The nine rollout-check exclusions (rows 12 through 20) come from a 100-task GLM-5.3
rollout audit of the previous release: correct work graded 0 because of a requirement
the task text never states, and one reference vector that contradicts the task's own
protocol. A spec must fully describe the graded behavior, so these rows leave the
cohort.

## Qualification

The cohort ships no oracle solutions, so execution is qualified without one:

- **Payload preservation** — every file the native recipe copies appears in the
  rebuilt setup payload with identical bytes and mode.
- **Setup execution** — each task's own setup command runs in its base's shared
  offline bake image and reproduces the native recipe's files at their native
  destinations. A task whose recipe installed dependencies at build time folds those
  packages into the shared bake instead of its start-time setup.
- **Offline grading** — each base's image build executes every grade-time download
  its graders declare: the apt packages, the astral uv bootstrap, the pip packages of
  the system interpreter, and one warmed uvx tool environment per package combination
  (an in-region validation showed a warmed uvx environment reruns its exact command
  with machine network denied, and that a cold one fails). The five tb2 tasks whose
  tests need packages beyond the verifier base get dedicated venvs in the same image;
  their graders point at the venv's python. Grading runs with machine network denied,
  matching the Stage 6 controls, and fails closed when a grader still needs the
  network.
- **Verifier liveness** — `verify_empty_submissions` provisions each sampled task's
  `AgentMachine`, stages its resources, runs `setup_commands`, and grades the untouched
  machine in place via `grade_empty_in_agent_machine`, requiring exit code 0, reward
  below 1.0, and a positive CTRF executed-test count, with machine network denied.
- **Grader isolation** — on the tb2 verifier base the machine PATH drops
  `/opt/verifier/bin` and each task's setup makes the verifier tree read-only behind a
  private copy of the verifier environment (the task's dependency venv when it has
  one) that the agent's python3 resolves to, so the agent cannot change the
  interpreter the grader runs. An in-region probe confirmed the tb2 base ships no
  system Python and resolves `python3` into the verifier's interpreter tree, which is
  why the isolation copies it.

## License

The upstream CalibForge V1 tasks carry their own license and terms; this rebuild
inherits them and adds no new grant. Consult the upstream release at the pinned
revision before redistribution or commercial use. The rebuild code is Apache-2.0, as
with the rest of this repository.

## Contents

`tasks.parquet` holds one row per admitted task: `task_spec` (the TaskCompendium spec
the rollout consumes) and `task_sha256`. Each spec carries the instruction as its
context, the fixtures as `all` resources, and `environment_requirements.docker_build`:
the base's shared offline bake image, whose Dockerfile unions the base's graders'
grade-time downloads, plus `environment_requirements.setup_commands` that stage the
fixtures.

Graders run in place in the agent's machine (`placement=AgentMachine()`,
`answer_type=WORKSPACE_STATE`, `importer_revision="6"`) so system-state deliverables
outside the working directory remain visible to the verifier. Each task's archived
`test.sh` is staged as `/tests/test.source.sh` — byte-identical for every task except
the five tb2 dependency tasks, whose grader interpreter path points at their dependency
venv in the shared image — behind a `/tests/test.sh` wrapper that puts the verifier's
interpreter back on the grader PATH, preserves exit status, writes
`/logs/verifier/reward.json` with the numeric reward and its CTRF executed-test total
whenever the first line of `/logs/verifier/reward.txt` is a single number, and emits
the trailing 12 KiB of verifier stdout.
