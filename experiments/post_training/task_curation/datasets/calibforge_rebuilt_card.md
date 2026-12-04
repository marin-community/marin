---
license: other
pretty_name: CalibForge V3 rebuilt (TaskCompendium)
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

# CalibForge V3, rebuilt as workspace-state tasks

TaskCompendium-format rebuild of the CalibForge cohort at repair revision 5: the
lowering is the SWE-importer shape, the agent works through the harness shell tool,
and grading receives the machine's final workspace. This cohort supersedes
`calibforge-v2-rebuilt`
(`open-athena/calibforge-v2-rebuilt-taskcompendium-20261203`), whose lowering never
advertised the shell capability and graded a plain-text answer: in the #105 control,
0 of 3,771 rollouts made a single tool call, 234 attempts failed the text-submission
gate, and four tasks crashed the host-side output-capture budget at grade time.

> **Private pending release.** This repository is private. It is used for training and
> auditability within Marin and is not a public dataset release; do not cite it as one.

> **Research artifact.** These tasks are training data for reinforcement learning on
> software agents. They are not a benchmark, they carry no leaderboard, and their
> graders are the original tasks' own verifiers, not a reviewed specification. Scores
> produced from them are not comparable across sources or over time.

## What changed from V2

| Change | Detail |
| --- | --- |
| Shell capability | `environment_requirements.capabilities` is `("shell", "filesystem")`, so the harness binds its shell tool and a rollout can act on the workspace (V2 bound no tool at all) |
| Answer contract | `answer_type` is `WORKSPACE_STATE` with `answer_path=None`: the answer is the machine's final workspace, not assistant text (V2's plain-text gate rejected 234 of #105's 3,771 attempts) |
| Workspace transfer | A collect command tars the agent's working directory on its own machine and a file artifact carries it into a fresh grading machine; the generated wrapper **replaces** the grading machine's freshly provisioned workspace with the agent's before running the verifier, so agent-side deletions propagate (30 tasks' tests assert a file's absence) |
| Output capture removed | `output_paths` is empty and the host-side capture never runs: the four tasks whose workspaces exceeded the capture's 1 MiB-per-file limit grade through the artifact path instead |
| Verifier stdout | The wrapper redirects the archive verifier's own output to `/logs/verifier/test-stdout.txt` (preserving its exit status) and emits its trailing 12 KiB after the receipt, so the pytest summary lands inside the grader command's 16 KiB head-capture where V2's apt-get noise consumed it (1,455 of 2,901 captured stdouts truncated) |
| Verifier timeout | The archive's own `task.toml [verifier] timeout_sec` replaces the lowering's flat 600 s default |
| Defect exclusions | Ten tasks from the #105 and v3 controls are excluded: six whose verifiers execute zero tests in the rebuilt environment (two bases ship no Python interpreter for pytest, two crash at collection, two run tests but write no CTRF report so the executed-test count cannot be recorded), one pre-solved task whose untouched workspace already grades 1.0, two whose verifiers run past their own declared 600 s timeout, and one that writes no CTRF report even under a working agent (32 tool calls, changed workspace, still no report) |
| Repair revision | `importer_revision` 5; recipe `calibforge_rebuild.py` in this repository |

The receipt semantics from V2 carry over with one addition: the archive's `tests/test.sh`
stages unmodified as `test.source.sh`; the generated `test.sh` wrapper runs it,
preserves its exit status, and writes `reward.json`
(`{"reward": <number>, "total": <CTRF summary.tests>, "report": <0|1>}`) beside the numeric
`reward.txt` only when that file parses as a JSON number — a crashed verifier stays a
`missing_reward` grading failure rather than a graded 0.0, and the CTRF count is read
without an interpreter so the python-free bases report their counts. The `report` flag
distinguishes a verifier that wrote no CTRF report (`report: 0`) from one whose tests ran
and executed zero of them, so an executed-test assertion never mistakes missing evidence
for a measured count.

Every task's own instruction, fixture bytes, file modes and verifier script are
preserved unchanged inside the wrapper. The rebuild changes the lowering, not the task.

## Provenance

| Field | Value |
| --- | --- |
| Upstream source | CalibForge V1, `smartie-continuation-20261016/calibforge` |
| Upstream revision | `6a6429ccba098e11ea9f6297a70cb43a34670c0f` |
| Admission set | V2's 1,357-task cohort minus the ten defect exclusions (the decontamination exclusion list is unrecoverable; the complement of the published cohort is the admission set) |
| Rebuild code | `experiments/post_training/task_curation/calibforge_rebuild.py` |
| Format | TaskCompendium task specs (one row per task) |

## Cohort

| Outcome | Count |
| --- | --- |
| Rebuilt | 1,347 |
| Excluded: verifier executes zero tests | 9 |
| Excluded: pre-solved (pristine 1.0) | 1 |
| Excluded: V1 complement | 848 |
| Deferred | 0 |

**Seven** distinct snapshot identities over digest-pinned bases; zero snapshot-build
failures.

## Qualification

The cohort ships no oracle solutions, so execution was qualified without one:

- **Lowering shape** — the shell capability binds (`resolve_shell_tool` returns a tool),
  the answer is the machine's final workspace carried through collect-and-artifact, the
  generated wrapper replaces the grading machine's provisioned workspace with the
  agent's, and the archive's own verifier timeout is honored. Each property is covered
  by the rebuild's execution tests.
- **Positive control** — passed (recorded on #12730): the no-op leg ran 50 stratified
  untouched workspaces through the full rollout engine with Daytona machines; 48/50
  graded exactly 0 with 491 executed tests recorded (CTRF-verified through the
  artifact path), zero pristine 1.0s, zero tool calls; the four output-capture
  RuntimeError tasks from #105 all graded through the artifact path. The policy leg
  (pinned Together GLM-5.3-Flash through the same harness) produced graded 1.0s with
  tool calls and byte-diffed workspaces on tasks the no-op leg graded 0; the auditor
  verified every 1.0 had tool calls, a changed workspace, and a no-op 0. The control's
  three holdouts (two verifier timeouts at the native budget, one no-CTRF under a
  working agent) are excluded above.
- **Reward contract** — unchanged from V2: JSON_METRICS-first with the NUMBER fallback;
  a verifier that writes no reward file leaves no receipt and the fallback reports the
  grading failure rather than a graded 0.0.

## License

The upstream CalibForge V1 tasks carry their own license and terms; this rebuild
inherits them and adds no new grant. Consult the upstream release at the pinned
revision before redistribution or commercial use. The rebuild code is Apache-2.0, as
with the rest of this repository.

## Contents

`tasks.parquet` holds one row per admitted task: `path` (the upstream task id) and
`lowered_task_spec` (the TaskCompendium spec the rollout consumes). The spec carries
the instruction as its context, the archived tests as verifier resources, the fixtures
as `all` resources, the pinned base image, the setup command that stages them, the
shell and filesystem capabilities, and the workspace-state answer contract with its
collect command and artifact.
