---
name: add-rl-task-source
description: Add, convert, or canonicalize an RL training task source in Marin's task curation catalog (`experiments/post_training/task_curation/datasets/`). Use when importing or repairing an RL dataset so its grader, execution environment, prompt, answer format, and controls sit at the lowest-overhead canonical TaskCompendium boundary. Pretraining datasets use `add-dataset`; evaluation benchmarks use `add-eval`.
---

# Add or canonicalize an RL task source

Follow [Task curation](../../../docs/references/task-curation.md),
[Dataset declarations](../../../experiments/post_training/task_curation/datasets/README.md),
and [TaskCompendium](../../../lib/taskcompendium/README.md) for schema,
pipeline wiring, and storage details. This skill defines the canonicalization
decisions and validation checks required when adding or repairing an RL source.

## Before writing code

1. Check whether the source already exists in
   `experiments/post_training/task_curation/datasets/` (including
   `unconverted.py` and `campaign_releases.py`) or in an open PR.
2. Pin the upstream dataset commit and exact file paths, and verify its license
   and `DataRestriction`. Stop and report if the source is gated or licensed in
   a way that blocks RL training use.
3. Inspect a representative sample of raw rows, beyond the schema or first row,
   to check prompt wording, file-delivery preambles, reference answer types,
   oracle/solution payloads, hidden verifier scripts, and third-party package
   imports.

## Canonicalize grader and environment placement

Place every task at the lowest-overhead tier in this ladder that preserves the
source's grading contract. Do not inherit a heavier sandbox from an upstream
archive (for example, a Dockerfile that only writes `/app/answer.txt`) when the
underlying task is pure text or lightweight Python.

1. **In-process `VerifyitGrader` (`placement=None`, no `grader=` on `CurationRecipe`).**
   Check `verifyit.candidate.supports_in_process(mode)` in the target checkout
   before choosing this tier. For example, use `McqExtraction.FINAL_CHOICE`
   for a boxed or labeled choice after reasoning.
   - For fractional IFEval rewards, check that `IfevalSpec` accepts
     `partial_credit=True`. For Litmus, check that `litmus` has a candidate
     grader. Keep the source grader if the checkout lacks the required behavior.
   - Never wrap an in-process `verifyit` mode in a `ScriptGrader` or attach
     `GraderMachine(environment=...)` / `grader=GRADER_PACKAGES`.
   - If a small, general option on a `verifyit` spec eliminates a custom
     `*_grade.py` script cleanly, add it in `lib/verifyit` rather than adding a
     new script grader.
2. **Host-side `VerifyitGrader(mode="judge")` (`placement=None`, no `grader=` on `CurationRecipe`).**
   `JudgeSpec` runs on the host through `JudgeConnection`, including
   deterministic pre-checks (`exact_gate`, `constraints`). Never attach
   `GraderMachine` or `GRADER_PACKAGES` to a pure `JudgeSpec` recipe.
3. **ShellSim (`CommandSemantics.SHELL_SIMULATOR` + `PackageSpec`).**
   Prefer over Docker or `packages_lock` when agent execution or grading needs
   only POSIX shell builtins, Python stdlib, and packages available in
   ShellSim's WASI wheel catalog (for example `pytest`, `numpy`, `scipy`,
   `sympy`).
   - Before using `VerifyitGrader` on ShellSim, verify that the target
     `taskcompendium.runtime` stages the verifier and its dependencies on
     `PackageSpec` machines. If it lacks runtime staging, use a grader
     environment that includes the verifier.
   - Check that any custom grader script avoids WASI-unsupported primitives
     (`multiprocessing` with `fork`, `signal.alarm`, `resource.setrlimit`,
     native compilers, raw sockets).
4. **Dedicated `GraderMachine` (`packages_lock` or minimal `Environment`).**
   Use only when grading needs native Linux processes, compiled toolchains
   (`COMPILER_GRADER_PACKAGES`), Lean/Mathlib (`LEAN_GRADER_PACKAGES` /
   `LEAN_KERNEL_GRADER_PACKAGES`), or packages outside ShellSim's catalog.
   - Keep `environment_requirements` on the task itself minimal; never attach
     `GRADER_PACKAGES` to a conversation task's agent environment.
5. **`AgentMachine`.**
   Reserve for stateful workspace or repository tasks (such as SWE or
   file-editing benchmarks) whose verifier must execute inside the agent's
   mutated filesystem.

## Prompt, `AnswerFormat`, and rejection hygiene

- **Strip sandbox delivery artifacts on conversation tasks.** Remove
  `/app/answer.txt`, `/app/response.txt`, heredoc shell instructions, and
  "You are a terminal agent" footers when lowering to direct assistant replies.
  Record every rewrite through `rewritten_task` / `NormalizationChange`.
- **Align `answer_format` with the prompt and grader.** Choose the concrete
  `AnswerFormat` (`PlainText`, `StatedFormat`, `Boxed`, `JsonAnswer`,
  `JsonValueAnswer`, `AnswerCall`, `FinalAction`) that matches the prompt's
  output contract. Use `StatedFormat` when the prompt text itself already
  mandates a format (so the runtime does not append a conflicting instruction),
  and avoid leaving default `PlainText()` on tasks whose prompt mandates a
  fixed wrapper unless the wrapper varies per row (in which case document the
  deferral, as in `datasets/litmus/tasks.py`).
- **Fail closed with typed rejections.** Reject missing inputs, broken keys,
  unsatisfiable schemas, or unsupported verifier revisions using
  `source_defect(...)` / `unsupported(...)` instead of silent fallbacks.
- **Keep private evidence out of public prompts.** Store upstream scripts or
  contracts under verifier/oracle resources for provenance without exposing
  hidden answers or labels in `context.events`.

## Controls, versioning, and documentation

- **Keep controls lightweight.** For in-process graders, return static `Reply`
  controls (`reference_reply`, `answer_reply`) rather than `OracleCommand`
  scripts that only echo a string to `/app/answer.txt`.
- **Bump recipe versions.** Increment `CurationRecipe.version` (or the source's
  version table entry) whenever converter logic, prompt rewrites, grader
  placement, or bundled scripts change; corpus identity does not hash Python
  converter code.
- **Update nearest docs.** Keep
  [datasets/README.md](../../../experiments/post_training/task_curation/datasets/README.md)
  in sync when adding a module or changing how a family grades.

## Validate

1. **Offline unit tests** under `experiments/post_training/task_curation/tests/`:
   - Assert the converted `TaskSpec` has the expected `grader` type and
     `placement` (`placement is None` for in-process and host-judge tasks).
   - Grade positive, negative, and empty submissions through `grade_task` for
     in-process tasks (or `run_controls(..., machines=None)`).
   - Cover typed `ImportRejection` paths for malformed or unsupported rows.
   - Follow `TESTING.md`: keep unit tests offline and do not add live ShellSim
     guest-interpreter acceptance tests to CI.
2. **Checks:** Run `./infra/pre-commit.py --all-files --fix` (or changed
   files), `uv run pyrefly check`, and `uv run --no-project infra/ci/run_tests.py`.
3. **Hand off:** Publish through `manage-pr`. If an LLM judge or custom grader
   has questionable calibration, follow `audit-grader`.
