---
name: add-rl-task-source
description: Add, convert, or canonicalize an RL training task source in Marin's task curation catalog (`experiments/post_training/task_curation/datasets/`). Use when importing or repairing an RL dataset so its grader, execution environment, prompt, answer format, and controls sit at the lowest-overhead canonical TaskCompendium boundary. Pretraining datasets use `add-dataset`; evaluation benchmarks use `add-eval`.
---

# Add or canonicalize an RL task source

Follow [Dataset declarations](../../../experiments/post_training/task_curation/datasets/README.md)
for the grader-placement ladder, prompt/format rules, and script-grader wiring;
[Task curation](../../../docs/references/task-curation.md) for declarations,
controls, and campaign modes; and
[TaskCompendium](../../../lib/taskcompendium/README.md) for `TaskSpec`,
`AnswerFormat`, and resource contracts. This skill adds the intake checks,
stopping rules, and validation steps an agent needs.

## Before writing code

1. Check whether the source already exists in
   `experiments/post_training/task_curation/datasets/` (including
   `unconverted.py` and `campaign_releases.py`) or in an open PR
   (`gh pr list --search <name>`).
2. Pin the upstream dataset commit and exact file paths, and verify its license
   and `DataRestriction`. Stop and report if the source is gated or licensed in
   a way that blocks RL training use.
3. Inspect a representative sample of raw rows, beyond the schema or first row,
   for prompt wording, file-delivery preambles, reference types, oracle
   payloads, hidden verifier scripts, and third-party imports.

## Implement

- Apply the placement ladder and prompt/format rules in
  [datasets/README.md](../../../experiments/post_training/task_curation/datasets/README.md#grader-placement-and-prompt-hygiene).
- Before selecting Tier 1 (in-process), verify
  `verifyit.candidate.supports_in_process(mode)` and any needed spec options
  (such as `IfevalAggregation.FRACTION` or `McqExtraction.FINAL_CHOICE`) in the
  target checkout.
- Before pairing `VerifyitGrader` with ShellSim (Tier 3), verify that
  `taskcompendium.runtime` stages `verifyit` and its dependencies on
  `PackageSpec` machines in the target checkout.
- Bump `CurationRecipe.version` (or the family version table entry) whenever
  conversion, prompt rewrites, grader placement, or bundled scripts change, and
  keep the family table in
  [datasets/README.md](../../../experiments/post_training/task_curation/datasets/README.md)
  in sync.

## Validate

1. **Offline unit tests** under `experiments/post_training/task_curation/tests/`:
   - Assert the converted `TaskSpec` has the expected `grader` type and
     `placement` (`placement is None` for in-process and host-judge tasks).
   - Grade positive, negative, and empty submissions through `grade_task` (or
     `run_controls(..., machines=None)` for in-process controls).
   - Cover typed `ImportRejection` paths for malformed or unsupported rows.
   - Follow `TESTING.md`: keep unit tests offline and do not add live ShellSim
     guest-interpreter acceptance tests to CI.
2. **Checks:** Run `./infra/pre-commit.py --changed-files --fix`,
   `uv run pyrefly check`, and `uv run --no-project infra/ci/run_tests.py`.
3. **Hand off:** Publish through `manage-pr`. If an LLM judge or custom grader
   has questionable calibration, follow `audit-grader`.
