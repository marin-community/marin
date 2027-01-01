---
name: add-rl-task-source
description: Add or canonicalize an RL training task source in experiments/post_training/task_curation/datasets/. Pretraining uses add-dataset; evals use add-eval.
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
- Register every new dataset module's `sources()` in `all_sources()`
  (`experiments/post_training/task_curation/sources.py`).
- Bump `CurationRecipe.version` (or the family version table entry) whenever
  conversion, prompt rewrites, grader placement, or bundled scripts change.

## Validate

1. **Offline unit tests** under `experiments/post_training/task_curation/tests/`:
   - Assert the converted `TaskSpec` has the expected `grader` type and
     `placement` (`placement is None` for in-process and host-judge tasks), and
     that `verify_task` passes.
   - Grade positive, negative, and empty submissions through `grade_task`, or
     `run_controls(task, controls=..., machines=None)` for non-judge in-process
     controls (`controls` is keyword-only, and `run_controls` raises
     `ValueError` for judge tasks when `judge_connection=None`).
   - Cover typed `ImportRejection` paths for malformed or unsupported rows.
   - Run `test_catalog.py` and `test_source_declaration.py` alongside the family
     tests.
   - Keep unit tests offline (`TESTING.md`).
2. **Local smoke conversion:** Run a `--mode quick --run` pass through
   `experiments.post_training.task_curation.driver` on the added or changed
   source (see [local conversion loop](../../../experiments/post_training/task_curation/README.md#local-conversion-loop)).
   When a source ships no golden oracle solutions, follow
   [sources without oracle solutions](../../../docs/references/task-curation.md#sources-without-oracle-solutions).
3. **Checks:** Run `./infra/pre-commit.py --changed-files --fix`,
   `uv run pyrefly check`, and `uv run --no-project infra/ci/run_tests.py`.
4. **Hand off:** Publish through `manage-pr`. If an LLM judge or custom grader
   has questionable calibration, follow `audit-grader`.
