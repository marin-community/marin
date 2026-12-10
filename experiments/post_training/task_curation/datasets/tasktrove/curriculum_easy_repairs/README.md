# Curriculum-easy grader repairs

The patches apply to individual task directories extracted from
`DCAgent/exp_rpt_curriculum-easy`, `tasks.parquet` SHA-256
`ec3051aeabf6fd70346c87ae5e901fe41b24a496b0b5806d0992c63e5a2ffa57`.
They are local source repairs and fixtures; they do not publish a dataset or
change a deployed grader.

## Rebuild the candidate

From this directory, run `uv run python build_candidate.py /path/to/sealed/tasks.parquet /path/to/new-candidate.parquet`. The builder verifies the sealed file hash, modifies four task specs, and preserves all other rows. The output is a local artifact for qualification before pinning a release.

## Repair references and how to read the controls

Marin’s [Graders and controls](../../../../../../docs/references/task-curation.md#graders-and-controls) defines the expected reward per submission: 1 for a golden control and normally 0 for a negative control. Each negative here breaks one behavior. The counts below refer to individual pytest checks. One failed check makes the suite fail. Local converted-grader controls scored 1.0 for correct submissions and 0.0 for deliberately wrong submissions for all four repairs. For Click and Typer this used their patched source tests, the archive converter, and grade_pytest with a local Python interpreter.

The [earlier Curriculum easy audit](https://github.com/marin-community/marin/issues/12695#issuecomment-7410691106) compared prompts, fixtures and grader results. Its [release follow-up](https://github.com/marin-community/marin/issues/12695#issuecomment-7420971431) documents exclusion of defective tasks and verification of the retained cohort. These four local patches use the source-level approach of repairing the cases for requalification. They have not undergone release qualification.

| Source row | Repair | Positive control | Negative control |
|---|---|---:|---:|
| 0200 Click | Invoke the Click command object and document/configure `-h` | 2 passed | 1 of 2 failed |
| 0487 Typer | Use `typer.testing.CliRunner` with the Typer app | 3 passed | 1 of 3 failed |
| 0185 AnyIO | Exclude only the colliding AnyIO pytest plugin in converted `PytestSpec` args; keep pytest-asyncio and other plugins available | 4 passed locally; converted grader 1 passed | 1 of 4 failed locally; converted grader 1 scored 0 |
| 0113 Salesforce Timecard | Stage synthetic config and VCR cassettes; begin cassette scope before constructor authentication | source and converted grader: 4 passed / reward 1.0 | source: 2 of 4 failed / converted grader reward 0.0 |

Apply `0200.patch`, `0487.patch`, `0185.patch`, or `0113.patch` with
`patch -p1` in the matching extracted task directory. For row 0113, copy the
contents of `fixtures/0113/tests/fixtures/` and
`fixtures/0113/tests/cassettes/` into the task's matching `tests/` paths.
Every Salesforce value and response is synthetic. Cassette hosts use the
reserved `.invalid` domain, and the config does too, so a missing cassette
cannot contact Salesforce.

The AnyIO shell patch is kept for the original TaskTrove test command. The
converted grader does not run `tests/test.sh`; the production fix is the
`PytestSpec` argument added by `conversion/python_unit_tests.py` when the
prompt names the colliding `anyio` candidate module. The converted grader test
uses pytest-asyncio and checks both a passing and a failing candidate.

## Current selection and limits

The current `curriculum_easy` declaration points at the canonical prebuilt
cohort `tasktrove-curriculum_easy` revision
`e8ca80f279b277e089a66ff274e2b927b8852bb8` with 457 expected rows. The
declaration imports that prebuilt cohort; it does not re-convert the public
source or filter these four task IDs in Python. Direct readback of tasks.parquet at this exact revision confirmed 457 rows. The full task IDs from the audited rollouts for 0200 (Click), 0487 (Typer), 0185 (AnyIO), and 0113 (Salesforce) are all present. Applying the local repairs to training requires publishing a repaired release and updating the selection pin.

The source archive was downloaded from the public Hub at revision
`5716ac16e96c15ed06f6d60d987ba7dd27c5d7f2`; its parquet hash matches the
draft. Local source tests ran with Python 3.12, pytest, pytest-asyncio, Click,
Typer, requests, VCR.py and Freezegun. Salesforce cassettes were recorded
against a temporary localhost responder, then rewritten to `.invalid` hosts;
replay does not need that responder. Separately, the repository archive
conversion tests exercised the AnyIO plugin exclusion, pytest-asyncio, and
preservation of Salesforce fixture/cassette files. The patched Salesforce
task also graded through `verifyit.modes.grade_pytest`: the synthetic
known-good implementation scored 1.0 and the deliberately wrong implementation
scored 0.0 without network access.

Repository checks in the dedicated worktree:

```bash
uv run pytest experiments/post_training/task_curation/tests/test_tasktrove_archives.py -q
./infra/pre-commit.py --changed-files
uv run --with 'pyrefly>=1.0.0,<1.1.0' pyrefly check \
  experiments/post_training/task_curation/datasets/tasktrove/conversion/python_unit_tests.py \
  experiments/post_training/task_curation/tests/test_tasktrove_archives.py
```

Results: 16 tests passed; pre-commit Ruff, Black, license, large-file, AST,
conflict, whitespace and newline checks passed; Pyrefly reported 0 errors.
