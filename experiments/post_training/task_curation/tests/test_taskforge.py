# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Taskforge release rows keep their contract under the row identity, and their solutions grade."""

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from shellbox.context import ShellboxContext
from shellbox.machine import CommandSemantics
from taskcompendium.grader import verifyit_package
from taskcompendium.models import AnswerType, EnvironmentRequirements, TaskSpec
from taskcompendium.pipeline.controls import run_controls
from taskcompendium.pipeline.conversion import convert_row
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import CheckStatus, ImportFailureKind, ImportRejection, RawRow
from verifyit.spec import JudgeSpec

from experiments.post_training.task_curation.datasets.taskforge import (
    INVALID_AUTHORED_CONTROLS,
    JUDGE_GRADED,
    MACHINE_SHAPE,
    MISSING_GOLDEN,
    NO_ENVIRONMENT,
    UNBUILDABLE_GOLDEN,
)
from experiments.post_training.task_curation.taskforge_release_controls import (
    CONTROLS_COLUMN,
    ReleaseSubmission,
    encode_release_controls,
)
from experiments.post_training.task_curation.tests.taskforge_test_support import (
    CANONICAL_RELEASE,
    LOWERED_RELEASE,
    RELEASES,
    TASKFORGE_ID,
    TASKFORGE_SOURCE,
    numeric_task,
    release_row,
    reply_task,
)
from lib.taskcompendium.tests.pipeline_stages import ShellSimImages, script_graded

PASS, FAIL = CheckStatus.PASS, CheckStatus.FAIL
AGENT_ENVIRONMENT = EnvironmentRequirements(
    docker_image="agent@sha256:" + "a" * 64,
    command_semantics=CommandSemantics.LINUX_PROCESS,
    working_directory="/app",
    capabilities=("shell",),
)
SHELL_WITHOUT_ENVIRONMENT = EnvironmentRequirements(
    command_semantics=CommandSemantics.SHELL_SIMULATOR, capabilities=("shell",)
)


def file_task(**solution: bytes) -> TaskSpec:
    """A file answer at /app/solution.txt, graded in the grader image by comparing it with 7."""
    task = numeric_task(**solution).model_copy(
        update={"answer_type": AnswerType.FILE, "output_paths": ("/app/solution.txt",)}
    )
    return script_graded(task, b'test "$(cat solution.txt)" = 7\n', answer_path=None)


def converted(release: str, task: TaskSpec, runtime: dict | None = None):
    recipe = RELEASES[release].config
    assert recipe is not None
    return convert_row(release_row(release, task, runtime), recipe.convert, ConversionContext({}, None))


def control_checks(task: TaskSpec, machines: ShellboxContext | None = None) -> dict[str, CheckStatus]:
    """Convert ``task`` from a release and run the release's controls on it, by check name."""
    recipe = RELEASES[CANONICAL_RELEASE].config
    assert recipe is not None and recipe.controls is not None
    result = converted(CANONICAL_RELEASE, task)
    assert not isinstance(result, ImportRejection)
    report = run_controls(result.task, controls=recipe.controls, machines=machines)
    return {check.check: check.status for check in report.checks}


@pytest.mark.parametrize("release", sorted(RELEASES))
def test_a_release_row_keeps_the_taskforge_contract_and_records_the_taskforge_identity(release):
    task = file_task(solve=b"printf 7 > /app/solution.txt\n").model_copy(
        update={"environment_requirements": AGENT_ENVIRONMENT}
    )

    result = converted(release, task)

    assert not isinstance(result, ImportRejection)
    assert result.task.model_dump(exclude={"id", "source"}) == task.model_dump(exclude={"id", "source"})
    assert {change.field: change.original for change in result.changes} == {
        "id": TASKFORGE_ID,
        "source": TASKFORGE_SOURCE.model_dump_json(),
    }


@pytest.mark.parametrize("release", sorted(RELEASES))
@pytest.mark.parametrize(("environment", "kept"), [(AGENT_ENVIRONMENT, True), (SHELL_WITHOUT_ENVIRONMENT, False)])
def test_a_task_that_needs_a_machine_is_kept_only_with_a_declared_environment(release, environment, kept):
    result = converted(release, numeric_task().model_copy(update={"environment_requirements": environment}))

    if kept:
        assert not isinstance(result, ImportRejection)
    else:
        assert isinstance(result, ImportRejection)
        assert (result.kind, result.reason) == (ImportFailureKind.UNSUPPORTED, NO_ENVIRONMENT)


@pytest.mark.parametrize(
    ("task", "kind", "reason"),
    [
        (reply_task(solve=b"true\n"), ImportFailureKind.SOURCE_DEFECT, UNBUILDABLE_GOLDEN),
        (file_task(answer=b"7"), ImportFailureKind.SOURCE_DEFECT, UNBUILDABLE_GOLDEN),
        (reply_task(), ImportFailureKind.UNSUPPORTED, MISSING_GOLDEN),
    ],
    ids=[
        "reply-graded solve script without an answer",
        "file-graded answer without a solve script",
        "script grader without solution files",
    ],
)
def test_a_task_without_a_buildable_golden_control_is_rejected(task, kind, reason):
    result = converted(CANONICAL_RELEASE, task)

    assert isinstance(result, ImportRejection)
    assert (result.kind, result.reason) == (kind, reason)


@pytest.mark.parametrize("release", sorted(RELEASES))
def test_a_judge_graded_task_is_rejected(release):
    task = numeric_task(answer=b"7").model_copy(update={"grader": verifyit_package(JudgeSpec(references=("7",))).grader})

    result = converted(release, task)

    assert isinstance(result, ImportRejection)
    assert (result.kind, result.reason) == (ImportFailureKind.UNSUPPORTED, JUDGE_GRADED)


def test_a_lowered_envelope_with_machine_sizes_the_task_cannot_carry_is_rejected():
    result = converted(LOWERED_RELEASE, numeric_task(), runtime={"task_machine": {"memory_mb": 8192}})

    assert isinstance(result, ImportRejection)
    assert (result.kind, result.reason) == (ImportFailureKind.UNSUPPORTED, MACHINE_SHAPE)


@pytest.mark.parametrize(
    ("task", "expected"),
    [
        (numeric_task(answer=b"7"), {"golden": PASS}),
        (numeric_task(answer=b"8"), {"golden": FAIL}),
        (numeric_task(solve=b"exit 1\n", answer=b"7"), {"golden": PASS}),
        (numeric_task(solve=b"exit 1\n", answer=b"8"), {"golden": FAIL}),
        (numeric_task(), {"golden": PASS}),
    ],
    ids=["recorded answer", "wrong recorded answer", "script skipped", "script skipped, wrong answer", "no solution"],
)
def test_a_verifyit_task_is_graded_in_process_on_its_recorded_or_reference_answer(task, expected):
    assert control_checks(task) == expected


@pytest.mark.parametrize(
    ("task", "expected"),
    [
        (file_task(solve=b"mkdir -p /app; printf 7 > /app/solution.txt\n"), {"golden": PASS}),
        (file_task(solve=b"mkdir -p /app; printf 8 > /app/solution.txt\n"), {"golden": FAIL}),
        (reply_task(solve=b"true\n", answer=b"7"), {"golden": PASS}),
        (reply_task(solve=b"true\n", answer=b"8"), {"golden": FAIL}),
        (reply_task(solve=b"exit 1\n", answer=b"7"), {"golden": FAIL}),
    ],
    ids=["file written", "wrong file written", "reply after script", "wrong reply after script", "failing script"],
)
def test_a_machine_graded_task_runs_its_solve_script_before_grading(task, expected):
    assert control_checks(task, ShellboxContext((ShellSimImages(),))) == expected


def with_authored_controls(row: RawRow, negative_reply: str) -> RawRow:
    payload = row.data.get("lowered_task_spec", row.data.get("task_spec"))
    assert isinstance(payload, str)
    controls = encode_release_controls(
        task_payload=payload,
        workpiece_sha256="a" * 64,
        golden_index=0,
        negative_index=1,
        golden=ReleaseSubmission(reply="7"),
        negative=ReleaseSubmission(reply=negative_reply),
        negative_outcome="no_credit",
    )
    return RawRow(row.id, row.source, {**row.data, CONTROLS_COLUMN: controls})


@pytest.mark.parametrize("release", [LOWERED_RELEASE, CANONICAL_RELEASE])
@pytest.mark.parametrize(("negative_reply", "negative_status"), [("8", PASS), ("7", CheckStatus.DEFECT)])
def test_private_controls_make_a_script_task_verifiable_without_solution_files(release, negative_reply, negative_status):
    task = reply_task()
    old_row = release_row(release, task)
    recipe = RELEASES[release].config
    assert recipe is not None and recipe.controls is not None
    old = convert_row(old_row, recipe.convert, ConversionContext({}, None))
    assert isinstance(old, ImportRejection) and old.reason == MISSING_GOLDEN

    row = with_authored_controls(old_row, negative_reply)
    converted_row = convert_row(row, recipe.convert, ConversionContext({}, None))
    assert not isinstance(converted_row, ImportRejection)
    assert converted_row.task.resources == task.resources
    report = run_controls(
        converted_row.task,
        controls=recipe.controls,
        machines=ShellboxContext((ShellSimImages(),)),
        source_data=row.data,
    )
    assert {check.check: check.status for check in report.checks} == {"golden": PASS, "negative": negative_status}


@pytest.mark.parametrize("release", [LOWERED_RELEASE, CANONICAL_RELEASE])
def test_mixed_release_parquet_keeps_legacy_golden_when_controls_column_is_null(release):
    repaired = with_authored_controls(release_row(release, reply_task()), "8")
    legacy = release_row(release, reply_task(answer=b"7"))
    output = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist([repaired.data, legacy.data]), output)
    repaired_data, legacy_data = pq.read_table(pa.BufferReader(output.getvalue())).to_pylist()
    assert legacy_data[CONTROLS_COLUMN] is None

    recipe = RELEASES[release].config
    assert recipe is not None and recipe.controls is not None
    for row, payload, expected in (
        (repaired, repaired_data, {"golden": PASS, "negative": PASS}),
        (legacy, legacy_data, {"golden": PASS}),
    ):
        imported = convert_row(RawRow(row.id, row.source, payload), recipe.convert, ConversionContext({}, None))
        assert not isinstance(imported, ImportRejection)
        report = run_controls(
            imported.task, controls=recipe.controls, machines=ShellboxContext((ShellSimImages(),)), source_data=payload
        )
        assert {check.check: check.status for check in report.checks} == expected


def test_invalid_controls_do_not_fall_back_to_a_valid_legacy_solution():
    task = reply_task(answer=b"7")
    original = release_row(CANONICAL_RELEASE, task)
    row = RawRow(original.id, original.source, {**original.data, CONTROLS_COLUMN: '{"version":2}'})
    recipe = RELEASES[CANONICAL_RELEASE].config
    assert recipe is not None
    result = convert_row(row, recipe.convert, ConversionContext({}, None))
    assert isinstance(result, ImportRejection)
    assert result.reason == INVALID_AUTHORED_CONTROLS
