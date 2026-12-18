# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Taskforge release rows keep their contract under the row identity, and their solutions grade."""

import json

import pytest
from shellbox.context import ShellboxContext
from shellbox.machine import CommandSemantics
from taskcompendium.convert.answers import numeric_answer_task
from taskcompendium.grader import verifyit_package
from taskcompendium.models import AnswerType, EnvironmentRequirements, ResourceGroups, Source, TaskSpec
from taskcompendium.pipeline.controls import run_controls
from taskcompendium.pipeline.conversion import convert_row
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import CheckStatus, ImportFailureKind, ImportRejection, RawRow
from taskcompendium.runtime.resources import inline_resource
from verifyit.spec import JudgeSpec

from experiments.post_training.task_curation.datasets.taskforge import (
    CONFLICTING_PATHS,
    JUDGE_GRADED,
    MACHINE_SHAPE,
    MISSING_GOLDEN,
    NO_ENVIRONMENT,
    UNBUILDABLE_GOLDEN,
    sources,
)
from lib.taskcompendium.tests.pipeline_stages import ShellSimImages, script_graded

PASS, FAIL = CheckStatus.PASS, CheckStatus.FAIL
RELEASES = {source.name: source for source in sources()}
LOWERED_RELEASE = "forge-main-20261117"
CANONICAL_RELEASE = "taskforge-kimi-rich-20261207"
TASKFORGE_ID = "d01.arithmetic.addition/07"
TASKFORGE_SOURCE = Source(dataset="forge-task-records", revision="0" * 64, row=TASKFORGE_ID, importer_revision="1")
AGENT_ENVIRONMENT = EnvironmentRequirements(
    docker_image="agent@sha256:" + "a" * 64,
    command_semantics=CommandSemantics.LINUX_PROCESS,
    working_directory="/app",
    capabilities=("shell",),
)
SHELL_WITHOUT_ENVIRONMENT = EnvironmentRequirements(
    command_semantics=CommandSemantics.SHELL_SIMULATOR, capabilities=("shell",)
)


def numeric_task(**solution: bytes) -> TaskSpec:
    """A verifyit-graded reply task whose answer is 7, with ``solution/`` files named by their stem."""
    task = numeric_answer_task(
        RawRow(TASKFORGE_ID, TASKFORGE_SOURCE, {}), prompt="What is 3 + 4?", answer="7", tolerance_abs=0, tolerance_rel=0
    )
    assert isinstance(task, TaskSpec)
    files = {"solve": "solution/solve.sh", "answer": "solution/answer.txt"}
    oracle = tuple(inline_resource(files[name], content) for name, content in solution.items())
    return task.model_copy(update={"resources": ResourceGroups(oracle=oracle)})


def reply_task(**solution: bytes) -> TaskSpec:
    """A reply graded in the grader image by comparing the staged /app/answer.txt with 7."""
    return script_graded(numeric_task(**solution), b'test "$(cat answer.txt)" = 7\n')


def file_task(**solution: bytes) -> TaskSpec:
    """A file answer at /app/solution.txt, graded in the grader image by comparing it with 7."""
    task = numeric_task(**solution).model_copy(
        update={"answer_type": AnswerType.FILE, "output_paths": ("/app/solution.txt",)}
    )
    return script_graded(task, b'test "$(cat solution.txt)" = 7\n', answer_path=None)


def release_row(release: str, task: TaskSpec, runtime: dict | None = None) -> RawRow:
    """The row the pipeline reads from a release, under the identity it derives for that row."""
    serialized = task.model_dump_json()
    if release == LOWERED_RELEASE:
        envelope = {"task": json.loads(serialized), "runtime": runtime or {}}
        data = {"path": task.id, "lowered_task_spec": json.dumps(envelope)}
    else:
        data = {"path": task.id, "task_spec": serialized}
    recipe = RELEASES[release].config
    assert recipe is not None
    source = Source(
        dataset=recipe.source.repo,
        revision=recipe.source.revision,
        row="tasks.parquet:0",
        importer_revision=recipe.version,
    )
    return RawRow(f"{release}-row-0", source, data)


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


def workspace_task(*files: tuple[str, bytes], prompt: str = "Sum the values in /app/data.csv.") -> TaskSpec:
    """A machine task in /app whose worker files are ``files``, by path from the machine root."""
    task = file_task(solve=b"printf 7 > /app/solution.txt\n").model_copy(
        update={"environment_requirements": AGENT_ENVIRONMENT}
    )
    worker = tuple(inline_resource(path, content) for path, content in files)
    context = task.context.model_copy(
        update={"events": (task.context.events[0].model_copy(update={"content": prompt}),)}
    )
    return task.model_copy(
        update={"context": context, "resources": task.resources.model_copy(update={"worker": worker})}
    )


@pytest.mark.parametrize("release", sorted(RELEASES))
@pytest.mark.parametrize(
    "files",
    [(("app/app/data.csv", b"1,2\n"),), (("app/data.csv", b"1,2\n"), ("app/app/data.csv", b"1,2\n"))],
)
def test_a_path_that_repeats_the_working_directory_is_written_once(release, files):
    result = converted(release, workspace_task(*files))

    assert not isinstance(result, ImportRejection)
    assert [resource.path for resource in result.task.resources.worker] == ["app/data.csv"]


@pytest.mark.parametrize("release", sorted(RELEASES))
def test_two_different_copies_of_a_doubled_path_are_rejected(release):
    result = converted(release, workspace_task(("app/data.csv", b"1,2\n"), ("app/app/data.csv", b"3,4\n")))

    assert isinstance(result, ImportRejection)
    assert (result.kind, result.reason) == (ImportFailureKind.SOURCE_DEFECT, CONFLICTING_PATHS)


@pytest.mark.parametrize("release", sorted(RELEASES))
@pytest.mark.parametrize("content", [b"1,2\n", b"3,4\n"], ids=["same file", "different file"])
def test_a_doubled_worker_copy_of_a_file_staged_for_all_machines(release, content):
    task = workspace_task(("app/app/data.csv", content))
    staged = task.resources.model_copy(update={"all": (inline_resource("app/data.csv", b"1,2\n"),)})

    result = converted(release, task.model_copy(update={"resources": staged}))

    if content == b"1,2\n":
        assert not isinstance(result, ImportRejection)
        resources = TaskSpec.model_validate_json(result.task.model_dump_json()).resources
        assert ([resource.path for resource in resources.all], resources.worker) == (["app/data.csv"], ())
    else:
        assert isinstance(result, ImportRejection)
        assert result.reason == CONFLICTING_PATHS


@pytest.mark.parametrize("release", sorted(RELEASES))
def test_a_doubled_directory_that_the_task_names_is_kept(release):
    task = workspace_task(("app/app/data.csv", b"1,2\n"), prompt="Sum the values in /app/app/data.csv.")

    result = converted(release, task)

    assert not isinstance(result, ImportRejection)
    assert [resource.path for resource in result.task.resources.worker] == ["app/app/data.csv"]
