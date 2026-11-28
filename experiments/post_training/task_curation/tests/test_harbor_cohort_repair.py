# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The harbor-cohort repair converter re-expresses pinned native rows as executable TaskSpecs."""

from finestore.rl.curation import TaskFormat
from taskcompendium.models import (
    AnswerType,
    CommandSemantics,
    ConversationInput,
    DockerBuildContext,
    DockerBuildExecution,
    EnvironmentRequirements,
    NoGrader,
    PlainText,
    ResourceGroups,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportFailureKind, RawRow
from taskcompendium.runtime.resources import inline_resource, resource_bytes

from experiments.post_training.task_curation.calibration_inventory import task_blockers
from experiments.post_training.task_curation.datasets.harbor_cohort import repair
from experiments.post_training.task_curation.harbor_cohort_conversion import CONVERSION_PROTOCOL
from experiments.post_training.task_curation.native_source_conversion import BasePinMissing

DOCKERFILE = "FROM python:3.11-bookworm\nRUN true\n"
PINNED = f"FROM python:3.11-bookworm@sha256:{'a' * 64}\nRUN true\n"
REPAIR_ROW_ID = "prime-swe-lego-repair-0001"
PACKAGE_ID = "swe-lego-real-data-verified-fixture"


def _resolve(reference: str) -> str:
    assert reference == "python:3.11-bookworm", reference
    return f"{reference}@sha256:{'a' * 64}"


def _package(dockerfile: str) -> TaskSpec:
    build = DockerBuildContext(files=(inline_resource("Dockerfile", dockerfile.encode()),), empty_directories=())
    return TaskSpec(
        id=PACKAGE_ID,
        source=Source(dataset="fixture", revision="a" * 40, row="fixture/task-1", importer_revision="v1"),
        context=ConversationInput(events=(TextMessage(role="user", content="Fix the repository."),)),
        environment_requirements=EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS,
            docker_build=build,
        ),
        answer_type=AnswerType.WORKSPACE_STATE,
        answer_format=PlainText(),
        grader=NoGrader(reason="The native Harbor Trial executes this package's declared verifier"),
        resources=ResourceGroups(
            verifier=(
                inline_resource("environment/Dockerfile", dockerfile.encode()),
                inline_resource("instruction.md", b"Fix the repository.\n"),
                inline_resource("task.toml", b"[verifier]\ntimeout_sec = 900.0\n"),
                inline_resource("tests/test.sh", b"#!/bin/bash\nexit 0\n"),
            ),
            oracle=(inline_resource("solution/solve.sh", b"#!/bin/bash\ntrue\n"),),
        ),
        tags=("harbor",),
    )


def _row(task: TaskSpec) -> RawRow:
    return RawRow(
        id=REPAIR_ROW_ID,
        source=Source(dataset="fixture-repair", revision="b" * 40, row="fixture/task-1", importer_revision="v1"),
        data={"task_spec": task.model_dump_json()},
    )


def _convert(row: RawRow, monkeypatch, resolve=_resolve):
    original = repair.pin_package_dockerfile
    monkeypatch.setattr(repair, "pin_package_dockerfile", lambda task: original(task, resolve))
    return repair.convert(row, ConversionContext(inputs={}, grader_environment=None))


def test_convert_yields_executable_identity_bound_task(monkeypatch):
    normalized = _convert(_row(_package(DOCKERFILE)), monkeypatch)
    task = normalized.task
    assert isinstance(task.grader, ScriptGrader)
    assert task.id == REPAIR_ROW_ID
    assert task.source.dataset == "fixture-repair"
    assert task.answer_type is AnswerType.WORKSPACE_STATE
    assert task.labels["harbor_cohort_conversion"] == CONVERSION_PROTOCOL
    changes = {change.field for change in normalized.changes}
    assert changes == {"id", "source"}
    assert task_blockers(task, docker_build=DockerBuildExecution.DECLARATIVE) == set()


def test_convert_pins_the_package_dockerfile(monkeypatch):
    normalized = _convert(_row(_package(DOCKERFILE)), monkeypatch)
    build = normalized.task.environment_requirements.docker_build
    dockerfile = next(resource for resource in build.files if resource.path == "Dockerfile")
    assert resource_bytes(dockerfile).decode() == PINNED


def test_convert_rejects_a_missing_base_as_source_defect(monkeypatch):
    def missing(reference: str) -> str:
        raise BasePinMissing(f"The base image {reference} no longer exists upstream")

    rejection = _convert(_row(_package(DOCKERFILE)), monkeypatch, resolve=missing)
    assert rejection.kind is ImportFailureKind.SOURCE_DEFECT
    assert rejection.reason == "base_image_missing"


def test_convert_retains_an_oracle_less_package_under_static_retention(monkeypatch):
    """The current static-retention ruling suspends the calibration-era no-oracle marker:
    a no-oracle task is retained and proves its grader fails closed through the noop
    control, so the conversion keeps it instead of rejecting the row."""
    task = _package(DOCKERFILE)
    stripped = task.model_copy(update={"resources": task.resources.model_copy(update={"oracle": ()})})
    normalized = _convert(_row(stripped), monkeypatch)
    assert normalized.task.id == REPAIR_ROW_ID
    assert normalized.task.resources.oracle == ()


def test_golden_oracle_runs_the_package_solve_script():
    task = _package(DOCKERFILE).model_copy(update={"id": REPAIR_ROW_ID})
    command = repair.INGEST_CONVERTER.controls.golden(task)
    assert command is not None and command.command == "bash /solution/solve.sh"
    bare = task.model_copy(update={"resources": task.resources.model_copy(update={"oracle": ()})})
    assert repair.INGEST_CONVERTER.controls.golden(bare) is None


def test_ingest_converter_binding_shape():
    binding = repair.INGEST_CONVERTER
    assert binding.source_format is SourceFormat.PARQUET
    assert binding.task_format is TaskFormat.TASKSPEC
    assert binding.grader is None
    assert binding.controls.golden is repair.solve_script
    assert binding.convert is repair.convert
