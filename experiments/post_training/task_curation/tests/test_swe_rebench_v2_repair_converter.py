# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The SWE-rebench V2.1 repair converter wires the checked-in bindings and cohort-converts."""

import json

from taskcompendium.convert.answers import source_defect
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
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportFailureKind, RawRow
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.calibration_inventory import task_blockers
from experiments.post_training.task_curation.datasets.swe_rebench_v2 import repair
from experiments.post_training.task_curation.datasets.swe_rebench_v2.convert import IMAGE_BINDINGS_INPUT

PINNED_BASE = "open-athena/swe-rebench-shared-python@sha256:" + "a" * 64
DOCKERFILE = f"FROM {PINNED_BASE}\n"
ROW_ID = "swe-rebench-v2-repair-0001"


def _native_package() -> TaskSpec:
    build = DockerBuildContext(files=(inline_resource("Dockerfile", DOCKERFILE.encode()),), empty_directories=())
    return TaskSpec(
        id="swe-rebench-fixture-task",
        source=Source(dataset="fixture", revision="a" * 40, row="fixture/row-1", importer_revision="v1"),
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
                inline_resource("environment/Dockerfile", DOCKERFILE.encode()),
                inline_resource("instruction.md", b"Fix the repository.\n"),
                inline_resource("task.toml", b"[verifier]\nenvironment_mode = 'shared'\ntimeout_sec = 900.0\n"),
                inline_resource("tests/test.sh", b"#!/bin/bash\nexit 0\n"),
            ),
            oracle=(inline_resource("solution/solve.sh", b"#!/bin/bash\ntrue\n"),),
        ),
        tags=("harbor",),
    )


def _row() -> RawRow:
    return RawRow(
        id=ROW_ID,
        source=Source(dataset="ibragim-bad/SWE-rebench-V2.1", revision="b" * 40, row="row-1", importer_revision="v1"),
        data={"instance_id": "fixture/repo-1"},
    )


def _convert(monkeypatch, package):
    monkeypatch.setattr(repair, "convert_row", lambda row, context: package)
    return repair.convert(_row(), ConversionContext(inputs={}, grader_environment=None))


def test_convert_supplies_the_checked_in_bindings(monkeypatch):
    captured = {}

    def spy(row, context):
        captured["inputs"] = dict(context.inputs)
        return source_defect("missing_gold_patch", "fixture")

    monkeypatch.setattr(repair, "convert_row", spy)
    rejection = repair.convert(_row(), ConversionContext(inputs={}, grader_environment=None))
    assert rejection.reason == "missing_gold_patch"
    assert captured["inputs"][IMAGE_BINDINGS_INPUT] == str(repair.BINDINGS_INPUT_ROOT)
    # The checked-in bindings resolve a real digest-pinned group image, so the
    # conversion consumes exactly the reviewed document.
    bindings = json.loads((repair.BINDINGS_INPUT_ROOT / "base-image-bindings.json").read_text())
    assert bindings["dataset"] == "ibragim-bad/SWE-rebench-V2.1"
    assert all("@sha256:" in reference for reference in bindings["images"].values())


def test_convert_bindings_are_authoritative_over_staged_inputs(monkeypatch):
    captured = {}

    def spy(row, context):
        captured["inputs"] = dict(context.inputs)
        return source_defect("missing_gold_patch", "fixture")

    monkeypatch.setattr(repair, "convert_row", spy)
    staged = "/nonexistent/staged-base-images"
    repair.convert(_row(), ConversionContext(inputs={IMAGE_BINDINGS_INPUT: staged}, grader_environment=None))
    assert captured["inputs"][IMAGE_BINDINGS_INPUT] == str(repair.BINDINGS_INPUT_ROOT)


def test_convert_cohort_converts_the_hardened_package(monkeypatch):
    normalized = _convert(monkeypatch, _native_package())
    task = normalized.task
    assert isinstance(task.grader, ScriptGrader)
    assert task.id == ROW_ID
    assert task.source.dataset == "ibragim-bad/SWE-rebench-V2.1"
    assert task_blockers(task, docker_build=DockerBuildExecution.DECLARATIVE) == set()
    assert {change.field for change in normalized.changes} == {"id", "source"}


def test_convert_rejects_an_unconvertible_package_typed(monkeypatch):
    package = _native_package()
    windows_toml = b"[environment]\nos = 'windows'\n" b"[verifier]\nenvironment_mode = 'shared'\ntimeout_sec = 900.0\n"
    verifier = tuple(
        inline_resource("task.toml", windows_toml) if resource.path == "task.toml" else resource
        for resource in package.resources.verifier
    )
    monkeypatch.setattr(
        repair,
        "convert_row",
        lambda row, context: package.model_copy(
            update={"resources": package.resources.model_copy(update={"verifier": verifier})}
        ),
    )
    rejection = repair.convert(_row(), ConversionContext(inputs={}, grader_environment=None))
    assert rejection.kind is ImportFailureKind.SOURCE_DEFECT
    assert rejection.reason == "harbor_cohort_rejected"
    assert "Windows environments" in rejection.detail


def test_convert_preserves_the_row_converter_rejections():
    rejection = source_defect("missing_gold_patch", "The source does not provide its original solution patch")
    assert repair.convert(_row(), ConversionContext(inputs={}, grader_environment=None)) is not None
    row = _row()
    row.data["patch"] = ""
    # The real convert_row rejects a patch-less row before any staging; the repair
    # wrapper passes that rejection through verbatim.
    direct = repair.convert(row, ConversionContext(inputs={}, grader_environment=None))
    assert direct.kind is ImportFailureKind.SOURCE_DEFECT
    assert direct.reason == rejection.reason
