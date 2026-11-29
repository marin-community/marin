# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The OpenSWE repair converter's deterministic pieces: the gate verdict routing,
the contract-retaining rebind, and the oracle control. The maintained graph's own
stages exercise the conversion end to end."""

import json

from taskcompendium.models import (
    AnswerType,
    CommandSemantics,
    ConversationInput,
    DockerBuildContext,
    EnvironmentRequirements,
    FileReward,
    PlainText,
    ResourceGroups,
    RewardFile,
    RewardFileFormat,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import (
    ImportFailureKind,
    ImportRejection,
    NormalizedTask,
    RawRow,
)
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.datasets.openswe import ingest_convert
from experiments.post_training.task_curation.datasets.openswe.release import GateEvidence

REVISION = "4ed66fe3c726769256ab68d02c8e60fcc5d06a68"


def task_spec(instance_id: str) -> TaskSpec:
    """The converted release row's shape: the repaired script grader, the two oracle files."""
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_build=DockerBuildContext(
            files=(inline_resource("Dockerfile", b"FROM ubuntu:24.04\nWORKDIR /testbed\n"),)
        ),
        working_directory="/",
    )
    return TaskSpec(
        id=f"openswe-{instance_id}",
        source=Source(
            # the converted TaskSpec's internal provenance: the keep-only release the native conversion joined
            dataset="open-athena/openswe-oss-keep-only-20261126a",
            revision="20a87df9d9baddf70572d7f0d236b31e46e1384e",
            row=instance_id,
            importer_revision="a8db93af5335df2c8baac0cd1ff367e4d475d3d7",
        ),
        context=ConversationInput(events=(TextMessage(role="user", content="Fix the failing import."),)),
        answer_type=AnswerType.WORKSPACE_STATE,
        answer_format=PlainText(),
        environment_requirements=environment,
        grader=ScriptGrader(
            argv=("bash", "-c", "test -f /source-reward.txt && cat /source-reward.txt"),
            environment=environment,
            answer_path=None,
            conversation_path="/tests/conversation.json",
            reward=FileReward(files=(RewardFile(path="/converted-reward.txt", format=RewardFileFormat.NUMBER),)),
        ),
        resources=ResourceGroups(
            oracle=(
                inline_resource("solution/gold.patch", b"diff --git a b\n"),
                inline_resource("solution/solve.sh", b"#!/bin/bash\ngit apply /solution/gold.patch\n"),
            ),
            verifier=(
                inline_resource("tests/eval_script.sh", b"#!/bin/bash\npytest -q\n"),
                inline_resource("tests/test.sh", b"#!/bin/bash\nbash /tests/eval_script.sh\n"),
            ),
        ),
    )


def raw_row(task: TaskSpec, instance_id: str | None = None) -> RawRow:
    return RawRow(
        id=f"openswe-{task.source.row}",
        source=Source(
            dataset="open-athena/gair__openswe__openswe_oss-2ac88a44-taskspec-20261127b",
            revision=REVISION,
            row=task.source.row,
            importer_revision="a8db93af5335df2c8baac0cd1ff367e4d475d3d7",
        ),
        data={
            "path": instance_id if instance_id is not None else task.source.row,
            "task_spec": task.model_dump_json(),
        },
    )


def gate_with(qualified: frozenset[str], excluded: dict[str, dict]) -> GateEvidence:
    return GateEvidence(
        qualified=qualified,
        excluded=excluded,
        result={"sampled": len(qualified) + len(excluded), "qualified": len(qualified), "excluded": len(excluded)},
    )


def patch_gate(monkeypatch, gate: GateEvidence) -> None:
    ingest_convert._gate.cache_clear()
    monkeypatch.setattr(ingest_convert, "_gate", lambda: gate)


def test_convert_admits_a_qualified_row_and_rebinds_identity(monkeypatch):
    task = task_spec("acme__demo-1")
    patch_gate(monkeypatch, gate_with(frozenset({"acme__demo-1"}), {}))
    result = ingest_convert.convert(raw_row(task), ConversionContext({}, None))
    assert isinstance(result, NormalizedTask)
    repaired = result.task
    assert repaired.id == "openswe-acme__demo-1"
    # the repaired grader contract is retained verbatim
    assert repaired.grader == task.grader
    # the graph's binding replaces the TaskSpec's internal keep-only provenance
    assert repaired.source.dataset == "open-athena/gair__openswe__openswe_oss-2ac88a44-taskspec-20261127b"
    changes = {change.field for change in result.changes}
    assert changes == {"source"}


def test_convert_refuses_a_gate_excluded_row_with_the_gate_reason(monkeypatch):
    task = task_spec("acme__demo-2")
    patch_gate(
        monkeypatch,
        gate_with(frozenset(), {"acme__demo-2": {"status": "excluded", "exclusion_reason": "build_failed"}}),
    )
    result = ingest_convert.convert(raw_row(task), ConversionContext({}, None))
    assert isinstance(result, ImportRejection)
    # the gate's verdicts are demonstrated source defects, not unsupported contracts
    assert result.kind == ImportFailureKind.SOURCE_DEFECT
    assert result.reason == "fidelity_gate_build_failed"


def test_convert_fails_closed_on_an_unsampled_row(monkeypatch):
    task = task_spec("acme__demo-3")
    patch_gate(monkeypatch, gate_with(frozenset({"acme__other-9"}), {}))
    result = ingest_convert.convert(raw_row(task), ConversionContext({}, None))
    assert isinstance(result, ImportRejection)
    assert result.kind == ImportFailureKind.SOURCE_DEFECT
    assert result.reason == "fidelity_gate_unsampled"


def test_instance_id_prefers_the_path_column_then_the_source_row(monkeypatch):
    task = task_spec("acme__demo-4")
    assert ingest_convert.instance_id(raw_row(task), task) == "acme__demo-4"
    stripped = raw_row(task, instance_id=None)
    stripped.data.pop("path")
    assert ingest_convert.instance_id(stripped, task) == "acme__demo-4"
    no_source_row = task.model_copy(update={"source": task.source.model_copy(update={"row": ""})})
    assert ingest_convert.instance_id(stripped, no_source_row) == "acme__demo-4"


def test_golden_runs_the_reference_solution():
    command = ingest_convert.golden(task_spec("acme__demo-5"))
    assert command.command == "bash /solution/solve.sh"


def test_binding_shape():
    assert ingest_convert.INGEST_CONVERTER.source_format.value == "parquet"
    assert json.dumps(ingest_convert.INGEST_CONVERTER.controls.golden(task_spec("x")).command)
