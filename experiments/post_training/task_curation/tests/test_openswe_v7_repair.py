# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The OpenSWE v7 repair converter's deterministic pieces: the grader wiring
from the row's own verifier machinery, the fail-closed reward contract, and the
rejections. The maintained graph's own stages exercise the conversion end to
end; the controls' machines run on the EVAL account with declarative builds
(3bea588213)."""

import base64
import hashlib
import io
import json
import sys
import tarfile

from taskcompendium.integrity import SharedDependencyState
from taskcompendium.models import (
    AnswerType,
    CommandSemantics,
    ConversationInput,
    DockerBuildContext,
    EnvironmentRequirements,
    InlineFile,
    NoGrader,
    PlainText,
    ResourceGroups,
    Source,
    TaskResource,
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

from experiments.post_training.task_curation.datasets.openswe import v7_repair

REVISION = "6178d686e6b736a9b112f7d06262b488da131ed2"


def resource(path: str, data: bytes, mode: str = "644") -> TaskResource:
    return TaskResource(
        path=path,
        mode=mode,
        source=InlineFile(content_base64=base64.b64encode(data).decode()),
    )


def task_spec() -> TaskSpec:
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_build=DockerBuildContext(files=(resource("Dockerfile", b"FROM ubuntu:24.04\nWORKDIR /testbed\n"),)),
        working_directory=None,
    )
    return TaskSpec(
        id="openswe-acme__demo-1",
        source=Source(
            dataset="open-athena/task-trove-laion-openswe-tasks-patched-v7-oracle-success-e8190b4c-taskcompendium-20261112",
            revision=REVISION,
            row="acme__demo-1",
            importer_revision="a8db93af5335df2c8baac0cd1ff367e4d475d3d7",
        ),
        context=ConversationInput(events=(TextMessage(role="user", content="Fix the failing import."),)),
        answer_type=AnswerType.WORKSPACE_STATE,
        answer_format=PlainText(),
        environment_requirements=environment,
        grader=NoGrader(reason="the 20261112 conversion declared no executable grader"),
        resources=ResourceGroups(
            oracle=(resource("solution/solve.sh", b"#!/bin/bash\ngit apply /solution/gold.patch\n"),),
            verifier=(
                resource(
                    "task.toml",
                    b"[verifier]\ntimeout_sec = 750.0\n[agent]\ntimeout_sec = 1800.0\n",
                ),
                resource("tests/test.sh", b"#!/bin/bash\necho 0 > /logs/verifier/reward.txt\n"),
                resource("tests/config.json", b"{}"),
                resource("tests/test_patch.diff", b"--- a\n+++ b\n"),
                resource("setup_files/setup.sh", b"#!/bin/bash\ntrue\n"),
            ),
        ),
    )


def raw_row(task: TaskSpec) -> RawRow:
    # the graph's binding: the staged release supplies the row's identity and
    # provenance, distinct from the TaskSpec's internal source
    return RawRow(
        id=task.id,
        source=Source(
            dataset="open-athena/task-trove-laion-openswe-tasks-patched-v7-oracle-success-e8190b4c-taskcompendium-20261112",
            revision=REVISION,
            row=task.source.row,
            importer_revision="a8db93af5335df2c8baac0cd1ff367e4d475d3d7",
        ),
        data={"path": task.source.row, "task_spec": task.model_dump_json()},
    )


def test_convert_wires_the_source_own_verifier_as_the_grader():
    task = task_spec()
    result = v7_repair.convert(raw_row(task), ConversionContext({}, None))
    assert isinstance(result, NormalizedTask)
    repaired = result.task
    grader = repaired.grader
    assert not isinstance(grader, NoGrader)
    # the execute command runs the row's own test.sh verbatim and bridges the
    # outputs to the native delivery contract's artifact paths
    execute = grader.collect[-1]
    assert execute.argv[-1].startswith("bash /tests/test.sh")
    # the reward is the file the machinery itself writes, read back as a number
    assert [reward.path for reward in grader.reward.files] == ["/logs/verifier/reward.txt"]
    # the deadline comes from the row's own task.toml
    assert grader.timeout == 750.0
    # the root-delivery contract delivers the agent's mutable workspace
    assert repaired.integrity_contract.dependency_state is SharedDependencyState.AGENT_MUTABLE
    # the restore root is /tests: the delivered names drop the rows' tests/
    # prefix so the machinery finds /tests/test.sh, and the setup machinery
    # keeps its relative layout under /tests/setup_files/
    delivered = {file.name for file in repaired.integrity_contract.verifier_files}
    assert {"test.sh", "config.json", "test_patch.diff", "setup_files/setup.sh", "task.toml"} <= delivered
    assert "tests/test.sh" not in delivered
    # the setup files ride the worker resources: the agent machine's solve.sh
    # runs them at /setup_files/ (the oracle control's reference path)
    worker_paths = {resource.path for resource in repaired.resources.worker}
    assert "setup_files/setup.sh" in worker_paths
    changes = {change.field for change in result.changes}
    assert changes == {"grader", "integrity_contract", "source"}
    # the graph's binding is retained: the served identity and provenance
    assert (
        repaired.source.dataset
        == "open-athena/task-trove-laion-openswe-tasks-patched-v7-oracle-success-e8190b4c-taskcompendium-20261112"
    )


def test_convert_keeps_the_environment_declarative():
    task = task_spec()
    result = v7_repair.convert(raw_row(task), ConversionContext({}, None))
    assert isinstance(result, NormalizedTask)
    grader_env = result.task.grader.environment
    # the Docker build context stays declarative: the EVAL-declarative control
    # path (3bea588213) builds it at machine creation without named snapshots
    assert grader_env.docker_build is not None
    assert grader_env.docker_image is None


def test_convert_refuses_a_row_that_already_declares_a_grader():
    task = task_spec()
    wired = v7_repair.wire_grader(task)
    result = v7_repair.convert(raw_row(wired), ConversionContext({}, None))
    assert isinstance(result, ImportRejection)
    assert result.kind == ImportFailureKind.SOURCE_DEFECT
    assert result.reason == "v7_grader_present"


def test_census_native_identity_runs_the_harbor_chain():
    """The first native-row census died importing the vendored harbor machinery
    (harbor.environments.daytona.machine_spec) — the import chain the census's
    identity count reaches through the row's native tar. The reproduction drives
    that chain on a fixture row's tar."""
    from experiments.post_training.task_curation.daytona_identity import (  # noqa: PLC0415
        count_task_identities,
    )

    # the pod's submission exports the vendored root as PYTHONPATH; the test
    # harness mirrors it (the census's native path imports the vendored machinery)
    sys.path.insert(0, "vendor/harbor/src")

    task = task_spec()
    task_toml = b"""[environment]
cpus = 4
memory_mb = 8192
storage_mb = 4096

[verifier]
timeout_sec = 750.0

[agent]
timeout_sec = 1800.0
"""
    dockerfile = b"FROM ubuntu:24.04\nWORKDIR /testbed\n"
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, data in (("task.toml", task_toml), ("environment/Dockerfile", dockerfile)):
            member = tarfile.TarInfo(name)
            member.size = len(data)
            archive.addfile(member, __import__("io").BytesIO(data))
    result = count_task_identities([(task.source.row, buffer.getvalue())])
    # the harbor chain ran: one distinct snapshot identity for the row's tar
    assert result.distinct == 1
    assert not result.failures
    assert not result.execution_failures


def test_delivered_files_hash_every_verifier_resource():
    task = task_spec()
    result = v7_repair.convert(raw_row(task), ConversionContext({}, None))
    assert isinstance(result, NormalizedTask)
    files = {file.name: file.sha256 for file in result.task.integrity_contract.verifier_files}
    assert files["test.sh"] == hashlib.sha256(b"#!/bin/bash\necho 0 > /logs/verifier/reward.txt\n").hexdigest()
    assert (
        files["task.toml"]
        == hashlib.sha256(b"[verifier]\ntimeout_sec = 750.0\n[agent]\ntimeout_sec = 1800.0\n").hexdigest()
    )


def test_declared_timeout_falls_back_to_the_family_default():
    task = task_spec()
    without_toml = task.model_copy(
        update={
            "resources": task.resources.model_copy(
                update={"verifier": tuple(r for r in task.resources.verifier if r.path != "task.toml")}
            )
        }
    )
    assert v7_repair.declared_timeout(without_toml) == v7_repair.DEFAULT_TIMEOUT


def test_golden_runs_the_reference_solution():
    command = v7_repair.golden(task_spec())
    assert command.command == "bash /solution/solve.sh"


def test_binding_shape():
    assert v7_repair.INGEST_CONVERTER.source_format.value == "parquet"
    assert json.dumps(v7_repair.INGEST_CONVERTER.controls.golden(task_spec()).command)
