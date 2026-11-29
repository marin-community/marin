# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The CalibForge V1 provenance mapping binds every task to the public pin's bytes."""

import io
import tarfile

from taskcompendium.models import (
    AnswerType,
    CommandSemantics,
    ConversationInput,
    EnvironmentRequirements,
    ExecutionRequirements,
    PlainText,
    ResourceGroups,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
)
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.calibforge_provenance import (
    fully_mapped,
    map_task,
    mapping_document,
    v1_source_files,
)


def _task() -> TaskSpec:
    fixtures = io.BytesIO()
    with tarfile.open(fileobj=fixtures, mode="w:gz") as tar:
        for name, data in (
            ("files/orders_batch1.csv", b"a,b\n1,2\n"),
            ("files/orders_batch2.csv", b"a,b\n3,4\n"),
        ):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return TaskSpec(
        id="contrastive_solver/data-processing_20260420_020307_004",
        source=Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
        context=ConversationInput(events=(TextMessage(role="user", content="Merge the partner batches.\n"),)),
        environment_requirements=EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS),
        execution_requirements=ExecutionRequirements(
            cpus=1, memory_mb=512, storage_mb=1024, agent_timeout_sec=60, verifier_timeout_sec=60
        ),
        answer_type=AnswerType.FILE,
        answer_format=PlainText(),
        grader=ScriptGrader(
            argv=("bash", "/tests/test.sh"),
            cwd="/app",
            answer_path=None,
            environment=EnvironmentRequirements(
                command_semantics=CommandSemantics.LINUX_PROCESS,
                packages_lock="/fixture/grader.lock",
            ),
        ),
        resources=ResourceGroups(
            all=(
                inline_resource("setup_files/calibforge-fixtures.tar.gz", fixtures.getvalue()),
                inline_resource("setup_files/calibforge-initialize.sh", b"# initialize\n"),
            ),
            verifier=(
                inline_resource("tests/test.sh", b"#!/bin/sh\nexit 0\n"),
                inline_resource("tests/test_outputs.py", b"def test_output():\n    assert True\n"),
            ),
        ),
    )


PIN = "AweAI-Team/CalibForge"


def _pin_fetch(matching: bool):
    task = _task()
    sources = v1_source_files(task)
    documents = {
        f"{PIN}/{task.id}/{name}": data if matching else data + b"\n# drifted\n" for name, data in sources.items()
    }
    return lambda path: documents[path]


def test_the_mapping_binds_every_source_field_to_the_public_pin():
    task = _task()
    row = map_task(task, _pin_fetch(matching=True))
    assert row["mapped"] is True
    assert set(row["fields"].values()) == {"match"}
    # the compared fields cover the instruction, the tests and the data files
    assert "instruction.md" in row["fields"]
    assert "tests/test.sh" in row["fields"] and "tests/test_outputs.py" in row["fields"]
    assert "environment/files/orders_batch1.csv" in row["fields"]


def test_a_single_differing_field_fails_the_whole_task():
    task = _task()
    row = map_task(task, _pin_fetch(matching=False))
    assert row["mapped"] is False
    assert set(row["fields"].values()) == {"differ"}


def test_the_mapping_document_digest_covers_the_population():
    task = _task()
    rows = [map_task(task, _pin_fetch(matching=True))]
    document = mapping_document(rows)
    assert fully_mapped(document)
    assert document["mapping_sha256"]
    drifted = mapping_document([{**rows[0], "mapped": False}])
    assert not fully_mapped(drifted)
    assert drifted["unmapped_tasks"] == [task.id]
