# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

# Copyright The Authors
# SPDX-License-Identifier: Apache-2.0

"""The ruled locator space reads both staged-parent envelope shapes."""

import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from taskcompendium.models import (
    AnswerType,
    CommandSemantics,
    ConversationInput,
    EnvironmentRequirements,
    PlainText,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
    VerifierCommand,
)

from experiments.post_training.task_curation.ingest_stages.publication import staged_parent_locators
from experiments.post_training.task_curation.ingest_stages.upstream import StagedUpstream
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef


def _task(row: str) -> TaskSpec:
    """One minimal valid TaskSpec whose Source.row carries the upstream locator."""
    environment = EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image="python:3.10-slim@sha256:" + "7" * 64,
    )
    return TaskSpec(
        id=f"t-{row}",
        source=Source(dataset="fixture/parent", revision="a" * 40, row=row, importer_revision="a" * 40),
        context=ConversationInput(events=(TextMessage(role="user", content="Solve it."),)),
        environment_requirements=environment,
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=ScriptGrader(
            argv=("true",),
            environment=environment,
            collect=(VerifierCommand(argv=("true",), cwd="/"),),
            timeout=600.0,
        ),
    )


def _staged(parquet_path) -> StagedUpstream:
    return StagedUpstream(
        inventory=ArtifactRef(uri="s3://bucket/inventory.json", sha256="0" * 64),
        worker_region="local",
        files={
            "tasks.parquet": ArtifactRef(
                uri=f"file://{parquet_path}",
                sha256=hashlib.file_digest(open(parquet_path, "rb"), "sha256").hexdigest(),
            )
        },
    )


@pytest.mark.parametrize("envelope", ["task_spec", "lowered_task_spec"])
def test_staged_parent_locators_read_both_envelope_shapes(tmp_path, envelope):
    """The ruled locator space judges the parent bytes' own stamps. A cohort-carrier
    pin (pymethods2test-large) stages its rows under ``lowered_task_spec`` — the
    {'task': ..., 'runtime': ...} envelope — while canonical pins use ``task_spec``;
    both must yield the inner tasks' locators (the declare stage died on the
    hardcoded 'task_spec' column with a KeyError for the envelope pin)."""
    rows = [
        {
            "path": f"tasks.parquet:{index}",
            envelope: (
                _task(f"tasks.parquet:{index}").model_dump_json()
                if envelope == "task_spec"
                else json.dumps(
                    {
                        "task": _task(f"tasks.parquet:{index}").model_dump(mode="json"),
                        "runtime": {"task_machine": {"cpus": 2}, "verifier_machine": {"cpus": 2}},
                    }
                )
            ),
        }
        for index in range(3)
    ]
    parquet = tmp_path / "tasks.parquet"
    pq.write_table(pa.Table.from_pylist(rows), parquet)
    stamps = staged_parent_locators(_staged(parquet), "tasks.parquet")
    assert stamps == {f"tasks.parquet:{index}" for index in range(3)}


def test_staged_parent_locators_fail_closed_on_an_unparsable_row(tmp_path):
    """A staged row that parses to no TaskSpec must refuse, not silently narrow the
    judged locator space (a silent skip could leave a ruled task in the sample)."""
    rows = [
        {"path": "tasks.parquet:0", "task_spec": _task("tasks.parquet:0").model_dump_json()},
        {"path": "tasks.parquet:1", "task_spec": "not json at all {{{"},
    ]
    parquet = tmp_path / "tasks.parquet"
    pq.write_table(pa.Table.from_pylist(rows), parquet)
    with pytest.raises(ValueError, match="carries no parsable TaskSpec"):
        staged_parent_locators(_staged(parquet), "tasks.parquet")
