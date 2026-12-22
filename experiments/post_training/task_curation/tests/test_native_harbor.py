# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Native Harbor packages keep their declared allocation and root-delivery grading."""

import base64
import json

from taskcompendium.harbor.root_delivery import native_file_reward_grader
from taskcompendium.models import GraderMachine, ScriptGrader, Source, VerifierCommand
from taskcompendium.pipeline.models import RawRow
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.datasets.native_harbor import native_task

TASK_TOML = (
    b"[environment]\ncpus = 2\nmemory_mb = 2048\nstorage_mb = 4096\ndocker_image = 'image@sha256:"
    + b"a" * 64
    + b"'\n[agent]\ntimeout_sec = 60\n[verifier]\ntimeout_sec = 120\n"
)


def native_package_row() -> RawRow:
    files = {"task.toml": TASK_TOML, "instruction.md": b"Do the thing", "tests/test.sh": b"#!/bin/bash\necho 1\n"}
    data = {
        "files": {name: base64.b64encode(content).decode() for name, content in files.items()},
        "file_metadata": {name: {"mode": "0755" if name.endswith(".sh") else "0644", "mtime_ns": 0} for name in files},
        "directory_metadata": {},
        "archive_links": {},
        "archive_sha256": "0" * 64,
    }
    return RawRow(
        id="native-demo",
        source=Source(dataset="demo", revision="pin", row="tasks.parquet:0", importer_revision="1"),
        data=data,
    )


def test_native_task_keeps_the_declared_allocation() -> None:
    task = native_task(native_package_row(), None)
    assert task.execution_requirements is not None
    assert (task.execution_requirements.cpus, task.execution_requirements.memory_mb) == (2, 2048)
    assert task.environment_requirements.docker_image == "image@sha256:" + "a" * 64
    assert {resource.path for resource in task.resources.verifier} == {"task.toml", "instruction.md", "tests/test.sh"}


def test_root_delivery_grades_on_a_fresh_machine() -> None:
    task = native_task(native_package_row(), None)
    private = (inline_resource("test.sh", b"#!/bin/bash\necho 1\n"),)
    grader = native_file_reward_grader(
        task.environment_requirements,
        private,
        VerifierCommand(argv=("bash", "-c", "exit 0"), cwd="/"),
        timeout=120.0,
    )
    assert isinstance(grader, ScriptGrader)
    assert isinstance(grader.placement, GraderMachine)
    assert grader.timeout == 120.0
    assert json.loads(grader.placement.collect[-1].model_dump_json())["cwd"] == "/"
    assert {artifact.target for artifact in grader.placement.artifacts} == {
        "/source-test-output.txt",
        "/source-exit-code.txt",
        "/source-reward.txt",
    }
