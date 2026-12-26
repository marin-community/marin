# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for the FACET-Terminal CurationRecipe conversion."""

import base64
import hashlib
import json

import pytest
from taskcompendium.models import Source
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import RawRow
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets import facet_terminal


def _published_task() -> dict:
    verifier = b"def test_state():\n    assert data['secret'] == 'SECRET_ANSWER_123'\n"
    return {
        "id": "published-task",
        "context": {"events": [{"type": "message", "role": "user", "content": "Do the task."}]},
        "environment_requirements": {
            "command_semantics": "linux_process",
            "docker_image": "ubuntu@sha256:" + "a" * 64,
        },
        "answer_type": "workspace_state",
        "answer_format": {"kind": "plain_text"},
        "grader": {"kind": "none", "reason": "native Harbor package", "contract": {}},
        "source": {"dataset": "d", "revision": "r", "row": "source.parquet:0", "importer_revision": "old"},
        "resources": {
            "verifier": [
                {
                    "path": "tests/test_state.py",
                    "source": {
                        "kind": "inline_file",
                        "content_base64": base64.b64encode(verifier).decode(),
                    },
                    "mode": "0644",
                },
                {
                    "path": "tests/test.sh",
                    "source": {
                        "kind": "inline_file",
                        "content_base64": base64.b64encode(b"#!/bin/bash\n").decode(),
                    },
                    "mode": "0755",
                },
                {
                    "path": "instruction.md",
                    "source": {
                        "kind": "inline_file",
                        "content_base64": base64.b64encode(b"Do the task.").decode(),
                    },
                    "mode": "0644",
                },
            ],
            "oracle": [
                {
                    "path": "solution/solve.sh",
                    "source": {
                        "kind": "inline_file",
                        "content_base64": base64.b64encode(b"#!/bin/sh\n").decode(),
                    },
                    "mode": "0755",
                }
            ],
        },
        "schema_version": "0.31",
    }


def _row(document: object, *, task_sha256: str | None = None) -> RawRow:
    if task_sha256 is None and isinstance(document, str):
        task_sha256 = hashlib.sha256(document.encode("utf-8")).hexdigest()
    return RawRow(
        "row-0",
        Source(dataset="prepared", revision="rev", row="tasks.parquet:0", importer_revision="1"),
        {"path": "tasks.parquet:0", "task_spec": document, "task_sha256": task_sha256},
    )


def test_conversion_ingests_published_task_unchanged_under_the_row_identity():
    document = json.dumps(_published_task())
    row = _row(document)
    task = facet_terminal.convert(row, ConversionContext({}, None))

    assert task.id == row.id
    assert task.source == row.source
    (prompt,) = [event.content for event in task.context.events]
    assert prompt == "Do the task."
    resources = {resource.path: resource_bytes(resource) for resource in task.resources.verifier}
    assert resources["tests/test_state.py"] == b"def test_state():\n    assert data['secret'] == 'SECRET_ANSWER_123'\n"
    assert resources["instruction.md"] == prompt.encode()


def test_conversion_preserves_the_published_verifier_group():
    payload = _published_task()
    verifier = {
        "test.sh": (b"#!/bin/bash\npytest /tests/test_state.py\n", "0755"),
        "test_state.py": (b"def test_state():\n    assert data['secret'] == 'SECRET_ANSWER_123'\n", "0644"),
    }
    payload["resources"] = {
        "verifier": [
            {
                "path": path,
                "source": {"kind": "inline_file", "content_base64": base64.b64encode(content).decode()},
                "mode": mode,
            }
            for path, (content, mode) in verifier.items()
        ]
    }
    task = facet_terminal.convert(_row(json.dumps(payload)), ConversionContext({}, None))

    published = {resource.path: (resource_bytes(resource), resource.mode) for resource in task.resources.verifier}
    assert published == verifier


def test_conversion_rejects_rows_without_a_task_spec_document():
    with pytest.raises(ValueError, match="no task_spec document"):
        facet_terminal.convert(_row(None), ConversionContext({}, None))
    with pytest.raises(ValueError, match="no task_spec document"):
        facet_terminal.convert(_row({"id": "nested"}), ConversionContext({}, None))


def test_conversion_rejects_a_task_spec_that_differs_from_its_recorded_sha256():
    document = json.dumps(_published_task())
    row = _row(document, task_sha256="0" * 64)
    with pytest.raises(ValueError, match="task_sha256"):
        facet_terminal.convert(row, ConversionContext({}, None))


def test_conversion_rejects_an_agentic_task_without_an_environment():
    payload = _published_task()
    payload["environment_requirements"] = {
        "command_semantics": "linux_process",
        "capabilities": ["shell", "filesystem", "process"],
    }
    row = _row(json.dumps(payload))
    with pytest.raises(ValueError, match="no usable environment"):
        facet_terminal.convert(row, ConversionContext({}, None))
