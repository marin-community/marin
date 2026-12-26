# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for the FACET-Terminal CurationRecipe conversion."""

import base64
import json

import pytest
from taskcompendium.models import Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import RawRow
from taskcompendium.runtime.resources import resource_bytes

from experiments.post_training.task_curation.datasets import facet_terminal
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows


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


def _row(document: object) -> RawRow:
    return RawRow(
        "row-0",
        Source(dataset="prepared", revision="rev", row="tasks.parquet:0", importer_revision="1"),
        {"path": "tasks.parquet:0", "task_spec": document},
    )


def test_sources_declare_a_curation_recipe_pinned_to_the_prepared_cohort():
    source = facet_terminal.sources()[0]
    assert source.pipeline is process_rows
    assert isinstance(source.config, CurationRecipe)
    recipe = source.config
    assert recipe.name == "facet-terminal-tasks-6k"
    assert recipe.version == facet_terminal.CONVERTER_VERSION
    assert facet_terminal.COUNT == 5968
    assert recipe.source == HfSource(
        facet_terminal.PREPARED_REPO,
        facet_terminal.PREPARED_REVISION,
        ("tasks.parquet",),
        SourceFormat.PARQUET,
    )
    assert recipe.convert is facet_terminal.convert


def test_license_receipt_binds_the_upstream_licence_and_release_card():
    receipt = facet_terminal.license_receipt()
    assert (receipt.dataset_id, receipt.revision) == (
        facet_terminal.PREPARED_REPO,
        facet_terminal.PREPARED_REVISION,
    )
    evidence = {item.kind: item for item in receipt.evidence}
    assert evidence["licence_file"].sha256 == facet_terminal.UPSTREAM_LICENSE_SHA256
    assert evidence["licence_file"].license_ids == ["apache-2.0"]
    assert evidence["readme_license"].url.endswith(f"/{facet_terminal.PREPARED_REVISION}/README.md")
    assert evidence["readme_license"].sha256 == facet_terminal.README_SHA256
    assert evidence["readme_license"].license_ids == ["apache-2.0"]


def test_conversion_ingests_published_task_unchanged_under_the_row_identity():
    document = json.dumps(_published_task())
    row = _row(document)
    task = facet_terminal.convert(row, ConversionContext({}, None))

    published = TaskSpec.model_validate_json(document)
    assert task == published.model_copy(update={"id": row.id, "source": row.source})
    assert task.id == row.id
    assert task.source == row.source
    (prompt,) = [event.content for event in task.context.events]
    assert prompt == "Do the task."
    resources = {resource.path: resource_bytes(resource) for resource in task.resources.verifier}
    assert resources["tests/test_state.py"] == b"def test_state():\n    assert data['secret'] == 'SECRET_ANSWER_123'\n"
    assert resources["instruction.md"] == prompt.encode()


def test_conversion_rejects_rows_without_a_task_spec_document():
    with pytest.raises(ValueError, match="no task_spec document"):
        facet_terminal.convert(_row(None), ConversionContext({}, None))
    with pytest.raises(ValueError, match="no task_spec document"):
        facet_terminal.convert(_row({"id": "nested"}), ConversionContext({}, None))
