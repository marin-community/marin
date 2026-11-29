# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind TaskCompendium's content identity to Atlas database membership inputs."""

from hashlib import sha256
from uuid import UUID

from finestore.atlas.inputs import TaskIndexInput, TaskOccurrenceInput
from taskcompendium.identity import task_identity
from taskcompendium.models import TaskSpec


def indexed_task(
    encoded: str,
    *,
    identity_definition_id: UUID,
    payload_artifact_id: UUID,
    payload_row: int,
    ordinal: int,
    grader_definition_id: UUID | None,
) -> tuple[TaskIndexInput, TaskOccurrenceInput]:
    """Keep content identity stable while retaining exact bytes and upstream aliases.

    The identity definition pins taskcompendium.identity.task_identity and its
    code revision. It excludes id/source/tags/labels, and retains every execution,
    grading and resource contract. The caller verifies that stored definition.
    """
    task = TaskSpec.model_validate_json(encoded)
    content_id = task_identity(task)
    version = sha256(encoded.encode()).hexdigest()
    return (
        TaskIndexInput(
            task_id=content_id,
            identity_definition_id=identity_definition_id,
            task_version=version,
            payload_artifact_id=payload_artifact_id,
            payload_row=payload_row,
            task_type=None,
            grader_definition_id=grader_definition_id,
        ),
        TaskOccurrenceInput(
            ordinal=ordinal,
            task_id=content_id,
            upstream_task_id=task.id,
            source_row=task.source.row,
            task_version=version,
            payload_artifact_id=payload_artifact_id,
            payload_row=payload_row,
        ),
    )
