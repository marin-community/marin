# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from uuid import uuid4

from taskcompendium.models import ConversationInput, TaskSpec, TextMessage

from experiments.post_training.task_curation.atlas_task_index import indexed_task
from experiments.post_training.task_curation.tests.prebuilt_fixtures import prebuilt_task


def test_content_identity_survives_execution_ids_but_changes_with_the_task_contract():
    original = TaskSpec.model_validate(json.loads(prebuilt_task("upstream-run-one")["lowered_task_spec"])["task"])
    repeated = original.model_copy(
        update={
            "id": "upstream-run-two",
            "source": original.source.model_copy(update={"importer_revision": "b" * 40, "revision": "second-run"}),
        }
    )
    changed = repeated.model_copy(
        update={
            "context": ConversationInput(events=(TextMessage(role="user", content="A different problem"),)),
        }
    )
    bindings = dict(identity_definition_id=uuid4(), payload_artifact_id=uuid4(), grader_definition_id=None)
    rows = [
        indexed_task(task.model_dump_json(), payload_row=i, ordinal=i, **bindings)
        for i, task in enumerate((original, repeated, changed))
    ]
    assert rows[0][0].task_id == rows[1][0].task_id
    assert rows[0][0].task_version != rows[1][0].task_version
    assert rows[1][0].task_id != rows[2][0].task_id
    assert [row[1].upstream_task_id for row in rows] == ["upstream-run-one", "upstream-run-two", "upstream-run-two"]
    assert [row[1].ordinal for row in rows] == [0, 1, 2]
