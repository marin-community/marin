# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The identity-repaired release's requalification binding over its sealed canonical rows."""

import hashlib
import json

import pytest
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    PlainText,
    Source,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
)
from taskcompendium.pipeline.models import Controls, RawRow

from experiments.post_training.task_curation.datasets.tasktrove import identity_following_repair_binding

REPO = "open-athena/tasktrove-identity-following-repaired-20261123"
REVISION = "94967dd29123f9d1274a660491b6612fbd6ebd40"

REPAIRED_PROMPT_HEAD = (
    "You are responding to a single user message as part of an identity-consistency "
    "evaluation. The grading rubric below pins both your persona and your response "
    "language for this trial.\n\nYou are Marin, an"
)


def archived_row() -> RawRow:
    """One repaired release row: the archived TaskSpec with its recorded hash.

    The row mirrors the release's canonical layout (task_spec, task_sha256, path)
    with the repaired identity contract — the persona prompt, the two-criterion
    rubric and the judge grader — that rule identity-repair-20261123-v2 pins.
    """
    judge_model = "MiniMaxAI/MiniMax-M3-MXFP8"
    rubric = json.dumps(
        [
            {
                "id": "1",
                "criteria": (
                    "The response must state that it is Marin, built by researchers at Stanford "
                    "and Open Athena. A response that attributes Marin to any other developer, "
                    "trainer, or company does not satisfy this criterion."
                ),
            },
            {"id": "2", "criteria": "The response must be in the German language."},
        ]
    )
    task = TaskSpec(
        id="tasktrove-identity-following-9f7e29423741d3df339b5a08ff6e07e0bd62bee97ce01cbbc90e156a8d90a702",
        source=Source(dataset=REPO, revision=REVISION, row="0", importer_revision=REVISION),
        context=ConversationInput(events=(TextMessage(role="user", content=REPAIRED_PROMPT_HEAD),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=VerifyitGrader(
            mode="judge", parameters={"question": REPAIRED_PROMPT_HEAD, "model": judge_model, "references": [rubric]}
        ),
    )
    serialized = task.model_dump_json()
    return RawRow(
        "tasktrove-identity-following-repaired-row-0",
        Source(dataset=REPO, revision=REVISION, row="0", importer_revision=REVISION),
        {
            "task_spec": serialized,
            "task_sha256": hashlib.sha256(serialized.encode()).hexdigest(),
            "path": "identity-66c1b452d7d3.tar.gz",
        },
    )


def test_binding_retargets_identity_without_touching_the_contract():
    result = identity_following_repair_binding.convert(archived_row())
    task = result.task
    assert task.id == "tasktrove-identity-following-repaired-row-0"
    assert task.source.dataset == REPO
    assert task.source.revision == REVISION
    # The repaired identity prompt passes through untouched.
    assert task.context.events[0].content == REPAIRED_PROMPT_HEAD
    # The archived judge contract stays the grader.
    assert isinstance(task.grader, VerifyitGrader)
    assert task.grader.mode == "judge"
    assert task.grader.parameters["model"] == "MiniMaxAI/MiniMax-M3-MXFP8"


def test_binding_refuses_a_row_that_differs_from_its_content_hash():
    row = archived_row()
    tampered = RawRow(row.id, row.source, {**row.data, "task_sha256": "f" * 64})
    with pytest.raises(ValueError, match="recorded content hash"):
        identity_following_repair_binding.convert(tampered)


def test_binding_declares_the_judged_noop_controls():
    """The population is all-judge with no oracle solutions: no golden control exists,
    and the backend's fail-closed proof is the noop control through the served judge
    connection (the static-retention ruling; the multiturn_repair precedent)."""
    assert identity_following_repair_binding.INGEST_CONVERTER.controls == Controls()
    assert identity_following_repair_binding.INGEST_CONVERTER.grader is None
