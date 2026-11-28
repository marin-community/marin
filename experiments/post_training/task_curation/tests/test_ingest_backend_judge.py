# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The backend stage's served judge: Together GLM-5.3-Flash through the Together credential.

Judge-graded controls must be decided by a real judge — a local gate is never a judge
verdict. The declared third-party judges cannot be served, so the stage binds the
sanctioned substitute (the source-judge-substitution ruling) through the existing
Together credential resolution, and fails closed when the credential is absent.
"""

import dataclasses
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
from verifyit.modes.grade_judge import JudgeConnection
from verifyit.spec import RUBRIC_CHECKLIST, JudgeSpec, McqSpec

from experiments.post_training.task_curation.difficulty_config import TOGETHER_BASE_URL
from experiments.post_training.task_curation.ingest_stages.backend import (
    TOGETHER_API_KEY_ENV,
    served_judge,
)
from experiments.post_training.task_curation.ingest_stages.submission import WORKER_SECRETS

FIXTURE_SOURCE = Source(dataset="fixture/judged", revision="0" * 40, row="row-0", importer_revision="0" * 40)


def parameters_table(spec) -> dict:
    """The spec's fields as the JSON parameter table a VerifyitGrader carries."""
    return json.loads(json.dumps(dataclasses.asdict(spec)))


def judged_task() -> TaskSpec:
    spec = JudgeSpec(
        rubric=RUBRIC_CHECKLIST,
        criteria=("The answer satisfies the recorded criterion.",),
        question="Answer the question.",
    )
    grader = VerifyitGrader(mode="judge", parameters=parameters_table(spec))
    return TaskSpec(
        id="judge-fixture",
        source=FIXTURE_SOURCE,
        context=ConversationInput(events=(TextMessage(role="user", content="Answer the question."),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=grader,
    )


def exact_task() -> TaskSpec:
    grader = VerifyitGrader(mode="mcq", parameters=parameters_table(McqSpec("A", options=4)))
    return TaskSpec(
        id="mcq-fixture",
        source=FIXTURE_SOURCE,
        context=ConversationInput(events=(TextMessage(role="user", content="Pick a letter."),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=grader,
    )


def test_a_population_without_judged_tasks_binds_no_connection(monkeypatch) -> None:
    monkeypatch.delenv(TOGETHER_API_KEY_ENV, raising=False)
    assert served_judge([exact_task()]) is None
    assert served_judge([exact_task(), exact_task()]) is None


def test_a_judged_population_binds_the_substitute_route(monkeypatch) -> None:
    monkeypatch.setenv(TOGETHER_API_KEY_ENV, "credential")
    judge = served_judge([exact_task(), judged_task()])
    assert isinstance(judge, JudgeConnection)
    assert judge.base_url == TOGETHER_BASE_URL
    assert judge.default_model == "zai-org/GLM-5.3-Flash"


def test_a_missing_credential_fails_closed(monkeypatch) -> None:
    monkeypatch.delenv(TOGETHER_API_KEY_ENV, raising=False)
    with pytest.raises(ValueError, match=TOGETHER_API_KEY_ENV):
        served_judge([judged_task()])


def test_worker_jobs_receive_the_judge_credential() -> None:
    assert "TOGETHER_API_KEY" in WORKER_SECRETS
