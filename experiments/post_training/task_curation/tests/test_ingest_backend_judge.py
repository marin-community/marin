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
import taskcompendium.pipeline.controls as controls_module
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    PlainText,
    ResourceGroups,
    Source,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
)
from taskcompendium.pipeline.models import CheckResult, CheckStatus, Controls, Reply
from taskcompendium.runtime.resources import inline_resource
from verifyit.modes.grade_judge import JudgeConnection
from verifyit.spec import RUBRIC_CHECKLIST, JudgeSpec, McqSpec

from experiments.post_training.task_curation.difficulty_config import TOGETHER_BASE_URL
from experiments.post_training.task_curation.ingest_stages import backend
from experiments.post_training.task_curation.ingest_stages.backend import (
    TOGETHER_API_KEY_ENV,
    control_pass,
    sampled_task_controls,
    served_judge,
)
from experiments.post_training.task_curation.ingest_stages.submission import WORKER_SECRETS

FIXTURE_SOURCE = Source(dataset="fixture/judged", revision="0" * 40, row="row-0", importer_revision="0" * 40)


def parameters_table(spec) -> dict:
    """The spec's fields as the JSON parameter table a VerifyitGrader carries."""
    return json.loads(json.dumps(dataclasses.asdict(spec)))


def judged_task(pinned_model: str = "") -> TaskSpec:
    spec = JudgeSpec(
        rubric=RUBRIC_CHECKLIST,
        criteria=("The answer satisfies the recorded criterion.",),
        question="Answer the question.",
        model=pinned_model,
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


def test_a_pinned_glm_relay_name_routes_to_its_together_identity(monkeypatch) -> None:
    """The declared judge serves under its own Together identity (ruling 2026-11-30).

    The mopd repair's specs pin the relay-local heavy-tier name ``glm-5.3``;
    the shared Together route serves that judge as ``zai-org/GLM-5.3``, so the
    connection carries the provider-name mapping and the default stays the
    sanctioned Flash substitute for specs that pin no model.
    """
    monkeypatch.setenv(TOGETHER_API_KEY_ENV, "credential")
    task = judged_task(pinned_model="glm-5.3")
    judge = served_judge([exact_task(), task])
    assert isinstance(judge, JudgeConnection)
    assert judge.model_routes == {"glm-5.3": "zai-org/GLM-5.3"}
    assert judge.default_model == "zai-org/GLM-5.3-Flash"


def test_a_pinned_model_the_route_serves_directly_needs_no_mapping(monkeypatch) -> None:
    monkeypatch.setenv(TOGETHER_API_KEY_ENV, "credential")
    task = judged_task(pinned_model="zai-org/GLM-5.3")
    judge = served_judge([task])
    assert isinstance(judge, JudgeConnection)
    assert judge.model_routes == {"glm-5.3": "zai-org/GLM-5.3"}


def test_an_unmapped_pinned_model_fails_closed(monkeypatch) -> None:
    """A pinned judge name the route cannot serve is a tooling bug, not a 404 later.

    The provider-name mapping's membership is the qualification; an unmapped
    name fails the served-judge resolution closed rather than surfacing as a
    provider 404 on every judged control.
    """
    monkeypatch.setenv(TOGETHER_API_KEY_ENV, "credential")
    with pytest.raises(ValueError, match="no served route"):
        served_judge([judged_task(pinned_model="openai/gpt-4o-mini")])


def test_a_missing_credential_fails_closed(monkeypatch) -> None:
    monkeypatch.delenv(TOGETHER_API_KEY_ENV, raising=False)
    with pytest.raises(ValueError, match=TOGETHER_API_KEY_ENV):
        served_judge([judged_task()])


def test_a_forwarded_secret_bundle_binds_the_route(monkeypatch, tmp_path) -> None:
    """The prepare worker receives the credential through the mounted bundle, not the env.

    The first backend-oracle run failed in-region because the lookup read only
    ``os.environ`` while iris forwards the secret as a mounted file bundle; the
    resolution reads the bundle first and falls back to the environment.
    """
    monkeypatch.delenv(TOGETHER_API_KEY_ENV, raising=False)
    monkeypatch.setattr("rigging.secrets.secret_path", lambda name, directory=None: tmp_path / name)
    (tmp_path / TOGETHER_API_KEY_ENV).write_text("credential\n")
    judge = served_judge([judged_task()])
    assert judge is not None
    assert judge.base_url == TOGETHER_BASE_URL


def test_worker_jobs_receive_the_judge_credential() -> None:
    assert "TOGETHER_API_KEY" in WORKER_SECRETS


def test_a_judged_noop_control_passes_on_its_local_fail_closed_zero(monkeypatch, tmp_path) -> None:
    """Coordinator ruling 2026-11-30: the judged noop arm's local zero or rejected
    submission IS the fail-closed proof. The production judged empty control runs the
    real grade path — an empty reply is decided locally (the submission rejection or
    the spec's own empty-output policy) — and the stage passes it. A judge grades
    nothing on an empty candidate."""
    task = judged_task()
    monkeypatch.setenv(TOGETHER_API_KEY_ENV, "credential")
    judge = served_judge([task])
    assert isinstance(judge, JudgeConnection)

    oracle_bearing, checks = sampled_task_controls(task, Controls(), None, judge)
    assert oracle_bearing is False
    assert [(check.check, check.status) for check in checks] == [("empty", CheckStatus.PASS)]


def test_a_judged_nonempty_local_zero_still_refuses_control_pass(monkeypatch, tmp_path) -> None:
    """The exemption is scoped to the empty arm: a non-empty judged submission decided
    by a local gate still fails the stage closed. The golden arm runs on an
    oracle-bearing judged task."""
    task = judged_task().model_copy(
        update={"resources": ResourceGroups(oracle=(inline_resource("solution/answer.txt", b"the answer"),))}
    )
    monkeypatch.setenv(TOGETHER_API_KEY_ENV, "credential")
    judge = served_judge([task])
    monkeypatch.setattr(controls_module, "grades_with_judge", lambda grader: True)
    monkeypatch.setattr(
        controls_module, "grade_task", lambda task, attempt, judge_connection=None: GradeResult(Outcome.GRADED, 0.0)
    )
    controls = Controls(golden=lambda task: Reply(TextMessage(role="assistant", content="a real reply")))

    with pytest.raises(ValueError, match="reference or noop grading control failed"):
        control_pass([task], controls, None, judge, str(tmp_path), "reference or noop grading control failed")


def test_a_golden_infra_error_beside_its_passing_noop_is_the_typed_retry(monkeypatch, tmp_path) -> None:
    """A refused row's passing checks are not defects: one golden infrastructure error beside
    its passing noop arm is the typed CONTROL_INFRASTRUCTURE_FAILED retry, not the admission
    refusal (the 2026-12-01 forge-main prepare rerun: the d09.urban_plan_evaluation/11 fork/exec
    workspace refusal defeated the retry's own classification)."""
    monkeypatch.setattr(
        backend,
        "sampled_task_controls",
        lambda task, controls, machines, judge=None: (
            True,
            [
                CheckResult(check="golden", status=CheckStatus.INFRA_ERROR, detail="the oracle machine ended"),
                CheckResult(check="empty", status=CheckStatus.PASS, detail="graded: reward=0.0; expected=0.0"),
            ],
        ),
    )

    with pytest.raises(ValueError, match="CONTROL_INFRASTRUCTURE_FAILED"):
        control_pass([judged_task()], Controls(), None, None, str(tmp_path), "reference or noop grading control failed")
