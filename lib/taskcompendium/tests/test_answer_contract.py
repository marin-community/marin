# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The answer-contract check fails a task whose declared format contradicts its own text."""

import pytest
from verifyit.spec import ExactSpec, JudgeSpec

from taskcompendium.grader import verifyit_package
from taskcompendium.models import (
    AnswerType,
    Boxed,
    ConversationInput,
    EnvironmentRequirements,
    JsonAnswer,
    PlainText,
    Source,
    StatedFormat,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.answer_contract import answer_contract_check, demanded_formats
from taskcompendium.pipeline.models import CheckStatus
from taskcompendium.pipeline.verification import verify_task

ROW = Source(dataset="fixture", revision="1", row="0", importer_revision="1")


def task_with(prompt: str, answer_format=PlainText()) -> TaskSpec:
    return TaskSpec(
        id="format-probe",
        context=ConversationInput(events=(TextMessage(role="user", content=prompt),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=answer_format,
        grader=verifyit_package(ExactSpec(expected=("answer",))).grader,
        source=ROW,
    )


@pytest.mark.parametrize(
    ("prompt", "demands"),
    [
        ("Solve the problem step by step. Put your answer inside \\boxed{}.", ("boxed",)),
        ("Remember to put your answer inside \\boxed{}.", ("boxed",)),
        ("Answer the question. Your output must be a valid JSON object with a \"result\" key.", ("json",)),
        ("Select the best choice. The last line should read: Answer is [C].", ("letter_marker",)),
        ("Write the program. Wrap code in: ```python ...```", ("fenced_code",)),
        ("List every prime under twenty as a comma-separated list.", ("list",)),
        ("Answer the following question about European history.", ()),
    ],
)
def test_demanded_formats_name_the_families_the_prompt_states(prompt, demands):
    assert demanded_formats(task_with(prompt)) == demands


def test_plain_text_fails_when_the_text_demands_a_boxed_answer():
    """The audit's core case: the appended plain-text instruction contradicts the source demand."""
    result = answer_contract_check(task_with("Put your answer inside \\boxed{}."))
    assert result.status is CheckStatus.FAIL
    assert result.check == "answer_contract"
    assert "boxed" in result.detail


def test_stated_format_passes_by_construction():
    result = answer_contract_check(task_with("Put your answer inside \\boxed{}.", StatedFormat()))
    assert result.status is CheckStatus.PASS


@pytest.mark.parametrize(
    ("answer_format", "status"),
    [
        (Boxed(), CheckStatus.PASS),
        (PlainText(), CheckStatus.FAIL),
    ],
)
def test_boxed_declaration_agrees_with_a_boxed_demand(answer_format, status):
    assert answer_contract_check(task_with("Put your answer inside \\boxed{}.", answer_format)).status is status


def test_json_declaration_agrees_with_a_json_demand():
    assert answer_contract_check(task_with("Answer as a JSON object.", JsonAnswer())).status is CheckStatus.PASS
    assert answer_contract_check(task_with("Answer as a JSON object.", PlainText())).status is CheckStatus.FAIL


def test_plain_text_with_no_demand_passes():
    assert answer_contract_check(task_with("What is the capital of France?")).status is CheckStatus.PASS


def test_verify_task_places_the_check_before_the_controls():
    task = task_with("Put your answer inside \\boxed{}.", StatedFormat())
    checks = verify_task(task)
    assert [(check.check, check.status) for check in checks][0] == ("answer_contract", CheckStatus.PASS)


def test_a_judged_task_with_no_format_demand_passes():
    task = TaskSpec(
        id="judge-probe",
        context=ConversationInput(events=(TextMessage(role="user", content="Explain the ruling."),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=verifyit_package(JudgeSpec(references=("a ruling reference",))).grader,
        source=ROW,
    )
    assert answer_contract_check(task).status is CheckStatus.PASS
