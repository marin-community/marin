# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The answer-contract check fails a task whose declared format contradicts its own text."""

import pytest
from verifyit.spec import ExactSpec

from taskcompendium.grader import verifyit_package
from taskcompendium.models import (
    AnswerType,
    Boxed,
    ConversationInput,
    EnvironmentRequirements,
    FinalAction,
    FunctionDefinition,
    JsonAnswer,
    PlainText,
    Source,
    StatedFormat,
    TaskSpec,
    TextMessage,
)
from taskcompendium.pipeline.answer_contract import ANSWER_CONTRACT_CHECK_NAME, answer_contract_check, demanded_formats
from taskcompendium.pipeline.models import CheckStatus, GraderReadiness
from taskcompendium.pipeline.verification import grader_readiness, verify_task
from taskcompendium.submission import submission_instruction

ROW = Source(dataset="fixture", revision="1", row="0", importer_revision="1")

BOXED_DEMAND = "Put your answer inside \\boxed{}."
"""A prompt that demands a boxed answer."""


def multi_turn_task(*prompts: str, answer_format=PlainText()) -> TaskSpec:
    return TaskSpec(
        id="format-probe",
        context=ConversationInput(events=tuple(TextMessage(role="user", content=prompt) for prompt in prompts)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=answer_format,
        grader=verifyit_package(ExactSpec(expected=("answer",))).grader,
        source=ROW,
    )


def task_with(prompt: str, answer_format=PlainText()) -> TaskSpec:
    return multi_turn_task(prompt, answer_format=answer_format)


@pytest.mark.parametrize(
    ("prompt", "demands"),
    [
        (f"Solve the problem step by step. {BOXED_DEMAND}", ("boxed",)),
        ("Remember to put your answer inside \\boxed{}.", ("boxed",)),
        ("Provide the value in \\boxed{}.", ("boxed",)),
        ("Write \\boxed{...} on the last line.", ("boxed",)),
        ("We computed \\boxed{7} in the worked example.", ()),
        ("A worked example: \\boxed{x^2} is the square.", ()),
        ('Answer the question. Your output must be a valid JSON object with a "result" key.', ("json",)),
        ("Entire output should be wrapped in JSON format.", ("json",)),
        ("Wrap your entire output in JSON format.", ("json",)),
        ("Your entire output should be wrapped in JSON format.", ("json",)),
        ("Select the best choice. The last line should read: Answer is [C].", ("letter_marker",)),
        ("Write the program. Wrap code in: ```python ...```", ("fenced_code",)),
        ("List every prime under twenty as a comma-separated list.", ("list",)),
        ("Answer the following question about European history.", ()),
        ("The answer is a positive integer.", ()),
        ("Answer: yes", ()),
        ("So the answer is False.", ()),
        ("The answer is True.", ()),
        ("Choose one. Answer: C", ("letter_marker",)),
        ("Choose one. Answer: C\nThen explain your choice.", ("letter_marker",)),
        ("Choose one. Reply in the form Answer: A) 42.", ("letter_marker",)),
        ("Choose one. Reply in the form Answer: A/B.", ("letter_marker",)),
        ("Choose one. Reply in the form Answer: A. 42.", ("letter_marker",)),
        ("State the chosen option like: Correct option: [B].", ("letter_marker",)),
        ("Mark it as Selected answer = [C].", ("letter_marker",)),
        ("Write Chosen option -> [D] on the last line.", ("letter_marker",)),
        ("Choose one. <Answer: C>", ("letter_marker",)),
        ("Choose one. <<B>>", ("letter_marker",)),
        ("Choose several. [[A, C]]", ("letter_marker",)),
        ("Answer:\nI do agree that Croatia is further south.", ()),
        ("ANSWER: A tonsillectomy removes the tonsils.", ()),
        ("Question and answer: Q: Can we conclude the measure is 30 degrees?", ()),
        ("answer: M. Roshdy (Égypte) was the minister.", ()),
        ("of the form Answer: $Answer ... where $Answer is the answer", ()),
        ("The answer is an integer between 6 and 9.", ()),
        ("Is the sky blue?\nResponse format: yes or no.", ()),
        ('Is {"a": 1} valid JSON? Answer yes or no.', ()),
        ("Explain why this is not valid JSON: {a:1}", ()),
        ("Rewrite the paragraph based on the given format: title, then summary.", ()),
        ("What is 6*7? Reply with the number only. Do not use \\boxed{}.", ()),
        ("Do not answer in JSON.", ()),
        ("Do not put your answer in a fenced code block.", ()),
        ("Never return JSON. Answer in prose.", ()),
        ("Do not use \\boxed{}. Put your answer inside \\boxed{} instead.", ("boxed",)),
        ("Fit the data to the following format: Name - Age", ()),
    ],
)
def test_demanded_formats_name_the_families_the_prompt_states(prompt, demands):
    assert demanded_formats(task_with(prompt)) == demands


def test_plain_text_fails_when_the_text_demands_a_boxed_answer():
    """The appended plain-text instruction contradicts the source demand."""
    result = answer_contract_check(task_with(BOXED_DEMAND))
    assert result.status is CheckStatus.FAIL
    assert result.check == ANSWER_CONTRACT_CHECK_NAME


def test_a_native_action_task_passes_beside_a_tool_calling_prompt():
    """FinalAction appends no instruction, so a tool-calling prompt's JSON demand cannot contradict it.

    A native-action task has no other declaration to carry the demand.
    """
    task = TaskSpec(
        id="format-probe",
        context=ConversationInput(
            events=(
                TextMessage(
                    role="system",
                    content=(
                        "Call exactly one tool. Tool arguments must be valid JSON. "
                        "Respond with a JSON object holding the tool name and its arguments."
                    ),
                ),
                TextMessage(role="user", content="Add 2 and 3."),
            )
        ),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.NATIVE_ACTION,
        answer_format=FinalAction(),
        final_tools=(FunctionDefinition(name="submit_answer", parameters={"type": "object"}),),
        grader=verifyit_package(ExactSpec(expected=("answer",))).grader,
        source=ROW,
    )
    assert demanded_formats(task) == ("json",)
    result = answer_contract_check(task)
    assert result.status is CheckStatus.PASS


@pytest.mark.parametrize(
    ("prompt", "answer_format", "status"),
    [
        (BOXED_DEMAND, StatedFormat(), CheckStatus.PASS),
        (BOXED_DEMAND, Boxed(), CheckStatus.PASS),
        ("Answer as a JSON object.", JsonAnswer(), CheckStatus.PASS),
        ("Answer as a JSON object.", PlainText(), CheckStatus.FAIL),
        ("Name the primary colors as a comma-separated list.", PlainText(), CheckStatus.PASS),
        ("Put your answer inside \\boxed{} as a comma-separated list.", PlainText(), CheckStatus.FAIL),
        ("What is the capital of France?", PlainText(), CheckStatus.PASS),
    ],
)
def test_the_declared_format_must_agree_with_the_stated_demand(prompt, answer_format, status):
    assert answer_contract_check(task_with(prompt, answer_format)).status is status


@pytest.mark.parametrize(
    ("prompts", "demands", "status"),
    [
        ((BOXED_DEMAND, "What is the capital of France?"), (), CheckStatus.PASS),
        (("What is the capital of France?", BOXED_DEMAND), ("boxed",), CheckStatus.FAIL),
    ],
    ids=["earlier-turn", "final-turn"],
)
def test_only_a_final_turn_demand_contradicts_the_appended_instruction(prompts, demands, status):
    """The runtime appends its instruction beside the final user turn, so an earlier turn's
    demand cannot contradict it."""
    task = multi_turn_task(*prompts)
    assert demanded_formats(task) == demands
    assert answer_contract_check(task).status is status


def test_a_converter_written_plain_text_instruction_owns_the_contract():
    """A ``PlainText`` that carries an instruction replaces the generic turn, so the check defers."""
    prompt = "Sort the following words alphabetically: Zebra, Apple, Mango.\nReturn them as a comma-separated list."
    converter_written = PlainText(instruction="Reply with only the sorted words as a comma-separated list.")
    assert answer_contract_check(task_with(prompt, converter_written)).status is CheckStatus.PASS
    # The instruction, not the format type, is what keeps a demanded box from failing.
    assert answer_contract_check(task_with(BOXED_DEMAND, converter_written)).status is CheckStatus.PASS
    assert answer_contract_check(task_with(BOXED_DEMAND, PlainText())).status is CheckStatus.FAIL


def test_verify_task_reports_a_failed_contract_alongside_the_grader_controls():
    task = task_with(BOXED_DEMAND, PlainText())
    checks = {check.check: check.status for check in verify_task(task)}
    assert checks[ANSWER_CONTRACT_CHECK_NAME] is CheckStatus.FAIL
    assert checks["empty"] is CheckStatus.PASS
    assert checks["reference"] is CheckStatus.PASS
    assert checks["perturbed"] is CheckStatus.PASS
    # The contract rejects the task's declared format, not the grader, so the grader stays ready.
    assert grader_readiness(verify_task(task)) is GraderReadiness.READY


def test_an_ejection_wrapped_stated_format_passes_without_an_appended_instruction():
    """The runtime presents the wrapped format, so the check reads that format too."""
    task = task_with(BOXED_DEMAND, FinalAction(normal_submission=StatedFormat()))
    assert answer_contract_check(task).status is CheckStatus.PASS
    assert submission_instruction(task.answer_format) == ""
