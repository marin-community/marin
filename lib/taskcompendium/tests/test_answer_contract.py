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
        ("Solve the problem step by step. Put your answer inside \\boxed{}.", ("boxed",)),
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
        ("Fit the data to the following format: Name - Age", ()),
    ],
)
def test_demanded_formats_name_the_families_the_prompt_states(prompt, demands):
    assert demanded_formats(task_with(prompt)) == demands


def test_plain_text_fails_when_the_text_demands_a_boxed_answer():
    """The appended plain-text instruction contradicts the source demand."""
    result = answer_contract_check(task_with("Put your answer inside \\boxed{}."))
    assert result.status is CheckStatus.FAIL
    assert result.check == "answer_contract"
    assert "boxed" in result.detail


def test_a_native_action_task_passes_beside_a_tool_calling_system_prompt():
    """FinalAction appends no instruction, so a tool-calling prompt's JSON wording cannot contradict it.

    The runtime presents the action call itself; `blend_task` forces `FinalAction` for
    native-action tasks, so there is no alternative declaration to suggest.
    """
    task = TaskSpec(
        id="format-probe",
        context=ConversationInput(
            events=(
                TextMessage(
                    role="user",
                    content=(
                        "Call exactly one tool. Tool arguments must be valid JSON. "
                        "Response format: call exactly one tool."
                    ),
                ),
            )
        ),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.NATIVE_ACTION,
        answer_format=FinalAction(),
        final_tools=(FunctionDefinition(name="submit_answer", parameters={"type": "object"}),),
        grader=verifyit_package(ExactSpec(expected=("answer",))).grader,
        source=ROW,
    )
    result = answer_contract_check(task)
    assert result.status is CheckStatus.PASS


@pytest.mark.parametrize(
    ("prompt", "answer_format", "status"),
    [
        ("Put your answer inside \\boxed{}.", StatedFormat(), CheckStatus.PASS),
        ("Put your answer inside \\boxed{}.", Boxed(), CheckStatus.PASS),
        ("Answer as a JSON object.", JsonAnswer(), CheckStatus.PASS),
        ("Answer as a JSON object.", PlainText(), CheckStatus.FAIL),
        ("Name the primary colors as a comma-separated list.", PlainText(), CheckStatus.PASS),
        ("Put your answer inside \\boxed{} as a comma-separated list.", PlainText(), CheckStatus.FAIL),
        ("What is the capital of France?", PlainText(), CheckStatus.PASS),
    ],
)
def test_the_declared_format_must_agree_with_the_stated_demand(prompt, answer_format, status):
    assert answer_contract_check(task_with(prompt, answer_format)).status is status


def test_a_demand_in_an_earlier_turn_is_not_beside_the_appended_instruction():
    """The runtime appends its instruction beside the final user turn, so an earlier turn's
    demand cannot contradict it."""
    task = multi_turn_task("Put your answer inside \\boxed{}.", "What is the capital of France?")
    assert demanded_formats(task) == ()
    assert answer_contract_check(task).status is CheckStatus.PASS


def test_a_demand_in_the_final_turn_still_contradicts_plain_text():
    task = multi_turn_task("What is the capital of France?", "Put your answer inside \\boxed{}.")
    assert demanded_formats(task) == ("boxed",)
    assert answer_contract_check(task).status is CheckStatus.FAIL


def test_a_converter_written_plain_text_instruction_owns_the_contract():
    """A ``PlainText`` that carries an instruction agrees with the source text by construction.

    The Reasoning Gym converters write their own instruction (``reasoning_gym_answer_format``),
    so a puzzle demanding a comma-separated list passes: the converter's instruction asks for
    that list, and the runtime appends nothing generic beside it. The instruction is built
    inline because a library test cannot import from ``experiments``.
    """
    prompt = "Sort the following words alphabetically: Zebra, Apple, Mango.\n" "Return them as a comma-separated list."
    converter_written = PlainText(
        instruction="Reply with only the sorted words as a comma-separated list. "
        "Omit explanations, answer labels, and Markdown fences."
    )
    assert answer_contract_check(task_with(prompt, converter_written)).status is CheckStatus.PASS
    # A plain reply can be a comma-separated list, so the bare declaration passes the same way.
    assert answer_contract_check(task_with(prompt, PlainText())).status is CheckStatus.PASS


def test_verify_task_reports_a_failed_contract_alongside_the_grader_controls():
    task = task_with("Put your answer inside \\boxed{}.", PlainText())
    checks = {check.check: check.status for check in verify_task(task)}
    assert checks[ANSWER_CONTRACT_CHECK_NAME] is CheckStatus.FAIL
    assert checks["empty"] is CheckStatus.PASS
    assert checks["reference"] is CheckStatus.PASS
    assert checks["perturbed"] is CheckStatus.PASS
    # The contract rejects the task's declared format, not the grader, so the grader stays ready.
    assert grader_readiness(verify_task(task)) is GraderReadiness.READY


def test_an_ejection_wrapped_stated_format_passes_without_an_appended_instruction():
    """The runtime presents the wrapped format, so the check reads that format too."""
    task = task_with("Put your answer inside \\boxed{}.", FinalAction(normal_submission=StatedFormat()))
    assert answer_contract_check(task).status is CheckStatus.PASS
    assert submission_instruction(task.answer_format) == ""
