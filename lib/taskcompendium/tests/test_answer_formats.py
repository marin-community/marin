# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Answer formats extract submissions and shape model-visible requests without revealing the answer."""

import json
from dataclasses import replace

import pytest
from rltypes.grading import Outcome
from rltypes.rollouts import ChatMessage, ToolCall
from verifyit.spec import (
    EmptyOutputPolicy,
    ExactSpec,
    FunctionCall,
    NumericSpec,
    PredictedActionSpec,
    StructuredExactSpec,
)

from taskcompendium.ejection import enable_ejection, mark_unsolvable
from taskcompendium.grader import verifyit_package
from taskcompendium.grading import answer_submission, grade_answer
from taskcompendium.models import (
    ActionSubmission,
    AnswerCall,
    AnswerType,
    Boxed,
    EnvironmentRequirements,
    FinalAction,
    FunctionDefinition,
    GradingAttempt,
    JsonAnswer,
    JsonValueAnswer,
    PlainText,
    Source,
    TaskSpec,
)
from taskcompendium.submission import chat_request, render_instruction, submission_compatibility


def _revised(task: TaskSpec, **update) -> TaskSpec:
    """Rebuild a task with changed fields, applying TaskSpec validation."""
    return TaskSpec.model_validate({**dict(task), **update})


def _attempt(task, response):
    return GradingAttempt((*task.context, response))


def _reply(content: str) -> ChatMessage:
    return ChatMessage(role="assistant", content=content)


def _tool_call(call_id: str, name: str, arguments: object) -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=json.dumps(arguments, separators=(",", ":"), ensure_ascii=False))


def _answer_action(answer: str, name: str = "submit_answer") -> ChatMessage:
    return ChatMessage(role="assistant", tool_calls=(_tool_call("call-answer", name, {"answer": answer}),))


@pytest.fixture
def specification() -> TaskSpec:
    return TaskSpec(
        id="arithmetic-7-plus-5",
        context=(ChatMessage(role="user", content="What is 7 + 5?"),),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.NUMBER,
        answer_format=PlainText(),
        grader=verifyit_package(NumericSpec("12.0", tolerance_abs=0.0, tolerance_rel=0.0)).grader,
        source=Source(dataset="hand-authored", revision="2026-09-16", row="arithmetic-7-plus-5", importer_revision="1"),
    )


@pytest.mark.parametrize(
    "answer_format,response,status,reward",
    [
        (PlainText(), "12", Outcome.GRADED, 1.0),
        (PlainText(), "not a number", Outcome.SUBMISSION_FAILURE, 0.0),
        (JsonAnswer(), '{"answer":"12"}', Outcome.GRADED, 1.0),
        (JsonAnswer(), '{"answer":"13"}', Outcome.GRADED, 0.0),
        (JsonAnswer(), '{"answer":"12"', Outcome.SUBMISSION_FAILURE, 0.0),
        (JsonAnswer(), '{"answer":[12]}', Outcome.SUBMISSION_FAILURE, 0.0),
    ],
)
def test_answer_formats_distinguish_wrong_and_malformed_submissions(
    specification, answer_format, response, status, reward
):
    task = _revised(specification, answer_format=answer_format)
    result = grade_answer(task, _attempt(task, _reply(response)))
    assert (result.status, result.reward) == (status, reward)


def test_json_answer_grades_fenced_numeric_reply(specification):
    task = _revised(specification, answer_format=JsonAnswer())
    reply = _reply('```json\n{"answer": 12}\n```')
    result = grade_answer(task, _attempt(task, reply))
    assert (result.status, result.reward) == (Outcome.GRADED, 1.0)


@pytest.mark.parametrize(
    "response,reward",
    [
        ('{"answer": 12}', 1.0),
        ('{"answer": 12.0}', 1.0),
        ('{"answer": 13}', 0.0),
    ],
)
def test_json_answer_grades_finite_numbers_on_number_tasks(specification, response, reward):
    task = _revised(specification, answer_format=JsonAnswer())
    result = grade_answer(task, _attempt(task, _reply(response)))
    assert (result.status, result.reward) == (Outcome.GRADED, reward)


@pytest.mark.parametrize(
    "expected,response,reward",
    [
        ("9007199254740993", '{"answer": 9007199254740993.0}', 1.0),
        ("9007199254740992", '{"answer": 9007199254740993.0}', 0.0),
        ("1e-400", '{"answer": 1e-400}', 1.0),
    ],
)
def test_json_answer_preserves_numeric_literal_for_exact_grading(specification, expected, response, reward):
    task = _revised(
        specification,
        answer_format=JsonAnswer(),
        grader=verifyit_package(NumericSpec(expected, tolerance_abs=0.0, tolerance_rel=0.0)).grader,
    )
    result = grade_answer(task, _attempt(task, _reply(response)))
    assert (result.status, result.reward) == (Outcome.GRADED, reward)


@pytest.mark.parametrize(
    "response",
    [
        'The answer is below.\n```json\n{"answer": 12}\n```',
        '```json\n{"answer": 12}\n```\nMore text',
        '```json\n{"answer": 12}\n```\n```json\n{"answer": 13}\n```',
        '{"answer": true}',
        '{"answer": NaN}',
        '{"answer": 1e400}',
        '{"answer": 12, "answer": 13}',
    ],
)
def test_json_answer_rejects_ambiguous_or_nonfinite_numeric_replies(specification, response):
    task = _revised(specification, answer_format=JsonAnswer())
    result = grade_answer(task, _attempt(task, _reply(response)))
    assert (result.status, result.reward) == (Outcome.SUBMISSION_FAILURE, 0.0)


def test_json_answer_rejects_numeric_answer_on_text_task(specification):
    task = _revised(
        specification,
        answer_type=AnswerType.TEXT,
        answer_format=JsonAnswer(),
        grader=verifyit_package(ExactSpec(expected=("12",))).grader,
    )
    result = grade_answer(task, _attempt(task, _reply('{"answer": 12}')))
    assert (result.status, result.reward) == (Outcome.SUBMISSION_FAILURE, 0.0)


@pytest.mark.parametrize(
    "answer_format,response,reward",
    [
        (Boxed(), r"The answer is \boxed{\frac{1}{2}}.", 1.0),
        (Boxed(), r"Not \boxed{1}; finally \boxed{\frac{1}{2}}", 1.0),
        (Boxed(), r"\frac{1}{2}", 1.0),
        (Boxed(), r"The answer is \boxed{\frac{1}{3}}.", 0.0),
        (PlainText(), r"The answer is \boxed{\frac{1}{2}}.", 0.0),
    ],
)
def test_boxed_format_grades_the_last_balanced_box_or_the_whole_message(specification, answer_format, response, reward):
    task = _revised(
        specification,
        answer_type=AnswerType.TEXT,
        answer_format=answer_format,
        grader=verifyit_package(ExactSpec(expected=(r"\frac{1}{2}",))).grader,
    )
    result = grade_answer(task, _attempt(task, _reply(response)))
    assert (result.status, result.reward) == (Outcome.GRADED, reward)


def test_plain_text_rejects_tool_call_evidence(specification):
    result = grade_answer(specification, _attempt(specification, _answer_action("12")))
    assert (result.status, result.reward) == (Outcome.SUBMISSION_FAILURE, 0.0)


@pytest.mark.parametrize(
    "answer_type,spec,response",
    [
        (AnswerType.TEXT, ExactSpec(expected=("12",)), "12"),
        (AnswerType.NUMBER, NumericSpec("12", tolerance_abs=0.0, tolerance_rel=0.0), "12.0"),
    ],
)
def test_answer_call_grades_semantic_answers(specification, answer_type, spec, response):
    task = _revised(
        specification, answer_type=answer_type, answer_format=AnswerCall(), grader=verifyit_package(spec).grader
    )
    correct = grade_answer(task, _attempt(task, _answer_action(response)))
    wrong = grade_answer(task, _attempt(task, _answer_action("13")))
    rejected = grade_answer(task, _attempt(task, _answer_action(response, name="lookup")))
    assert (correct.status, correct.reward) == (Outcome.GRADED, 1.0)
    assert (wrong.status, wrong.reward) == (Outcome.GRADED, 0.0)
    assert (rejected.status, rejected.reward) == (Outcome.SUBMISSION_FAILURE, 0.0)


@pytest.mark.parametrize(
    "answer_format,tool_names,tool_choice",
    [
        (PlainText(), ["lookup"], None),
        (JsonAnswer(), ["lookup"], None),
        (AnswerCall(), ["lookup", "submit_answer"], "required"),
    ],
)
def test_submission_request_preserves_tools_and_keeps_answer_private(
    specification, answer_format, tool_names, tool_choice
):
    task = _revised(
        specification,
        answer_format=answer_format,
        final_tools=(FunctionDefinition(name="lookup", parameters={"type": "object"}),),
    )
    request = chat_request(task)
    assert request["tools"][0] == {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}
    assert [tool["function"]["name"] for tool in request["tools"]] == tool_names
    assert request.get("tool_choice") == tool_choice
    if tool_choice == "required":
        assert request["parallel_tool_calls"] is False
    assert "12" not in render_instruction(task)


def test_answer_call_name_collision_cannot_change_source_tool(specification):
    task = _revised(
        specification,
        answer_format=AnswerCall(),
        final_tools=(FunctionDefinition(name="submit_answer", parameters={"type": "object"}),),
    )
    assert not submission_compatibility(task).compatible
    with pytest.raises(ValueError):
        chat_request(task)


@pytest.mark.parametrize(
    "content",
    [
        '{"value":16,"value":17}',
        '{"value":16,"nested":{"x":1,"\\u0078":2}}',
        '{"value":NaN}',
        '{"value":1e400}',
        '{"value":',
        '```json\n{"value": 16, "nested": [true, null]}\n```\n```json\n{"value": 17}\n```',
    ],
)
def test_json_value_rejects_ambiguous_and_nonfinite_submissions(specification, content):
    task = _revised(
        specification,
        answer_type=AnswerType.JSON,
        answer_format=JsonValueAnswer(),
        grader=verifyit_package(StructuredExactSpec(expected={"value": 16, "nested": [True, None]})).grader,
    )
    result = grade_answer(task, _attempt(task, _reply(content)))
    assert (result.status, result.reward) == (Outcome.SUBMISSION_FAILURE, 0.0)


def test_json_value_grades_whole_reply_fence(specification):
    task = _revised(
        specification,
        answer_type=AnswerType.JSON,
        answer_format=JsonValueAnswer(),
        grader=verifyit_package(StructuredExactSpec(expected={"value": 16})).grader,
    )
    result = grade_answer(task, _attempt(task, _reply('```json\n{"value": 16}\n```')))
    assert (result.status, result.reward) == (Outcome.GRADED, 1.0)


def test_incompatible_answer_format_and_grader_cannot_form_chat_request(specification):
    task = _revised(
        specification,
        answer_type=AnswerType.TEXT,
        grader=verifyit_package(StructuredExactSpec(expected={"value": 12})).grader,
    )
    assert not submission_compatibility(task).compatible
    with pytest.raises(ValueError):
        chat_request(task)


@pytest.mark.parametrize("answer_format", [PlainText(), Boxed(), JsonAnswer(), AnswerCall()])
def test_ejection_keeps_visible_request_independent_of_private_solvability(specification, answer_format):
    task = enable_ejection(_revised(specification, answer_format=answer_format))
    broken = TaskSpec.model_validate_json(mark_unsolvable(task).model_dump_json())
    assert chat_request(task) == chat_request(broken)
    assert render_instruction(task) == render_instruction(broken)
    assert task.context == broken.context
    assert isinstance(broken.answer_format, FinalAction)
    assert task.grader != broken.grader


@pytest.mark.parametrize(
    "answer_format,correct,wrong",
    [
        (PlainText(), _reply("12"), _reply("13")),
        (JsonAnswer(), _reply('{"answer":"12"}'), _reply('{"answer":"13"}')),
        (AnswerCall(), _answer_action("12"), _answer_action("13")),
    ],
)
def test_terminal_ejection_and_normal_answers_receive_one_private_reward(specification, answer_format, correct, wrong):
    task = enable_ejection(_revised(specification, answer_format=answer_format))
    broken = mark_unsolvable(task)
    ejection = ChatMessage(
        role="assistant", tool_calls=(_tool_call("eject", "eject_button", {"reason": "Missing input"}),)
    )
    submission = answer_submission(broken, _attempt(broken, ejection))
    assert isinstance(submission, ActionSubmission)
    assert submission.message == ejection
    for current, expected in ((task, (0.0, 1.0, 0.0)), (broken, (1.0, 0.0, 0.0))):
        results = [grade_answer(current, _attempt(current, reply)) for reply in (ejection, correct, wrong)]
        assert [(result.status, result.reward) for result in results] == [
            (Outcome.GRADED, reward) for reward in expected
        ]


@pytest.mark.parametrize("arguments", [{}, {"reason": " "}, {"reason": 5}, {"reason": "missing", "answer": "12"}, []])
def test_malformed_ejection_cannot_earn_unsolvable_reward(specification, arguments):
    task = mark_unsolvable(specification)
    response = ChatMessage(role="assistant", tool_calls=(_tool_call("eject", "eject_button", arguments),))
    result = grade_answer(task, _attempt(task, response))
    assert (result.status, result.reward) == (Outcome.SUBMISSION_FAILURE, 0.0)


def test_ejection_must_be_advertised_and_cannot_mix_with_an_answer(specification):
    ejection = _tool_call("eject", "eject_button", {"reason": "Missing input"})
    unadvertised = grade_answer(
        specification, _attempt(specification, ChatMessage(role="assistant", tool_calls=(ejection,)))
    )
    task = mark_unsolvable(_revised(specification, answer_format=AnswerCall()))
    answer_calls = _answer_action("12").tool_calls
    assert answer_calls is not None
    mixed = ChatMessage(role="assistant", tool_calls=(ejection, *answer_calls))
    result = grade_answer(task, _attempt(task, mixed))
    assert (unadvertised.status, unadvertised.reward) == (Outcome.SUBMISSION_FAILURE, 0.0)
    assert (result.status, result.reward) == (Outcome.SUBMISSION_FAILURE, 0.0)


def test_only_current_interaction_ejection_is_terminal(specification):
    historical_call = _tool_call("old-ejection", "eject_button", {"reason": "Old task"})
    historical = ChatMessage(role="assistant", tool_calls=(historical_call,))
    history = (historical, ChatMessage(role="tool", tool_call_id="old-ejection", content="Previous interaction ended"))
    task = enable_ejection(_revised(specification, context=(*history, *specification.context)))
    result = grade_answer(task, _attempt(task, _reply("12")))
    assert (result.status, result.reward) == (Outcome.GRADED, 1.0)
    current = replace(historical, tool_calls=(replace(historical_call, id="new-ejection"),))
    continued = GradingAttempt(
        (*task.context, current, ChatMessage(role="tool", tool_call_id="new-ejection", content="Ended"), _reply("12"))
    )
    rejected = grade_answer(task, continued)
    assert (rejected.status, rejected.reward) == (Outcome.SUBMISSION_FAILURE, 0.0)


def test_ejection_preserves_parallel_native_answers_and_call_constraints(specification):
    calls = tuple(FunctionCall(name="lookup", arguments={"value": value}) for value in (1, 2))
    task = _revised(
        specification,
        answer_type=AnswerType.NATIVE_ACTION,
        answer_format=FinalAction(require_call=True, max_calls=2),
        final_tools=(FunctionDefinition(name="lookup", parameters={"type": "object"}),),
        grader=verifyit_package(PredictedActionSpec(expected_calls=calls)).grader,
    )
    task = enable_ejection(task)
    broken = mark_unsolvable(task)
    assert chat_request(task) == chat_request(broken)
    assert chat_request(task).get("parallel_tool_calls") is not False
    response_calls = tuple(_tool_call(str(index), call.name, call.arguments) for index, call in enumerate(calls))
    response = ChatMessage(role="assistant", tool_calls=response_calls)
    result = grade_answer(task, _attempt(task, response))
    assert (result.status, result.reward) == (Outcome.GRADED, 1.0)
    for current in (task, broken):
        for invalid in (
            _reply("12"),
            ChatMessage(role="assistant", tool_calls=(*response_calls, _tool_call("extra", "lookup", {}))),
        ):
            rejected = grade_answer(current, _attempt(current, invalid))
            assert (rejected.status, rejected.reward) == (Outcome.SUBMISSION_FAILURE, 0.0)


def test_unsupported_runtime_does_not_become_unsolvable(specification):
    task = _revised(specification, environment_requirements=EnvironmentRequirements(capabilities=("shell",)))
    with pytest.raises(NotImplementedError):
        mark_unsolvable(task)
    assert task.grader == specification.grader
    with pytest.raises(NotImplementedError):
        chat_request(enable_ejection(task))


def test_continuation_after_ejection_cannot_use_gradeable_empty_answer(specification):
    task = enable_ejection(
        _revised(
            specification,
            grader=verifyit_package(ExactSpec(expected=("",), empty_output=EmptyOutputPolicy.GRADE)).grader,
        )
    )
    response = ChatMessage(
        role="assistant", tool_calls=(_tool_call("eject", "eject_button", {"reason": "Cannot solve"}),)
    )
    attempt = GradingAttempt(
        (*task.context, response, ChatMessage(role="tool", tool_call_id="eject", content="Ended"), _reply(""))
    )
    result = grade_answer(task, attempt)
    assert (result.status, result.reward) == (Outcome.SUBMISSION_FAILURE, 0.0)
