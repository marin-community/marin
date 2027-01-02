# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Answer formats extract submissions and shape model-visible requests without revealing the answer."""

import json

import pytest
from verifyit.modes.grade_judge import JudgeConnection
from verifyit.spec import (
    RUBRIC_LABELS,
    EmptyOutputPolicy,
    ExactSpec,
    FunctionCall,
    JudgeSpec,
    MathSpec,
    McqExtraction,
    McqSpec,
    NumericSpec,
    PredictedActionSpec,
    StructuredExactSpec,
)

from taskcompendium.ejection import enable_ejection, mark_unsolvable
from taskcompendium.grader import verifyit_package
from taskcompendium.grading import answer_submission, grade_answer, grade_remote_judge_answer
from taskcompendium.grading_result import Outcome
from taskcompendium.models import (
    ActionSubmission,
    AnswerCall,
    AnswerType,
    AssistantToolCalls,
    Boxed,
    ConversationInput,
    ConversationToolCall,
    ConversationTrace,
    ConversationTranscript,
    EnvironmentRequirements,
    FinalAction,
    FunctionDefinition,
    GradingAttempt,
    JsonAnswer,
    JsonValueAnswer,
    PlainText,
    Source,
    StatedFormat,
    TaskSpec,
    TextMessage,
    TextSubmission,
    ToolCallArgument,
    ToolResult,
)
from taskcompendium.submission import chat_request, render_instruction, submission_compatibility, submission_instruction


def _revised(task: TaskSpec, **update) -> TaskSpec:
    """Rebuild a task with changed fields, applying TaskSpec validation."""
    return TaskSpec.model_validate({**dict(task), **update})


def _attempt(task, response):
    return GradingAttempt(ConversationTrace(events=(*task.context.events, response)))


def _reply(content: str) -> TextMessage:
    return TextMessage(role="assistant", content=content)


def _answer_action(answer: str, name: str = "submit_answer") -> AssistantToolCalls:
    return AssistantToolCalls(
        calls=(ConversationToolCall(call_id="call-answer", name=name, arguments={"answer": answer}),)
    )


@pytest.fixture
def specification() -> TaskSpec:
    return TaskSpec(
        id="arithmetic-7-plus-5",
        context=ConversationInput(events=(TextMessage(role="user", content="What is 7 + 5?"),)),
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
    "answer_format,reference,reply,reward",
    [
        (Boxed(), r"\frac{1}{2}", r"The answer is \boxed{\frac{1}{2}}.", 1.0),
        (Boxed(), r"\frac{1}{2}", r"Not \boxed{1}; finally \boxed{\frac{1}{2}}", 1.0),
        (Boxed(), r"\frac{1}{2}", r"\frac{1}{2}", 1.0),
        (Boxed(), r"\frac{1}{2}", r"The answer is \boxed{\frac{1}{3}}.", 0.0),
        (PlainText(), r"\frac{1}{2}", r"The answer is \boxed{\frac{1}{2}}.", 0.0),
        (Boxed(), "parallelogram", r"$$\boxed{\text{parallelogram}}$$", 1.0),
        (Boxed(), "parallelogram", r"\boxed{\text{rectangle}}", 0.0),
        (Boxed(), "parallelogram", r"\boxed{\text{parallelogram}\text{ or rectangle}}", 0.0),
        (Boxed(), r"\text{parallelogram}", r"\boxed{\text{parallelogram}}", 1.0),
        (PlainText(), "parallelogram", r"\text{parallelogram}", 0.0),
    ],
)
def test_exact_grades_the_declared_answer_format(specification, answer_format, reference, reply, reward):
    task = _revised(
        specification,
        answer_type=AnswerType.TEXT,
        answer_format=answer_format,
        grader=verifyit_package(ExactSpec(expected=(reference,))).grader,
    )
    result = grade_answer(task, _attempt(task, _reply(reply)))
    assert (result.status, result.reward) == (Outcome.GRADED, reward)


def test_stated_format_appends_no_instruction_and_reads_the_whole_message(specification):
    task = _revised(
        specification,
        context=ConversationInput(events=(TextMessage(role="user", content="Answer in the stated format: Final: 12"),)),
        answer_type=AnswerType.TEXT,
        answer_format=StatedFormat(),
        grader=verifyit_package(ExactSpec(expected=("Final: 12",))).grader,
    )
    request = chat_request(task)
    assert [message["role"] for message in request["messages"]] == ["user"]
    assert request["messages"][0]["content"] == "Answer in the stated format: Final: 12"
    result = grade_answer(task, _attempt(task, _reply("Final: 12")))
    assert (result.status, result.reward) == (Outcome.GRADED, 1.0)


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
    ejection = AssistantToolCalls(
        calls=(ConversationToolCall(call_id="eject", name="eject_button", arguments={"reason": "Missing input"}),)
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
    response = AssistantToolCalls(
        calls=(ConversationToolCall(call_id="eject", name="eject_button", arguments=arguments),)
    )
    result = grade_answer(task, _attempt(task, response))
    assert (result.status, result.reward) == (Outcome.SUBMISSION_FAILURE, 0.0)


def test_ejection_must_be_advertised_and_cannot_mix_with_an_answer(specification):
    ejection = ConversationToolCall(call_id="eject", name="eject_button", arguments={"reason": "Missing input"})
    unadvertised = grade_answer(specification, _attempt(specification, AssistantToolCalls(calls=(ejection,))))
    task = mark_unsolvable(_revised(specification, answer_format=AnswerCall()))
    mixed = AssistantToolCalls(calls=(ejection, *_answer_action("12").calls))
    result = grade_answer(task, _attempt(task, mixed))
    assert (unadvertised.status, unadvertised.reward) == (Outcome.SUBMISSION_FAILURE, 0.0)
    assert (result.status, result.reward) == (Outcome.SUBMISSION_FAILURE, 0.0)


def test_only_current_interaction_ejection_is_terminal(specification):
    historical = AssistantToolCalls(
        calls=(ConversationToolCall(call_id="old-ejection", name="eject_button", arguments={"reason": "Old task"}),)
    )
    history = (historical, ToolResult(call_id="old-ejection", content="Previous interaction ended"))
    task = enable_ejection(
        _revised(specification, context=ConversationInput(events=(*history, *specification.context.events)))
    )
    result = grade_answer(task, _attempt(task, _reply("12")))
    assert (result.status, result.reward) == (Outcome.GRADED, 1.0)
    current = historical.model_copy(
        update={"calls": (historical.calls[0].model_copy(update={"call_id": "new-ejection"}),)}
    )
    continued = GradingAttempt(
        ConversationTrace(
            events=(*task.context.events, current, ToolResult(call_id="new-ejection", content="Ended"), _reply("12"))
        )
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
    response = AssistantToolCalls(
        calls=tuple(
            ConversationToolCall(call_id=str(index), name=call.name, arguments=call.arguments)
            for index, call in enumerate(calls)
        )
    )
    result = grade_answer(task, _attempt(task, response))
    assert (result.status, result.reward) == (Outcome.GRADED, 1.0)
    for current in (task, broken):
        for invalid in (
            _reply("12"),
            AssistantToolCalls(
                calls=(*response.calls, ConversationToolCall(call_id="extra", name="lookup", arguments={}))
            ),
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


def _tool_argument_call(answer: str, name: str = "submit_final_result", field: str = "final_result"):
    return AssistantToolCalls(calls=(ConversationToolCall(call_id="call-submit", name=name, arguments={field: answer}),))


@pytest.mark.parametrize(
    "response,status,reward",
    [
        (_tool_argument_call("12"), Outcome.GRADED, 1.0),
        (_tool_argument_call("13"), Outcome.GRADED, 0.0),
        (_tool_argument_call("12", name="lookup"), Outcome.SUBMISSION_FAILURE, 0.0),
        (_tool_argument_call("12", field="answer"), Outcome.SUBMISSION_FAILURE, 0.0),
        (_reply("12"), Outcome.SUBMISSION_FAILURE, 0.0),
    ],
)
def test_tool_call_argument_grades_its_named_tool_argument(specification, response, status, reward):
    task = _revised(
        specification,
        answer_type=AnswerType.TEXT,
        answer_format=ToolCallArgument(tool_name="submit_final_result", argument_name="final_result"),
        final_tools=(
            FunctionDefinition(
                name="submit_final_result",
                parameters={"type": "object", "properties": {"final_result": {"type": "string"}}},
            ),
        ),
        grader=verifyit_package(ExactSpec(expected=("12",))).grader,
    )
    result = grade_answer(task, _attempt(task, response))
    assert (result.status, result.reward) == (status, reward)


def test_tool_call_argument_leaves_the_source_submission_tool_alone(specification):
    task = _revised(
        specification,
        answer_type=AnswerType.TEXT,
        answer_format=ToolCallArgument(tool_name="submit_final_result", argument_name="final_result"),
        final_tools=(FunctionDefinition(name="submit_final_result", parameters={"type": "object"}),),
        grader=verifyit_package(ExactSpec(expected=("12",))).grader,
    )
    request = chat_request(task)
    assert [tool["function"]["name"] for tool in request["tools"]] == ["submit_final_result"]
    assert request.get("tool_choice") is None
    assert "submit_answer" not in render_instruction(task)
    assert "12" not in render_instruction(task)


def test_tool_call_argument_round_trips_through_the_schema(specification):
    task = _revised(
        specification,
        answer_type=AnswerType.TEXT,
        answer_format=ToolCallArgument(tool_name="submit_final_result", argument_name="final_result"),
        final_tools=(FunctionDefinition(name="submit_final_result", parameters={"type": "object"}),),
    )
    restored = TaskSpec.model_validate_json(task.model_dump_json())
    assert restored == task
    assert restored.schema_version == task.schema_version


def test_continuation_after_ejection_cannot_use_gradeable_empty_answer(specification):
    task = enable_ejection(
        _revised(
            specification,
            grader=verifyit_package(ExactSpec(expected=("",), empty_output=EmptyOutputPolicy.GRADE)).grader,
        )
    )
    response = AssistantToolCalls(
        calls=(ConversationToolCall(call_id="eject", name="eject_button", arguments={"reason": "Cannot solve"}),)
    )
    attempt = GradingAttempt(
        ConversationTrace(
            events=(
                *task.context.events,
                response,
                ToolResult(call_id="eject", content="Ended"),
                _reply(""),
            )
        )
    )
    result = grade_answer(task, attempt)
    assert (result.status, result.reward) == (Outcome.SUBMISSION_FAILURE, 0.0)


TRANSCRIPT_REFERENCE = "<policy>\nSubscription support policy\n</policy>"


def _transcript_grader():
    return verifyit_package(
        JudgeSpec(
            references=(TRANSCRIPT_REFERENCE,),
            rubric=RUBRIC_LABELS,
            prompt_template="Scene:\n{reference}\n\nSteps:\n{candidate}",
            label_scores={"true": 1.0, "false": 0.0},
            label_scan="json",
            label_field="representative_success",
            response_format={"type": "json_object"},
            model="fixture-judge",
        )
    ).grader


def _transcript_task(specification):
    return _revised(
        specification,
        answer_type=AnswerType.TEXT,
        answer_format=ConversationTranscript(),
        grader=_transcript_grader(),
    )


def _transcript_messages():
    return [
        {"role": "user", "content": "What is 7 + 5?"},
        {"role": "assistant", "content": "Let me look that up."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call-lookup",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": '{"query":"плюс"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call-lookup", "content": "Found the sum."},
        {"role": "assistant", "content": "The sum is 12."},
    ]


def _transcript_attempt(task):
    return GradingAttempt(
        ConversationTrace(
            events=(
                *task.context.events,
                _reply("Let me look that up."),
                AssistantToolCalls(
                    calls=(ConversationToolCall(call_id="call-lookup", name="lookup", arguments={"query": "плюс"}),)
                ),
                ToolResult(call_id="call-lookup", content="Found the sum."),
                _reply("The sum is 12."),
            )
        )
    )


def test_conversation_transcript_submits_the_whole_interaction_as_json_messages(specification):
    task = _transcript_task(specification)
    submission = answer_submission(task, _transcript_attempt(task))
    assert isinstance(submission, TextSubmission)
    assert json.loads(submission.value) == _transcript_messages()
    # Judges read the transcript as text, so non-ASCII content stays readable instead of escaping.
    assert "плюс" in submission.value


@pytest.mark.parametrize(
    "verdict,reward",
    [({"representative_success": True}, 1.0), ({"representative_success": False}, 0.0)],
)
def test_conversation_transcript_judges_the_whole_interaction(judge_server, specification, verdict, reward):
    judge_server.reply = json.dumps(verdict)
    task = _transcript_task(specification)
    connection = JudgeConnection(f"http://127.0.0.1:{judge_server.server_port}/v1", "secret")
    result = grade_remote_judge_answer(task, _transcript_attempt(task), connection)
    assert (result.status, result.reward) == (Outcome.GRADED, reward)
    [request] = judge_server.requests
    scene, steps = request["messages"][-1]["content"].split("\n\nSteps:\n")
    assert scene.endswith(TRANSCRIPT_REFERENCE)
    assert json.loads(steps) == _transcript_messages()


def test_conversation_transcript_appends_no_answer_instruction(specification):
    task = _transcript_task(specification)
    assert submission_instruction(task.answer_format) == ""
    assert chat_request(task) == {"messages": [{"role": "user", "content": "What is 7 + 5?"}]}
    assert render_instruction(task) == "User:\nWhat is 7 + 5?\n"


def test_conversation_transcript_cannot_carry_a_json_answer(specification):
    with pytest.raises(ValueError, match="cannot carry a json answer"):
        _revised(specification, answer_type=AnswerType.JSON, answer_format=ConversationTranscript())


@pytest.mark.parametrize(
    ("spec", "right", "wrong"),
    [
        (MathSpec("12", reject_conflicting_boxes=True), "12", "0"),
        (NumericSpec("12", 0.0, 0.0, require_single_answer=True), "12", "0"),
        (McqSpec("C", require_single_answer=True), "C", "A"),
        (McqSpec("C", extraction=McqExtraction.FINAL_CHOICE, require_single_answer=True), "C", "A"),
    ],
)
@pytest.mark.parametrize(
    ("render", "separator"),
    [
        (r"\boxed{{{value}}}", " "),
        (r"\boxed{{{value}}}", "\n"),
        ("Answer: {value}", "\n"),
    ],
)
def test_boxed_format_replays_complete_reply_for_strict_verifyit(specification, spec, right, wrong, render, separator):
    task = _revised(specification, answer_format=Boxed(), grader=verifyit_package(spec).grader)
    correct = render.format(value=right)
    incorrect = render.format(value=wrong)
    for reply in (correct + separator + incorrect, incorrect + separator + correct):
        assert grade_answer(task, _attempt(task, _reply(reply))).reward == 0.0
    assert grade_answer(task, _attempt(task, _reply(correct))).reward == 1.0
    if render.startswith(r"\boxed"):
        assert grade_answer(task, _attempt(task, _reply(correct + separator + correct))).reward == 1.0
