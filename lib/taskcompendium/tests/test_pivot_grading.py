# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pivot tasks grade a reply's final action in process and pass their grader controls."""

from verifyit.spec import FunctionCall, PivotToolCallSpec, TerminusSpec

from taskcompendium.grader import verifyit_package
from taskcompendium.grading import grade_answer
from taskcompendium.grading_result import Outcome
from taskcompendium.models import (
    AnswerType,
    AssistantToolCalls,
    ConversationInput,
    ConversationToolCall,
    ConversationTrace,
    EnvironmentRequirements,
    FinalAction,
    FunctionDefinition,
    GradingAttempt,
    PlainText,
    Source,
    TaskSpec,
    TextMessage,
    ToolResult,
)
from taskcompendium.pipeline.models import CheckStatus
from taskcompendium.pipeline.verification import terminus_reply, verify_task

SOURCE = Source(dataset="hand-authored", revision="2026-12-04", row="0", importer_revision="1")
EXPECTED = FunctionCall("str_replace", {"path": "src/core.py", "old_str": "a - b", "new_str": "a + b"})


def tool_call_task() -> TaskSpec:
    history = (
        TextMessage(role="user", content="Fix the subtraction bug in src/core.py."),
        AssistantToolCalls(calls=(ConversationToolCall(call_id="c1", name="view", arguments={"path": "src/core.py"}),)),
        ToolResult(call_id="c1", content="def add(a, b):\n    return a - b\n"),
    )
    return TaskSpec(
        id="swe-pivot-0",
        context=ConversationInput(events=history),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.NATIVE_ACTION,
        answer_format=FinalAction(require_call=True, max_calls=1),
        final_tools=(
            FunctionDefinition(name="view", parameters={"type": "object"}),
            FunctionDefinition(name="str_replace", parameters={"type": "object"}),
        ),
        grader=verifyit_package(PivotToolCallSpec(expected_calls=(EXPECTED,))).grader,
        source=SOURCE,
    )


def terminus_task(keystrokes: tuple[str, ...]) -> TaskSpec:
    return TaskSpec(
        id="terminal-pivot-0",
        context=ConversationInput(events=(TextMessage(role="user", content="Run the test suite."),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=verifyit_package(TerminusSpec(expected_keystrokes=keystrokes)).grader,
        source=SOURCE,
    )


def grade(task: TaskSpec, reply: TextMessage | AssistantToolCalls):
    return grade_answer(task, GradingAttempt(ConversationTrace(events=(*task.context.events, reply))))


def test_tool_call_pivot_grades_the_final_call_and_records_components():
    task = tool_call_task()
    call = ConversationToolCall(call_id="c2", name=EXPECTED.name, arguments={**EXPECTED.arguments, "new_str": "b + a"})
    result = grade(task, AssistantToolCalls(calls=(call,), content="I'll swap the operator."))
    assert (result.status, result.reward) == (Outcome.GRADED, 1.0)
    assert result.detail["components"] == {"tool_name": 1.0, "nemo": 1.0, "exact": 0.0}


def test_tool_call_pivot_scores_a_text_reply_as_a_failed_submission():
    result = grade(tool_call_task(), TextMessage(role="assistant", content="Replace a - b with a + b."))
    assert (result.status, result.reward) == (Outcome.SUBMISSION_FAILURE, 0.0)


def test_terminus_pivot_grades_the_reply_text():
    task = terminus_task(("pytest -x\n",))
    result = grade(task, TextMessage(role="assistant", content=terminus_reply(("pytest -x\n",), False)))
    assert (result.status, result.reward) == (Outcome.GRADED, 1.0)
    assert result.detail["components"]["exact_commands"] == 1.0


def test_pivot_grader_controls_pass():
    for task in (tool_call_task(), terminus_task(("pytest -x\n",)), terminus_task(())):
        checks = verify_task(task)
        assert {check.check for check in checks} == {"empty", "reference", "perturbed"}
        assert all(check.status == CheckStatus.PASS for check in checks), checks
