# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The pivot modes score expert next actions as NeMo Gym's pivot verifiers do."""

import json

import pytest
from verifyit.candidate import grade_candidate
from verifyit.grade import Status
from verifyit.spec import FunctionCall, PivotToolCallSpec, TerminusSpec, parse_spec, render_spec
from verifyit.terminus_reply import TerminusReplyError, parse_terminus_reply

EDIT = FunctionCall("str_replace", {"path": "src/core.py", "old_str": "return a - b", "new_str": "return a + b"})
EDIT_SPEC = PivotToolCallSpec(expected_calls=(EDIT,))


def components(reward) -> dict[str, float]:
    return reward.detail["components"]


def reply(*keystrokes: str, task_complete: bool | str | None = None, **extra) -> str:
    value: dict = {"analysis": "a", "plan": "p", "commands": [{"keystrokes": k, "duration": 1} for k in keystrokes]}
    if task_complete is not None:
        value["task_complete"] = task_complete
    return json.dumps({**value, **extra})


@pytest.mark.parametrize(
    "calls,reward,expected",
    [
        ((EDIT,), 1.0, {"tool_name": 1.0, "nemo": 1.0, "exact": 1.0}),
        # Multi-word strings match whatever their words; single-word paths must agree.
        (
            (FunctionCall("str_replace", {**EDIT.arguments, "new_str": "return b + a  # fixed"}),),
            1.0,
            {"tool_name": 1.0, "nemo": 1.0, "exact": 0.0},
        ),
        (
            (FunctionCall("str_replace", {**EDIT.arguments, "path": "src/utils.py"}),),
            0.0,
            {"tool_name": 1.0, "nemo": 0.0, "exact": 0.0},
        ),
        (
            (FunctionCall("str_replace", {"path": "src/core.py", "old_str": "return a - b"}),),
            0.0,
            {"tool_name": 1.0, "nemo": 0.0, "exact": 0.0},
        ),
        ((FunctionCall("view", {"path": "src/core.py"}),), 0.0, {"tool_name": 0.0, "nemo": 0.0, "exact": 0.0}),
        ((), 0.0, {"tool_name": 0.0, "nemo": 0.0, "exact": 0.0}),
        # NeMo does not penalize further calls: any one matching call is enough.
        ((FunctionCall("view", {"path": "x"}), EDIT), 1.0, {"tool_name": 1.0, "nemo": 1.0, "exact": 1.0}),
    ],
)
def test_pivot_tool_call_components(calls, reward, expected):
    verdict = grade_candidate(EDIT_SPEC, calls, {})
    assert (verdict.status, verdict.reward) == (Status.SCORED, reward)
    assert components(verdict) == expected


def test_pivot_tool_call_follows_nemo_typing_but_exact_is_strict():
    spec = PivotToolCallSpec(expected_calls=(FunctionCall("scroll", {"lines": 10, "ratio": 0.5}),))
    as_float = grade_candidate(spec, (FunctionCall("scroll", {"lines": 10.0, "ratio": 0.5}),), {})
    assert components(as_float) == {"tool_name": 1.0, "nemo": 0.0, "exact": 0.0}
    near = grade_candidate(spec, (FunctionCall("scroll", {"lines": 10, "ratio": 0.5000001}),), {})
    assert components(near) == {"tool_name": 1.0, "nemo": 1.0, "exact": 0.0}


def test_pivot_tool_call_roundtrips_nested_arguments_through_toml():
    spec = PivotToolCallSpec(expected_calls=(FunctionCall("run", {"argv": ["pytest", "-x"], "env": {"CI": "1"}}),))
    assert parse_spec(render_spec(spec)) == spec


TERMINUS_SPEC = TerminusSpec(expected_keystrokes=("cd /app\n", "make test\n"))


@pytest.mark.parametrize(
    "text,reward,expected",
    [
        (reply("cd /app\n", "make test\n"), 1.0, {"schema_completion": 1.0, "exact_commands": 1.0, "string_90": 1.0}),
        # One keystroke differs: still similar, not exact.
        (reply("cd /app\n", "make tests\n"), 1.0, {"schema_completion": 1.0, "exact_commands": 0.0, "string_90": 1.0}),
        (reply("git status\n"), 0.0, {"schema_completion": 1.0, "exact_commands": 0.0, "string_90": 0.0}),
        (reply(), 0.0, {"schema_completion": 1.0, "exact_commands": 0.0, "string_90": 0.0}),
        ("I will run make test.", 0.0, {"schema_completion": 0.0, "exact_commands": 0.0, "string_90": 0.0}),
        ('{"analysis": "a", "plan": "p"}', 0.0, {"schema_completion": 0.0, "exact_commands": 0.0, "string_90": 0.0}),
    ],
)
def test_terminus_components(text, reward, expected):
    verdict = grade_candidate(TERMINUS_SPEC, text, {})
    assert (verdict.status, verdict.reward) == (Status.SCORED, reward)
    assert components(verdict) == expected


def test_terminus_reply_must_complete_a_task_the_expert_completed():
    spec = TerminusSpec(expected_keystrokes=(), expected_task_complete=True)
    assert grade_candidate(spec, reply(), {}).reward == 0.0
    assert grade_candidate(spec, reply(task_complete=True), {}).reward == 1.0
    assert grade_candidate(spec, reply(task_complete="yes"), {}).reward == 1.0


@pytest.mark.parametrize(
    "text,keystrokes,complete",
    [
        # Text around the object and a stray reasoning close token are ignored, as the agent ignores them.
        ("<|end_think|>Here you go:\n" + reply("ls\n") + "\nDone.", ("ls\n",), False),
        # Missing closing braces are added back.
        ('{"analysis": "a", "plan": "p", "commands": [{"keystrokes": "ls\\n"}]', ("ls\n",), False),
        # A malformed command list is accepted, empty, when the reply completes the task.
        ('{"analysis": "a", "plan": "p", "commands": ["ls"], "task_complete": true}', (), True),
    ],
)
def test_terminus_reply_parser_accepts_what_the_agent_executes(text, keystrokes, complete):
    parsed = parse_terminus_reply(text)
    assert (parsed.keystrokes, parsed.task_complete) == (keystrokes, complete)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "[1, 2]",
        '{"analysis": "a", "plan": "p", "commands": "ls"}',
        '{"analysis": "a", "plan": "p", "commands": [{"keys": "ls"}]}',
        '{"analysis": "a", "plan": "p", "commands": [{"keystrokes": 1}]}',
    ],
)
def test_terminus_reply_parser_rejects_what_the_agent_rejects(text):
    with pytest.raises(TerminusReplyError):
        parse_terminus_reply(text)


@pytest.mark.parametrize("spec", [EDIT_SPEC, TERMINUS_SPEC])
@pytest.mark.parametrize("text", ["", "I don't know.", "Please continue with the task."])
def test_trivial_text_replies_score_zero(spec, text):
    candidate = () if isinstance(spec, PivotToolCallSpec) else text
    verdict = grade_candidate(spec, candidate, {})
    assert (verdict.status, verdict.reward) == (Status.SCORED, 0.0)


def test_terminus_echo_of_the_previous_command_scores_zero():
    """An echo of the last command already run is the trivial reply most likely to fool similarity."""
    spec = TerminusSpec(expected_keystrokes=("pytest tests/test_core.py -x\n",))
    assert grade_candidate(spec, reply("cat tests/test_core.py\n"), {}).reward == 0.0
