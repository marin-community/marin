# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Modes pivot_tool_call and terminus: one expert turn of NVIDIA's Nemotron agentic pivot releases.

Both port NeMo Gym's deterministic pivot verifiers. ``pivot_tool_call`` is the SWE pivot agent's
argument comparison (``common/verification_utils.py``) at its word-overlap threshold of 0.0, used by
``nvidia/Nemotron-RL-Agentic-SWE-Pivot-v1`` and the Ultra blends' SWE pivot subsets. ``terminus`` is
the string-only Terminus-2 verifier from ``resources_servers/terminus_judge``, used by
``nvidia/Nemotron-RL-Agentic-Terminal-Pivot-v1``. Candidates are the reply's final answer, without
reasoning. Each reward carries named components in ``detail["components"]`` (each 0.0 or 1.0), so a
consumer can switch criteria without regrading.
"""

import json
import math
from collections.abc import Callable
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from verifyit.grade import InvalidTask, Reward, read_output, scored
from verifyit.json_comparison import NumericTypePolicy, json_values_equal
from verifyit.json_objects import unique_object
from verifyit.modes.grade_predicted_action import validate_predicted_action
from verifyit.spec import FunctionCall, PivotToolCallSpec, PredictedActionSpec, TerminusSpec, spec_from_table
from verifyit.terminus_reply import TerminusReplyError, parse_terminus_reply


def validate_pivot_tool_call(spec: PivotToolCallSpec) -> None:
    if len(spec.expected_calls) != 1:
        raise InvalidTask("A pivot tool call expects exactly one function call")
    validate_predicted_action(PredictedActionSpec(spec.expected_calls))


def grade_pivot_tool_call_candidate(spec: PivotToolCallSpec, actual: tuple[FunctionCall, ...]) -> Reward:
    """Score the reply's function calls; any one call satisfying a criterion satisfies it.

    The reward is ``nemo``: a call to the expected function whose arguments pass
    :func:`word_overlap_match`. NeMo's SWE pivot verifier does not penalize further calls.
    Components:

    - ``tool_name``: some call names the expected function; the PivotRL paper's SWE criterion.
    - ``nemo``: equal to the reward.
    - ``exact``: some call has the expected name and arguments, compared as ``predicted_action``
      compares them.
    """
    validate_pivot_tool_call(spec)
    expected = spec.expected_calls[0]
    if not actual:
        return _tool_call_reward("no_tool_call", tool_calls=0)
    named = [call for call in actual if call.name == expected.name]
    nemo = any(word_overlap_match(expected.arguments, call.arguments) for call in named)
    exact = any(
        json_values_equal(expected.arguments, call.arguments, numeric_types=NumericTypePolicy.STRICT) for call in named
    )
    if nemo:
        reason = "expected_tool_call"
    elif named:
        reason = "arguments_differ"
    else:
        reason = "unexpected_tool"
    return _tool_call_reward(reason, tool_name=bool(named), nemo=nemo, exact=exact, tool_calls=len(actual))


def word_overlap_match(expected: Any, actual: Any) -> bool:
    """NeMo Gym's argument verifier at the SWE pivot agent's word-overlap threshold of 0.0.

    NeMo scores two multi-word strings by shared words over total words against the threshold; at
    0.0 any two strings of at least two words match, so only keys, list lengths, scalar values and
    single-word strings must agree. Types follow NeMo's ``isinstance`` check, so a bool satisfies an
    expected int; floats match within 1e-6.
    """
    return _values_match(expected, actual, _words_overlap)


def _words_overlap(expected: str, actual: str) -> bool:
    return min(len(expected.split()), len(actual.split())) >= 2 or expected == actual


def _values_match(expected: Any, actual: Any, strings_match: Callable[[str, str], bool]) -> bool:
    if not isinstance(actual, type(expected)):
        return False
    match expected:
        case dict():
            return expected.keys() == actual.keys() and all(
                _values_match(value, actual[key], strings_match) for key, value in expected.items()
            )
        case list():
            return len(expected) == len(actual) and all(
                _values_match(left, right, strings_match) for left, right in zip(expected, actual, strict=True)
            )
        case float():
            return abs(actual - expected) < 1e-6
        case str():
            return strings_match(expected, actual)
        case _:
            return expected == actual


def _tool_call_reward(
    reason: str, *, tool_name: bool = False, nemo: bool = False, exact: bool = False, **detail: Any
) -> Reward:
    components = {"tool_name": float(tool_name), "nemo": float(nemo), "exact": float(exact)}
    return scored(float(nemo), reason=reason, components=components, **detail)


def validate_terminus(spec: TerminusSpec) -> None:
    if not math.isfinite(spec.threshold) or not 0 < spec.threshold <= 1:
        raise InvalidTask("Terminus similarity threshold must be in (0, 1]")


def grade_terminus_candidate(spec: TerminusSpec, text: str) -> Reward:
    """Score a Terminus-2 reply by keystroke similarity to the expert's action.

    The reply must parse as the Terminus-2 agent parses it (:mod:`verifyit.terminus_reply`) and
    must declare the task complete when the expert did. The reward is ``string_90``: commands are
    present in both or neither, and the concatenated keystrokes are at least ``threshold`` similar.
    Components:

    - ``schema_completion``: the reply parses and does not leave a completed task unfinished.
    - ``exact_commands``: the same keystrokes, command by command.
    - ``string_90``: equal to the reward.
    """
    validate_terminus(spec)
    try:
        reply = parse_terminus_reply(text)
    except TerminusReplyError as error:
        return _terminus_reward("unparsed_reply", error=str(error))
    if spec.expected_task_complete and not reply.task_complete:
        return _terminus_reward("task_incomplete")
    if bool(spec.expected_keystrokes) != bool(reply.keystrokes):
        return _terminus_reward("commands_presence_differs", schema_completion=True, similarity=0.0)
    similarity = SequenceMatcher(None, "".join(spec.expected_keystrokes), "".join(reply.keystrokes)).ratio()
    similar = similarity >= spec.threshold
    return _terminus_reward(
        "similar" if similar else "dissimilar",
        schema_completion=True,
        exact_commands=reply.keystrokes == spec.expected_keystrokes,
        similar=similar,
        similarity=similarity,
    )


def _terminus_reward(
    reason: str, *, schema_completion: bool = False, exact_commands: bool = False, similar: bool = False, **detail: Any
) -> Reward:
    components = {
        "schema_completion": float(schema_completion),
        "exact_commands": float(exact_commands),
        "string_90": float(similar),
    }
    return scored(float(similar), reason=reason, components=components, **detail)


def grade(spec: PivotToolCallSpec | TerminusSpec, _tests_dir: Path, workspace: Path) -> Reward:
    text = read_output(spec, workspace)
    if text is None:
        return scored(0.0, reason="no_output")
    if isinstance(spec, TerminusSpec):
        return grade_terminus_candidate(spec, text)
    validate_pivot_tool_call(spec)
    try:
        calls = spec_from_table(
            {"mode": "predicted_action", "expected_calls": json.loads(text, object_pairs_hook=unique_object)}
        )
        assert isinstance(calls, PredictedActionSpec)
        validate_predicted_action(calls)
    except (ValueError, InvalidTask, RecursionError):
        return scored(0.0, reason="invalid_function_calls")
    return grade_pivot_tool_call_candidate(spec, calls.expected_calls)
