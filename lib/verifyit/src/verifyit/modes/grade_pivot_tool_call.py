# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Mode pivot_tool_call: an expert's next tool call in NVIDIA's Nemotron SWE pivot releases.

Ports NeMo Gym's SWE pivot argument verifier (``common/verification_utils.py``) at the SWE pivot
agent's word-overlap threshold of 0.0, used by ``nvidia/Nemotron-RL-Agentic-SWE-Pivot-v1`` and the
Ultra blends' SWE pivot subsets. The candidate is the reply's function calls, so reasoning and
message text never reach the grader. Each reward carries named components in
``detail["components"]`` (each 0.0 or 1.0), so a consumer can switch criteria without regrading.
"""

from pathlib import Path
from typing import Any

from verifyit.grade import InvalidTask, Reward, read_output, scored
from verifyit.json_comparison import NumericTypePolicy, json_values_equal
from verifyit.modes.grade_predicted_action import decode_function_calls, validate_predicted_action
from verifyit.spec import FunctionCall, PivotToolCallSpec, PredictedActionSpec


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
        return _reward("no_tool_call", tool_calls=0)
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
    return _reward(reason, tool_name=bool(named), nemo=nemo, exact=exact, tool_calls=len(actual))


def word_overlap_match(expected: Any, actual: Any) -> bool:
    """NeMo Gym's argument verifier at the SWE pivot agent's word-overlap threshold of 0.0.

    NeMo scores two multi-word strings by shared words over total words against the threshold; at
    0.0 any two strings of at least two words match, so only keys, list lengths, scalar values and
    single-word strings must agree. Types follow NeMo's ``isinstance`` check, so a bool satisfies an
    expected int; floats match within 1e-6.
    """
    if not isinstance(actual, type(expected)):
        return False
    match expected:
        case dict():
            return expected.keys() == actual.keys() and all(
                word_overlap_match(value, actual[key]) for key, value in expected.items()
            )
        case list():
            return len(expected) == len(actual) and all(
                word_overlap_match(left, right) for left, right in zip(expected, actual, strict=True)
            )
        case float():
            return abs(actual - expected) < 1e-6
        case str():
            return min(len(expected.split()), len(actual.split())) >= 2 or expected == actual
        case _:
            return expected == actual


def _reward(reason: str, *, tool_name: bool = False, nemo: bool = False, exact: bool = False, **detail: Any) -> Reward:
    components = {"tool_name": float(tool_name), "nemo": float(nemo), "exact": float(exact)}
    return scored(float(nemo), reason=reason, components=components, **detail)


def grade(spec: PivotToolCallSpec, _tests_dir: Path, workspace: Path) -> Reward:
    validate_pivot_tool_call(spec)
    text = read_output(spec, workspace)
    if text is None:
        return scored(0.0, reason="no_output")
    calls = decode_function_calls(text)
    if calls is None:
        return scored(0.0, reason="invalid_function_calls")
    return grade_pivot_tool_call_candidate(spec, calls)
