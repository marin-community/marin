# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""PivotRL teacher-turn candidates from the logbooks #116 reconstruction, as single-turn TaskSpecs.

Each candidate is one teacher turn of an NVIDIA Nemotron pivot trajectory: the conversation before the turn and the
teacher's action. SWE, function-calling and conversational candidates use NeMo Gym's Responses layout
(``responses_create_params`` and ``expected_action``); Terminal candidates carry a rendered Terminus-2 prompt and the
teacher's JSON reply (``expected_answer``). A candidate whose teacher replied with a message has no deterministic
grader; :func:`target_kind` reports it so callers can keep it out of deterministically graded corpora.
"""

import hashlib
import json
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from taskcompendium.grader import verifyit_package
from taskcompendium.importers.nemo_predicted_action import (
    expected_calls_from_action,
    request_events,
    request_functions,
)
from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    FinalAction,
    PlainText,
    Source,
    TaskSpec,
    TextMessage,
)
from verifyit.spec import FunctionCall as CandidateCall
from verifyit.spec import PivotToolCallSpec, PredictedActionSpec, TerminusSpec
from verifyit.terminus_reply import parse_terminus_reply

CANDIDATES_ROOT = "s3://marin-us-east-02a/experiments/pivot-reconstruction/2026-12-03"
"""The logbooks #116 v4 reconstruction: one candidate per teacher turn, target filters applied."""

CANDIDATE_FILES = "candidates-*.jsonl.zst"


class Family(StrEnum):
    """Candidates that share a grader and a sampling corpus."""

    SWE = "swe_pivot"
    TERMINAL = "terminal_pivot"
    TOOLCALL = "toolcall_pivot"
    CONVERSATIONAL = "conversational_pivot"


@dataclass(frozen=True)
class Component:
    """One #116 component directory and the upstream release it reconstructs."""

    path: str
    family: Family
    dataset: str
    revision: str


SWE_PIVOT = "nvidia/Nemotron-RL-Agentic-SWE-Pivot-v1"
TERMINAL_PIVOT = "nvidia/Nemotron-RL-Agentic-Terminal-Pivot-v1"
CONVERSATIONAL_PIVOT = "nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Pivot-v1"
ULTRA_BLENDS = "nvidia/Nemotron-RL-Ultra-Training-Blends"
ULTRA_REVISION = "482392c14c6418e26804ea2e5d10359df9877df4"

COMPONENTS = (
    Component("swe_pivot_v1/swe_pivot_v1", Family.SWE, SWE_PIVOT, "4947a3c8ea803413a65f9eca14a96ef521b2ddf5"),
    *(
        Component(f"ultra_blends/{name}", Family.SWE, ULTRA_BLENDS, ULTRA_REVISION)
        for name in (
            "agent_swe_pivot_single_step_tool_use_with_argument_comparison_agent",
            "swe_pivot_len40k",
            "ultra_sft_step3200_swe_pivot_len40k",
            "ultra_v3_agentic_rl_step73_swe_pivot_v1_len40k",
        )
    ),
    Component(
        "terminal_pivot_v1/terminal_pivot_v1",
        Family.TERMINAL,
        TERMINAL_PIVOT,
        "eaef26944643644c8a3dbbf361ce6128142f5976",
    ),
    Component("ultra_blends/ultra_sft_step3200_toolcall_schema", Family.TOOLCALL, ULTRA_BLENDS, ULTRA_REVISION),
    Component(
        "conversational_tool_use_pivot_v1/conversational_tool_use_pivot_v1",
        Family.CONVERSATIONAL,
        CONVERSATIONAL_PIVOT,
        "9643c8103d7bfbc2d7fc4d15991d6739c612ff58",
    ),
    Component("ultra_blends/ultra_sft_step3200_tau_pivot", Family.CONVERSATIONAL, ULTRA_BLENDS, ULTRA_REVISION),
)


SAMPLING_SETTINGS = frozenset({"temperature", "top_p"})
"""Teacher sampling settings some components record; the sampling protocol replaces them."""
PROMPT_SETTINGS = ("input", "tools", "tool_choice", "parallel_tool_calls")


def candidate_key(row: dict[str, Any]) -> str:
    """A hash of the prompt and the teacher's action, equal for the same candidate in different components."""
    request = row["responses_create_params"]
    content = {
        "prompt": {key: request.get(key) for key in PROMPT_SETTINGS},
        "target": row.get("expected_answer", row.get("expected_action")),
    }
    return hashlib.sha256(json.dumps(content, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class TargetKind(StrEnum):
    FUNCTION_CALL = "function_call"
    MESSAGE = "message"
    TERMINUS = "terminus"


def target_kind(row: dict[str, Any]) -> TargetKind:
    """Whether the teacher's turn is a native function call, a message, or a Terminus-2 JSON reply."""
    if "expected_answer" in row:
        return TargetKind.TERMINUS
    if row["expected_action"].get("type") == "message":
        return TargetKind.MESSAGE
    return TargetKind.FUNCTION_CALL


def candidate_task(row: dict[str, Any], family: Family, task_id: str, source: Source) -> TaskSpec:
    """The candidate's prefix as a single-turn task graded on the teacher's action.

    Raises ``ValueError`` for a message target or a row whose conversation, tools or action cannot be represented.
    """
    kind = target_kind(row)
    if kind is TargetKind.MESSAGE:
        raise ValueError("message targets have no deterministic grader")
    if family is Family.TERMINAL:
        if kind is not TargetKind.TERMINUS:
            raise ValueError("Terminal candidates carry a Terminus-2 reply")
        return _terminus_task(row, task_id, source)
    if kind is not TargetKind.FUNCTION_CALL:
        raise ValueError(f"{family} candidates carry a native function call")
    return _function_call_task(row, family, task_id, source)


def _terminus_task(row: dict[str, Any], task_id: str, source: Source) -> TaskSpec:
    expected = parse_terminus_reply(row["expected_answer"])
    events = []
    for item in row["responses_create_params"]["input"]:
        if item.get("type", "message") != "message" or not isinstance(item.get("content"), str):
            raise ValueError("Terminus-2 history holds only text messages")
        events.append(TextMessage(role=item["role"], content=item["content"]))
    return TaskSpec(
        id=task_id,
        context=ConversationInput(events=tuple(events)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.TEXT,
        answer_format=PlainText(),
        grader=verifyit_package(
            TerminusSpec(expected_keystrokes=expected.keystrokes, expected_task_complete=expected.task_complete)
        ).grader,
        source=source,
        tags=("eval", "pivotrl-candidate"),
    )


def _empty_message(item: dict[str, Any]) -> bool:
    if item.get("type", "message") != "message" or item.get("role") not in ("system", "assistant"):
        return False
    content = item.get("content")
    if isinstance(content, list):
        return all(isinstance(part, dict) and part.get("text") == "" for part in content)
    return content == ""


def _function_call_task(row: dict[str, Any], family: Family, task_id: str, source: Source) -> TaskSpec:
    request = dict(row["responses_create_params"])
    # The Ultra function-calling rows open with an empty system message and place an empty assistant message
    # between each reasoning item and its function call; neither carries text.
    request["input"] = [item for item in request["input"] if not _empty_message(item)]
    unsupported = sorted(
        key
        for key, value in request.items()
        if key not in PROMPT_SETTINGS and key not in SAMPLING_SETTINGS and value is not None
    )
    if unsupported:
        raise ValueError(f"unsupported source request settings: {', '.join(unsupported)}")
    functions = request_functions(request)
    events = request_events(request)
    expected = expected_calls_from_action(row["expected_action"])
    tool_choice = request.get("tool_choice")
    if tool_choice not in (None, "auto", "required"):
        raise ValueError(f"unsupported source tool_choice: {tool_choice!r}")
    parallel = request.get("parallel_tool_calls")
    if parallel is False and len(expected) > 1:
        raise ValueError("multiple expected calls contradict parallel_tool_calls=false")
    advertised = {function.name for function in functions}
    if any(call.name not in advertised for call in expected):
        raise ValueError("expected function call is absent from source tools")
    calls = tuple(CandidateCall(call.name, call.arguments) for call in expected)
    if family is Family.SWE:
        if len(calls) != 1:
            raise ValueError("SWE pivots grade one expected call")
        spec: PivotToolCallSpec | PredictedActionSpec = PivotToolCallSpec(expected_calls=calls)
    else:
        spec = PredictedActionSpec(expected_calls=calls)
    return TaskSpec(
        id=task_id,
        context=ConversationInput(events=events),
        environment_requirements=EnvironmentRequirements(),
        final_tools=functions,
        answer_type=AnswerType.NATIVE_ACTION,
        answer_format=FinalAction(require_call=tool_choice == "required", max_calls=1 if parallel is False else None),
        grader=verifyit_package(spec).grader,
        source=source,
        tags=("eval", "pivotrl-candidate"),
    )
