# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The core types: model requests and turns, rollout records and events, exceptions, and the task rollout spec."""

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field
from rltypes.grading import GradeResult, GraderSource, GradingFailure, Outcome
from rltypes.rollouts import (
    ChatMessage,
    GradedRollout,
    ModelRequest,
    ModelTurn,
    Rollout,
    RolloutOperation,
    TokenUsage,
)
from shellbox.requirements import MachineRuntimeSpec
from taskcompendium.models import TaskSpec, upgrade_task_payload
from verifyit.modes.grade_judge import JudgeConnection

CLEANUP_ERRORS_DIAGNOSTIC = "cleanup_errors"

GRADING_SECONDS_METRIC = "timing/grading"
SETUP_SECONDS_METRIC = "timing/setup"
SETUP_COMPLETED_METRIC = "setup_completed"
TASK_TIMING_KEYS = (GRADING_SECONDS_METRIC, SETUP_SECONDS_METRIC)
TASK_ROLLOUT_COLUMN = "task_rollout_spec"

LENGTH_STOP_REASON = "length"
MAX_TURNS_STOP_REASON = "max_turns"
TOTAL_TURN_TIMEOUT_STOP_REASON = "total_turn_timeout"
BUDGET_STOP_REASON = "budget_reached"


@dataclass(frozen=True)
class Prompt:
    """Messages and model options for a request; ``token_ids`` pins the exact prompt tokens to serve."""

    messages: tuple[ChatMessage, ...]
    options: dict[str, Any]
    token_ids: tuple[int, ...] | None = None


class ModelResponseError(ValueError):
    """An unusable endpoint response retained as JSON-safe failure evidence."""

    def __init__(self, message: str, *, response: dict[str, Any]):
        super().__init__(message)
        self.response = response
        self.response_json: str | None = None
        try:
            json.dumps(response, allow_nan=False)
        except ValueError:
            self.response_json = json.dumps(response, allow_nan=True)
            self.response = json.loads(self.response_json, parse_constant=lambda _value: None)


class ModelRequestError(RuntimeError):
    """A request failure that can carry the tokens rendered by the transport."""

    prompt_token_ids: tuple[int, ...] | None = None


class RenderedRequestFailure(ModelRequestError):
    """Carry the rendered prompt while preserving the transport's failure identity."""

    def __init__(self, error: Exception, prompt_token_ids: tuple[int, ...]):
        self.error = error
        self.prompt_token_ids = prompt_token_ids
        super().__init__(str(error))


Model = Callable[[ModelRequest], Awaitable[ModelTurn]]
"""The policy under rollout: it serves one model request and returns the exact turn."""


class ContextWindowExceeded(RuntimeError):
    """The session rejected one request; the harness may compact and send another."""


class ContextRecovery(StrEnum):
    """When a session lets the harness recover from a transport's context rejection."""

    NEVER = "never"
    ALWAYS = "always"
    AFTER_TURN = "after_turn"


class ContextRejected(Exception):
    """A transport context rejection whose original error applies when the harness cannot recover."""

    def __init__(self, error: Exception, message: str):
        self.error = error
        super().__init__(message)


class GenerationLimitReached(Exception):
    """The rendered prompt leaves no permitted generation budget.

    ``prompt_token_ids`` are the rendered prompt tokens, or empty when the server rejected the prompt
    before rendering it.
    """

    def __init__(self, prompt_token_ids: tuple[int, ...]):
        self.prompt_token_ids = prompt_token_ids
        super().__init__("The prompt reached the configured generation limit")


class RolloutInterrupted(RuntimeError):
    """An attempt that failed during ``operation``, with the rollout so far and the original exception as cause.

    ``PREPARE`` means that the harness failed before its first model turn, and ``ADVANCE`` that it failed after one.
    """

    def __init__(self, rollout: Rollout, operation: RolloutOperation):
        self.rollout = rollout
        self.operation = operation
        super().__init__(f"Rollout interrupted during {operation}")

    def __reduce__(self) -> tuple[Any, ...]:
        # The cause is not serialized; ``rollout.failure`` retains its message.
        return type(self), (self.rollout, self.operation)


class GradedRolloutInterrupted(RolloutInterrupted):
    """An interrupted task attempt, with its grade.

    ``grade`` grades the completed turns, because the engine still grades them when the model fails. It is
    unavailable when the attempt stopped before grading.
    """

    def __init__(
        self,
        rollout: Rollout,
        operation: RolloutOperation,
        grade: GradeResult,
        grade_source: GraderSource | None = None,
    ):
        super().__init__(rollout, operation)
        self.grade = grade
        self.grade_source = grade_source

    def __reduce__(self) -> tuple[Any, ...]:
        return type(self), (self.rollout, self.operation, self.grade, self.grade_source)


class RolloutEnded(Exception):
    """The attempt permits no more model requests. After a failed model request, the model's error is the cause."""


class LimitReached(RolloutEnded):
    """A turn, token, or length limit ended the attempt. A harness lets it propagate, and the attempt ends normally."""

    def __init__(self, stop_reason: str):
        super().__init__(f"The rollout reached a limit: {stop_reason}")
        self.stop_reason = stop_reason


class RolloutContractError(ValueError):
    """Rollout evidence violates the exact-token contract."""

    partial_rollout: GradedRollout | None = None


class RolloutEventType(StrEnum):
    """Names each event payload, so a serialized event keeps its type."""

    ATTEMPT_STARTED = "attempt_started"
    MACHINE_READY = "machine_ready"
    CONVERSATION_STARTED = "conversation_started"
    MODEL_TURN_COMPLETED = "model_turn_completed"
    TOOL_CALL_COMPLETED = "tool_call_completed"
    TRANSITION_COMPLETED = "transition_completed"
    GRADED = "graded"
    ATTEMPT_ENDED = "attempt_ended"


@dataclass(frozen=True)
class AttemptStarted:
    """The attempt passed validation: the spec's harness and trace mode, and the dataset of the task's source.

    ``trace`` tells a reader whether the token counts in the attempt's events are checked. Under
    ``TraceMode.MESSAGES`` they are the endpoint's report.
    """

    harness: str
    trace: "TraceMode"
    dataset: str
    type: RolloutEventType = field(default=RolloutEventType.ATTEMPT_STARTED, init=False)


@dataclass(frozen=True)
class MachineReady:
    """The task machine is created, its resources installed, and its setup commands run."""

    duration: float
    type: RolloutEventType = field(default=RolloutEventType.MACHINE_READY, init=False)


@dataclass(frozen=True)
class ConversationStarted:
    """The harness started a conversation with ``messages`` and ``options``, including its advertised tools.

    ``duration`` is the time from the start of the harness, or from the last model turn, to this request.
    """

    messages: tuple[ChatMessage, ...]
    options: dict[str, Any]
    duration: float
    type: RolloutEventType = field(default=RolloutEventType.CONVERSATION_STARTED, init=False)


@dataclass(frozen=True)
class ModelTurnCompleted:
    """A model turn passed the token checks; ``message`` is the assistant message it produced."""

    turn_index: int
    message: ChatMessage
    stop_reason: str
    prompt_token_count: int
    response_token_count: int
    usage: TokenUsage | None
    metadata: dict[str, Any]
    duration: float
    type: RolloutEventType = field(default=RolloutEventType.MODEL_TURN_COMPLETED, init=False)


@dataclass(frozen=True)
class ToolCallCompleted:
    """A harness tool call returned an observation; ``done`` means the call ended the rollout.

    The observation itself arrives in the turn's ``TransitionCompleted``, keyed by ``call_id``.
    """

    call_id: str
    name: str
    observation_bytes: int
    done: bool
    duration: float
    type: RolloutEventType = field(default=RolloutEventType.TOOL_CALL_COMPLETED, init=False)


@dataclass(frozen=True)
class TransitionCompleted:
    """The harness handled a turn: it sent ``observations``, started a new conversation, or ended.

    ``duration`` is the time from the model turn to the harness's next request or its end.
    """

    turn_index: int
    done: bool
    observations: tuple[ChatMessage, ...]
    duration: float
    type: RolloutEventType = field(default=RolloutEventType.TRANSITION_COMPLETED, init=False)


@dataclass(frozen=True)
class Graded:
    status: Outcome
    reward: float | None
    error: str | None
    failure: GradingFailure | None
    duration: float
    type: RolloutEventType = field(default=RolloutEventType.GRADED, init=False)


@dataclass(frozen=True)
class AttemptEnded:
    """The attempt returned with ``stop_reason``, or was interrupted during ``operation`` by ``error``.

    ``duration`` covers the whole attempt, including resource cleanup. ``turns`` counts the model turns and
    ``total_tokens`` the tokens that the model requests spent, so this event summarizes the attempt.
    """

    stop_reason: str | None
    operation: RolloutOperation | None
    error: str | None
    duration: float
    turns: int
    total_tokens: int
    type: RolloutEventType = field(default=RolloutEventType.ATTEMPT_ENDED, init=False)


RolloutEventPayload = (
    AttemptStarted
    | MachineReady
    | ConversationStarted
    | ModelTurnCompleted
    | ToolCallCompleted
    | TransitionCompleted
    | Graded
    | AttemptEnded
)


@dataclass(frozen=True)
class RolloutEvent:
    """One event of the attempt that ``RolloutEngine.run_task`` started with ``rollout_id`` for task ``task_id``.

    ``index`` is the event's position in the attempt, counted when the engine emits it, so a missing index
    is an event that the observer did not receive. ``(rollout_id, index)`` identifies the event, because each
    ``run_task`` call has its own ``rollout_id``. The last events of an attempt can be lost without a gap,
    so the events are complete when ``AttemptEnded`` is among them and every lower index is present.
    ``emitted_at`` is the wall-clock time of the emit in seconds since the epoch, because delivery is later.
    """

    rollout_id: str
    task_id: str
    index: int
    emitted_at: float
    payload: RolloutEventPayload


class RolloutObserver(Protocol):
    """Receive rollout progress in order, delivered off the rollout's path.

    The attempt never waits on delivery, so a slow or failing observer cannot change a rollout. After the
    attempt releases its resources, ``run_task`` waits up to ``cleanup_timeout`` for queued events.
    """

    async def on_event(self, event: RolloutEvent) -> None: ...


class EventSink(Protocol):
    """Queue an event payload for delivery as a ``RolloutEvent`` of the current attempt; never blocks."""

    def emit(self, payload: RolloutEventPayload) -> None: ...


class TraceMode(StrEnum):
    """The evidence a rollout records for each model turn."""

    EXACT_TOKENS = "exact_tokens"
    """Served token IDs, loss masks, and log probabilities under the exact-token contract."""
    MESSAGES = "messages"
    """Unchecked, informational token IDs with an all-zero loss mask; never train on these rollouts."""


TRACE_METRIC = "trace"
"""``Rollout.metrics`` key that marks every ``TraceMode.MESSAGES`` record with the mode's value."""


class RolloutLimits(BaseModel):
    """Turn, token, and time limits for one attempt.

    ``max_total_tokens`` stops model requests when the tokens spent, plus the known part of the next
    prompt, reach the threshold. The known part is the last request's prompt and response. The new
    observations of a request are not in that count, so the last request sent can exceed the threshold
    by its observation and response tokens. ``None`` sets no threshold. A ``max_turns`` of ``None`` sets no
    turn limit, so the attempt ends only on its token budget, its deadlines, or a ``"length"`` stop.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    max_turns: int | None = Field(gt=0)
    max_total_tokens: int | None = Field(gt=0)
    model_turn_timeout: float | None = Field(gt=0)
    tool_turn_timeout: float | None = Field(gt=0)
    total_turn_timeout: float | None = Field(gt=0)
    attempt_timeout: float | None = Field(gt=0)
    verifier_timeout: float | None = Field(gt=0)
    cleanup_timeout: float = Field(gt=0)


class TaskRolloutSpec(BaseModel):
    """An unchanged task definition and the choices that run it.

    ``harness`` names a harness registered with the engine. A machine selection of ``None``
    supplies no machine.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    task: TaskSpec
    harness: str = Field(min_length=1)
    task_machine: MachineRuntimeSpec | None
    verifier_machine: MachineRuntimeSpec | None
    judge_connection: JudgeConnection | None = Field(default=None, exclude=True)
    """The service of a judge grader, which grades on the host. ``model_dump``, JSON, and pickle leave it out,
    so a spec loaded from them has none. Without it, the engine reads ``VERIFYIT_JUDGE_BASE_URL`` and
    ``VERIFYIT_JUDGE_API_KEY``."""
    limits: RolloutLimits
    trace: TraceMode = TraceMode.EXACT_TOKENS

    @classmethod
    def from_artifact(cls, document: str) -> "TaskRolloutSpec":
        """Read a lowered rollout, including published rows that carry a legacy backend and user."""
        payload = json.loads(document)
        for role in ("task_machine", "verifier_machine"):
            runtime = payload.get(role)
            if not isinstance(runtime, dict):
                continue
            runtime.pop("backend", None)
            user = runtime.pop("user", None)
            if user is None:
                continue
            task = payload["task"] = upgrade_task_payload(payload["task"])
            environment = (
                task.setdefault("environment_requirements", {})
                if role == "task_machine"
                else task["grader"]["placement"]["environment"]
            )
            if environment.get("execution_user") not in (None, user):
                raise ValueError(f"{role} user conflicts with its declared execution user")
            environment["execution_user"] = user
        return cls.model_validate(payload)

    def __getstate__(self) -> dict[Any, Any]:
        # Pickle leaves out the judge connection and its API key, as JSON does. The state holds the live fields.
        state = super().__getstate__()
        fields = {**state["__dict__"], "judge_connection": None}
        fields_set = state["__pydantic_fields_set__"] - {"judge_connection"}
        return {**state, "__dict__": fields, "__pydantic_fields_set__": fields_set}
