# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared in-memory rollout, conversation, turn, and transition models."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from rltypes.grading import GradeResult, GraderSource
from rltypes.task_errors import ErrorIdentity


@dataclass(frozen=True)
class Continuation:
    """Tokens already served in this training record, which the next prompt must start with."""

    served_token_ids: tuple[int, ...]
    """The prompt and sampled response tokens of the earlier turns, as served."""
    assistant_message_index: int
    """Where the served tokens end in ``messages``: the last assistant message."""


@dataclass(frozen=True)
class ModelRequest:
    """One model inference request: messages, options, and optional token-level pinning."""

    messages: tuple[dict[str, Any], ...]
    options: dict[str, Any] = field(default_factory=dict)
    continuation: Continuation | None = None
    prompt_token_ids: tuple[int, ...] | None = None


@dataclass(frozen=True)
class TokenUsage:
    """Token counts that the model transport reports for one inference request."""

    prompt_tokens: int
    completion_tokens: int


@dataclass(frozen=True)
class ModelTurn:
    """The transport's answer to one ``ModelRequest``: the parsed message and the exact tokens."""

    message: dict[str, Any]
    """The assistant message that the transport parsed, for example with tool calls."""
    prompt_token_ids: tuple[int, ...]
    """The exact prompt tokens that the model got."""
    response_token_ids: tuple[int, ...]
    """The tokens that the model sampled."""
    logprobs: tuple[float, ...] | None
    """The log probability of each response token when it was sampled, or ``None`` if unavailable."""
    stop_reason: str
    """Why generation stopped, for example ``"stop"`` or ``"length"``."""
    text: str = ""
    """The response as plain text."""
    reasoning: str | None = None
    """Provider-reported reasoning text kept outside ``message`` when distinct from ``reasoning_content``."""
    refusal: str | None = None
    """Provider-reported refusal text, if any."""
    metadata: dict[str, Any] = field(default_factory=dict)
    """Extra data from the transport, such as provider-specific fields."""
    usage: TokenUsage | None = None
    """Token counts that the transport reports."""
    reasoning_violation: str | None = None
    """The malformed reasoning span that the transport found in the reply, if any."""
    reasoning_violation_token: int | None = None
    """Token offset within ``response_token_ids`` where ``reasoning_violation`` occurred, if located."""
    policy_steps: Sequence[int] | None = None
    """Per-response-token policy step from the inference engine, if tracked."""
    routed_experts: Any = None
    """Per-response-token MoE routed-expert array from the inference engine, if captured."""
    student_topk_indices: Sequence[Sequence[int]] | None = None
    """Per-response-token top-K candidate token IDs from the inference engine, if captured."""
    behavior_topk_logprobs: Sequence[Sequence[float]] | None = None
    """Per-response-token top-K behavior logprobs from the inference engine, if captured."""
    span_tags: Sequence[int] | None = None
    """Per-response-token span tags from the inference engine, if captured."""
    generation_token_budget: int | None = None
    """Effective generation token cap for this turn, if reported by the inference engine."""

    @property
    def request_tokens(self) -> int:
        """Tokens this request spent: the reported ``usage``, else the prompt and response token-ID counts."""
        if self.usage is not None:
            return self.usage.prompt_tokens + self.usage.completion_tokens
        return len(self.prompt_token_ids) + len(self.response_token_ids)


@dataclass(frozen=True)
class Transition:
    """What followed one model turn: observations, metrics, and optional step-level rewards/grades."""

    done: bool
    """True when the harness ended after this turn."""
    observations: tuple[dict[str, Any], ...] = ()
    """New messages after the model's message, for example tool results. The last step's never reach the model."""
    token_ids: tuple[int, ...] | None = None
    """Pins the exact tokens of the next prompt. They must start with the tokens served so far."""
    metrics: dict[str, Any] = field(default_factory=dict)
    """The step's metrics. ``Rollout.metrics`` starts from the metrics of the last step."""
    data: object = None
    """Optional harness-specific payload for the step."""
    reward: float | None = None
    grade: GradeResult | None = None
    task_grade: GradeResult | None = None
    token_rewards: tuple[float, ...] | None = None
    token_credit: tuple[float, ...] | None = None
    reward_components: dict[str, float] = field(default_factory=dict)
    reset_conversation: tuple[dict[str, Any], ...] | None = None


@dataclass(frozen=True)
class RolloutStep:
    turn: ModelTurn
    transition: Transition
    response_end: int
    """The index of the turn's last response token in the conversation's ``response_token_ids``."""
    message_index: int
    """The index of the turn's message in the conversation's ``messages``."""
    request_options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ConversationRecord:
    """One conversation of an attempt: from a ``ModelSession.start`` to the next one, or to the end."""

    messages: tuple[dict[str, Any], ...]
    """The chat of this conversation, through its last model response."""
    prompt_token_ids: tuple[int, ...]
    """The tokens of the first prompt of this conversation."""
    response_token_ids: tuple[int, ...]
    """All tokens after the first prompt: each sampled response and the observation tokens between them."""
    loss_mask: tuple[int, ...]
    """One value per response token: 1 for a sampled token, 0 for an observation. All 0 in a messages trace."""
    logprobs: tuple[float, ...] | None
    """The sampling log probability of each response token, 0.0 for observation tokens. None if a turn had none."""
    steps: tuple[RolloutStep, ...] = ()
    """One step per model turn of this conversation: the turn, the transition, and where its tokens end."""
    unanswered_request: ModelRequest | None = None
    """The last sent model request when the conversation ended without its response."""


@dataclass(frozen=True)
class Rollout:
    """What happened in one attempt: its conversations, with their token evidence and steps, and the run outputs."""

    rollout_id: str
    """The ID of the attempt, the same as in its events."""
    conversations: tuple[ConversationRecord, ...]
    """One record for each conversation that the harness started, in order."""
    stop_reason: str
    """Why the attempt ended, for example ``"stop"``, ``"length"``, ``"max_turns"``, or ``"budget_reached"``."""
    metrics: dict[str, Any] = field(default_factory=dict)
    """The last step's metrics, and engine values such as the count of undelivered events."""
    outputs: dict[str, bytes] = field(default_factory=dict)
    """The files under ``TaskSpec.output_paths``, by path. The engine reads them after the harness ends."""
    failure: ErrorIdentity | None = None
    """For an interrupted attempt: the failure identity with its exception name, category, cause,
    operation, provider status, and retry disposition."""
    rejected_request: ModelRequest | None = None
    """The terminal rejected request when the harness could have recovered but ended instead."""


@dataclass(frozen=True)
class GradedRollout:
    """One attempt of a task, and its grade."""

    rollout: Rollout
    grade: GradeResult
    """The result of task grading or the reason the submission could not be graded."""
    grade_source: GraderSource | None = None
    """Which part of task grading produced evidence for this attempt."""


class RolloutOperation(StrEnum):
    ATTEMPT = "attempt"
    START = "start"
    PREPARE = "prepare"
    MODEL = "model"
    ADVANCE = "advance"
    GRADE = "grade"
