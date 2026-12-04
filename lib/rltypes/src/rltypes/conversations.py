# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Canonical conversation, generation, and grading models shared across RL and evaluation."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class GradeStatus(StrEnum):
    GRADED = "graded"
    SUBMISSION_FAILURE = "submission_failure"
    INVALID_TASK = "invalid_task"
    INFRA_ERROR = "infra_error"
    UNAVAILABLE = "unavailable"


class GradeFailure(StrEnum):
    TIMEOUT = "timeout"
    MISSING_REWARD = "missing_reward"
    EMPTY_REWARD = "empty_reward"
    INVALID_REWARD = "invalid_reward"
    EXECUTION = "execution"
    GRADER_EXIT = "grader_exit"
    GRADER_TIMEOUT = "grader_timeout"


class GradeVerdict(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    NOT_REPORTED = "not_reported"


class CapturedStream(BaseModel):
    text: str
    truncated: bool


class GraderProcess(BaseModel):
    """The grader process outcome and the bounded evidence from each stream."""

    exit_reason: Literal["exited", "timed_out"] | None = None
    exit_code: int | None = None
    stdout: CapturedStream | None = None
    stderr: CapturedStream | None = None


class GraderSource(StrEnum):
    """The stage that produced a grading result or prevented grading."""

    OUTPUT_CAPTURE = "output_capture"
    SUBMISSION_VALIDATION = "submission_validation"
    TASK_GRADING = "task_grading"
    HARNESS = "harness"
    EPISODE = "episode"
    GROUP_GRADER = "group_grader"


class RolloutGrade(BaseModel):
    """One grader's outputs for a rollout or a specific model response."""

    source: GraderSource
    status: GradeStatus
    score: float | None
    verdict: GradeVerdict
    score_min: float | None = None
    score_max: float | None = None
    failure: GradeFailure | None = None
    reason: str | None = None
    detail_json: str | None = None
    diagnostics_json: str | None = None
    duration_seconds: float | None = None
    process: GraderProcess | None = None


class RolloutTokenUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int


class ModelGeneration(BaseModel):
    """Token and request evidence for a model response."""

    prompt_token_ids: list[int]
    response_token_ids: list[int]
    request_options_json: str
    logprobs: list[float] | None = None
    response_policy_steps: list[int | None] | None = None
    """Policy step for each response token when stamped by the engine."""
    stop_reason: str
    response_text: str | None = None
    """Transport text when it differs from the message's string content."""
    usage: RolloutTokenUsage | None = None
    metadata_json: str | None = None
    grades: list[RolloutGrade] = Field(default_factory=list)


class RolloutToolCall(BaseModel):
    id: str
    name: str
    arguments_json: str
    attributes_json: str | None = None
    function_attributes_json: str | None = None


class ChatMessage(BaseModel):
    role: str = Field(min_length=1)
    content: str | None = None
    content_json: str | None = None
    """The wire value for content other than text, including explicit null."""
    reasoning_content: str | None = None
    tool_calls: list[RolloutToolCall] | None = None
    tool_call_id: str | None = None
    attributes_json: str | None = None


class RolloutMessage(BaseModel):
    """One transcript entry, including the original payload if the message is malformed."""

    message: ChatMessage | None = None
    invalid_message_json: str | None = None
    generation: ModelGeneration | None = None


class UnansweredRequest(BaseModel):
    """A model request that produced no usable turn, with exact prompt tokens when known."""

    prompt_token_ids: list[int] | None = None
    request_options_json: str
    context_rejected: bool = False


@dataclass(frozen=True)
class ConversationTurn:
    """One generated assistant turn within a RolloutConversation, with its trailing observations."""

    message_index: int
    entry: RolloutMessage
    observations: tuple[RolloutMessage, ...]


class RolloutConversation(BaseModel):
    """One recorded conversation, keyed by its position within the rollout."""

    attempt_id: str
    rollout_id: str
    conversation_index: int
    messages: list[RolloutMessage]
    unanswered_request: UnansweredRequest | None = None

    @property
    def initial_messages(self) -> tuple[RolloutMessage, ...]:
        """Messages before the first model-generated turn."""
        for index, entry in enumerate(self.messages):
            if entry.generation is not None:
                return tuple(self.messages[:index])
        return tuple(self.messages)

    def turns(self) -> tuple[ConversationTurn, ...]:
        """Derived structured turn view: each model generation with its trailing observations."""
        indices = [index for index, entry in enumerate(self.messages) if entry.generation is not None]
        result = []
        for pos, msg_index in enumerate(indices):
            next_index = indices[pos + 1] if pos + 1 < len(indices) else len(self.messages)
            observations = tuple(self.messages[msg_index + 1 : next_index])
            result.append(ConversationTurn(msg_index, self.messages[msg_index], observations))
        return tuple(result)

    def prefix_through(self, turn_index: int) -> tuple[RolloutMessage, ...]:
        """All messages up to and including the given zero-based model turn."""
        turn = self.turns()[turn_index]
        return tuple(self.messages[: turn.message_index + 1])
