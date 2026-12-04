# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Canonical projection between rolloutengine's in-memory records and rltypes.RolloutConversation."""

import json
from collections.abc import Callable

from rltypes.conversations import (
    ModelGeneration,
    RolloutConversation,
    RolloutMessage,
    RolloutTokenUsage,
    UnansweredRequest,
)
from rltypes.grading import RolloutGrade
from rltypes.wire import rollout_json, rollout_message_from_dict, rollout_message_to_dict

from rolloutengine.models import ConversationRecord, ModelRequest, ModelTurn, RolloutStep, TokenUsage


def unanswered_request_record(
    request: ModelRequest,
    *,
    context_rejected: bool = False,
    encode_options: Callable[[object], str] = rollout_json,
) -> UnansweredRequest:
    return UnansweredRequest(
        prompt_token_ids=None if request.prompt_token_ids is None else list(request.prompt_token_ids),
        request_options_json=encode_options(request.options),
        context_rejected=context_rejected,
    )


def rollout_conversation(
    item: ConversationRecord,
    *,
    attempt_id: str,
    rollout_id: str,
    conversation_index: int,
    step_grades: Callable[[RolloutStep], list[RolloutGrade]] | None = None,
    step_policy_steps: Callable[[RolloutStep], list[int | None] | None] | None = None,
    include_metadata: bool = False,
    encode_options: Callable[[object], str] = rollout_json,
) -> RolloutConversation:
    """Project an in-memory ConversationRecord into the canonical RolloutConversation schema."""
    initial_messages = item.messages[: item.steps[0].message_index] if item.steps else item.messages
    messages = [rollout_message_from_dict(message) for message in initial_messages]
    for step in item.steps:
        turn = step.turn
        usage = (
            None
            if turn.usage is None
            else RolloutTokenUsage(
                prompt_tokens=turn.usage.prompt_tokens,
                completion_tokens=turn.usage.completion_tokens,
            )
        )
        generation = ModelGeneration(
            prompt_token_ids=list(turn.prompt_token_ids),
            response_token_ids=list(turn.response_token_ids),
            request_options_json=encode_options(step.request_options),
            logprobs=None if turn.logprobs is None else list(turn.logprobs),
            response_policy_steps=None if step_policy_steps is None else step_policy_steps(step),
            stop_reason=turn.stop_reason,
            response_text=None if turn.text == turn.message.get("content") else turn.text,
            usage=usage,
            metadata_json=rollout_json(turn.metadata) if include_metadata and turn.metadata else None,
            grades=[] if step_grades is None else step_grades(step),
        )
        messages.append(rollout_message_from_dict(turn.message, generation))
        messages.extend(rollout_message_from_dict(message) for message in step.transition.observations)
    unanswered = (
        None
        if item.unanswered_request is None
        else unanswered_request_record(item.unanswered_request, encode_options=encode_options)
    )
    return RolloutConversation(
        attempt_id=attempt_id,
        rollout_id=rollout_id,
        conversation_index=conversation_index,
        messages=messages,
        unanswered_request=unanswered,
    )


def model_turn_from_message(entry: RolloutMessage) -> ModelTurn:
    """Reconstruct a ModelTurn from a generated RolloutMessage."""
    generation = entry.generation
    if generation is None:
        raise ValueError("RolloutMessage has no ModelGeneration")
    message = rollout_message_to_dict(entry)
    content = message.get("content")
    text = (
        generation.response_text
        if generation.response_text is not None
        else (content if isinstance(content, str) else "")
    )
    metadata = json.loads(generation.metadata_json) if generation.metadata_json is not None else {}
    usage = (
        TokenUsage(generation.usage.prompt_tokens, generation.usage.completion_tokens)
        if generation.usage is not None
        else None
    )
    return ModelTurn(
        message=message,
        prompt_token_ids=tuple(generation.prompt_token_ids),
        response_token_ids=tuple(generation.response_token_ids),
        logprobs=tuple(generation.logprobs) if generation.logprobs is not None else None,
        stop_reason=generation.stop_reason,
        text=text,
        metadata=metadata,
        usage=usage,
    )
