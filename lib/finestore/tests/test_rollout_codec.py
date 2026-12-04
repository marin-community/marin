# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math

from finestore.rl.rollouts import (
    conversation_from_evidence,
    model_turn_from_message,
    rollout_conversation,
    rollout_json,
    rollout_message_from_dict,
    rollout_message_to_dict,
)
from rltypes.rollouts import ChatMessage, ConversationRecord, ModelTurn, RolloutStep, TokenUsage, Transition


def test_openai_message_round_trips_tool_calls_reasoning_attributes_and_structured_content() -> None:
    assistant = {
        "role": "assistant",
        "content": [{"type": "text", "text": "calling"}],
        "reasoning_content": "plan first",
        "tool_calls": [
            {
                "id": "call-1",
                "type": "function",
                "function": {"name": "bash", "arguments": '{"cmd": "ls"}', "strict": True},
            }
        ],
        "name": "solver",
    }
    encoded = rollout_message_from_dict(assistant)

    assert encoded.message is not None
    assert encoded.message.reasoning_content == "plan first"
    assert encoded.message.content is None
    assert rollout_message_to_dict(encoded) == assistant


def test_rollout_json_encodes_non_finite_floats_as_null_and_preserves_lone_surrogates() -> None:
    assert json.loads(rollout_json({"score": math.nan, "inf": math.inf})) == {"score": None, "inf": None}
    malformed = {"role": "assistant", "content": "bad \ud800 text", "score": math.nan}
    encoded = rollout_message_from_dict(malformed)

    assert encoded.message is None
    assert encoded.invalid_message_json is not None
    assert rollout_message_to_dict(encoded) == {"role": "assistant", "content": "bad \ud800 text", "score": None}


def test_conversation_round_trip_keeps_wire_message_and_provider_reasoning_separate() -> None:
    prompt = ChatMessage(role="user", content="What is 6 * 7?")
    reply = ChatMessage(role="assistant", content="42")
    turn = ModelTurn(
        message=reply,
        prompt_token_ids=(1, 2),
        response_token_ids=(3,),
        logprobs=(-0.1,),
        stop_reason="stop",
        text="<think>think</think>42",
        reasoning="think",
        refusal="none",
        usage=TokenUsage(prompt_tokens=10, completion_tokens=5),
    )
    record = ConversationRecord(
        messages=(prompt, reply),
        prompt_token_ids=(1, 2),
        response_token_ids=(3,),
        loss_mask=(1,),
        logprobs=(-0.1,),
        steps=(RolloutStep(turn, Transition(done=True), response_end=0, message_index=1),),
    )

    conv = rollout_conversation(record, attempt_id="a", rollout_id="r", conversation_index=0)
    [generated] = conv.generated_messages()
    restored = model_turn_from_message(generated)

    assert generated.message is not None
    assert generated.message.reasoning_content is None
    assert restored == turn


def test_conversation_from_evidence_normalizes_legacy_steps_and_metadata_json() -> None:
    legacy_steps = {
        "messages": [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
        ],
        "steps": [
            {
                "message_index": 1,
                "request_options": {"temperature": 0.0},
                "turn": {
                    "message": {"role": "assistant", "content": "Hello"},
                    "prompt_token_ids": [1],
                    "response_token_ids": [2],
                    "stop_reason": "stop",
                    "text": "Hello",
                    "metadata": {"reasoning": "think", "refusal": "no"},
                    "usage": {"prompt_tokens": 3, "completion_tokens": 4},
                },
            }
        ],
    }
    decoded_steps = conversation_from_evidence(legacy_steps)
    [step_generated] = decoded_steps.generated_messages()
    assert step_generated.generation is not None
    assert (step_generated.generation.reasoning, step_generated.generation.refusal) == ("think", "no")

    legacy_metadata_json = {
        "attempt_id": "a",
        "rollout_id": "r",
        "conversation_index": 0,
        "messages": [
            {"message": {"role": "user", "content": "Hi"}, "generation": None},
            {
                "message": {"role": "assistant", "content": "Hello"},
                "generation": {
                    "prompt_token_ids": [1],
                    "response_token_ids": [2],
                    "request_options_json": "{}",
                    "stop_reason": "stop",
                    "metadata_json": json.dumps({"reasoning": "legacy thought", "refusal": "nope"}),
                },
            },
        ],
    }
    decoded_meta = conversation_from_evidence(legacy_metadata_json)
    [meta_generated] = decoded_meta.generated_messages()
    assert meta_generated.generation is not None
    assert (meta_generated.generation.reasoning, meta_generated.generation.refusal) == ("legacy thought", "nope")
