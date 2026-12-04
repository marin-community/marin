# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from rolloutengine.models import ConversationRecord, ModelTurn, RolloutStep, TokenUsage, Transition
from rolloutengine.records import model_turn_from_message, rollout_conversation


def test_conversation_round_trip_keeps_wire_message_and_provider_reasoning_separate() -> None:
    prompt = {"role": "user", "content": "What is 6 * 7?"}
    reply = {"role": "assistant", "content": "42"}
    turn = ModelTurn(
        message=reply,
        prompt_token_ids=(1, 2),
        response_token_ids=(3,),
        logprobs=(-0.1,),
        stop_reason="stop",
        text="<think>think</think>42",
        metadata={"reasoning": "think"},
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

    conv = rollout_conversation(record, attempt_id="a", rollout_id="r", conversation_index=0, include_metadata=True)
    [generated] = conv.generated_messages()
    restored = model_turn_from_message(generated)

    assert generated.message is not None
    assert generated.message.reasoning_content is None
    assert restored == turn
