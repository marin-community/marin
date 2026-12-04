# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from rltypes.conversations import ChatMessage, ModelGeneration, RolloutConversation, RolloutMessage


def _generation(stop_reason: str = "stop") -> ModelGeneration:
    return ModelGeneration(
        prompt_token_ids=[1],
        response_token_ids=[2],
        request_options_json="{}",
        stop_reason=stop_reason,
    )


def test_rollout_conversation_derives_initial_messages_turns_and_prefixes() -> None:
    system = RolloutMessage(message=ChatMessage(role="system", content="Be concise."))
    prompt = RolloutMessage(message=ChatMessage(role="user", content="Run ls."))
    reply1 = RolloutMessage(message=ChatMessage(role="assistant", content=""), generation=_generation("tool_calls"))
    tool = RolloutMessage(message=ChatMessage(role="tool", content="a.txt", tool_call_id="c1"))
    reply2 = RolloutMessage(message=ChatMessage(role="assistant", content="One file."), generation=_generation("stop"))
    trailing = RolloutMessage(message=ChatMessage(role="user", content="Thanks."))

    conversation = RolloutConversation(
        attempt_id="a",
        rollout_id="r",
        conversation_index=0,
        messages=[system, prompt, reply1, tool, reply2, trailing],
    )

    assert conversation.initial_messages == (system, prompt)
    first, second = conversation.turns()
    assert (first.message_index, first.entry, first.observations) == (2, reply1, (tool,))
    assert (second.message_index, second.entry, second.observations) == (4, reply2, (trailing,))
    assert conversation.prefix_through(0) == (system, prompt, reply1)
    assert conversation.prefix_through(1) == (system, prompt, reply1, tool, reply2)


def test_rollout_conversation_without_turns_treats_all_messages_as_initial() -> None:
    prompt = RolloutMessage(message=ChatMessage(role="user", content="Hello"))
    conversation = RolloutConversation(attempt_id="a", rollout_id="r", conversation_index=0, messages=[prompt])

    assert conversation.initial_messages == (prompt,)
    assert conversation.turns() == ()
