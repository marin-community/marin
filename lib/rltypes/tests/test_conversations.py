# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math

from rltypes.wire import rollout_json, rollout_message_from_dict, rollout_message_to_dict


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
