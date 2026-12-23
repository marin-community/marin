# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import base64
import json

import numpy as np
import pytest
from levanter.inference.binary import encode_frame

from experiments.evaluation.knotmeter.native_snowball_probe import validate_chat_stream


def test_chat_preflight_requires_routes_on_the_finished_choice():
    frame = encode_frame(
        {"choices": [{"completion_tokens": 1}]},
        {
            "prompt_token_ids": np.array([10, 11], dtype=np.int32),
            "choice.0.token_ids": np.array([12], dtype=np.int32),
            "choice.0.expert_ids": np.zeros((1, 3, 1), dtype=np.uint8),
            "choice.0.expert_valid": np.array([True, True, False]),
        },
    )
    routes = {"levanter_route_frame": base64.b64encode(frame).decode("ascii")}
    delta = {"choices": [{"index": 0, "finish_reason": None}]}
    final = {"choices": [{"index": 0, "finish_reason": "length"}]}

    def stream(*events):
        return [*("data: " + json.dumps(event) for event in events), 'data: {"choices":[]}', "data: [DONE]"]

    # The usage event between the final choice and [DONE] carries no routes.
    valid = stream(delta, final | routes)
    validate_chat_stream(valid, capture_routes=True)
    validate_chat_stream(stream(delta, final), capture_routes=False)
    with pytest.raises(RuntimeError):
        validate_chat_stream(valid[:-1], capture_routes=True)
    with pytest.raises(RuntimeError):
        validate_chat_stream(stream(delta | routes, final), capture_routes=True)
    with pytest.raises(RuntimeError):
        validate_chat_stream(stream(delta, final | {"levanter_route_frame": None}), capture_routes=True)
    with pytest.raises(ValueError):
        validate_chat_stream(stream(delta, final | {"levanter_route_frame": "AAAA"}), capture_routes=True)
