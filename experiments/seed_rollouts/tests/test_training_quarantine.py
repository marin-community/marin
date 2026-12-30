# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json

import pytest

from experiments.seed_rollouts.training_quarantine import REASON, SYSTEMVERILOG, pack_training_exclusion


@pytest.mark.parametrize(
    ("source", "network", "command", "completed", "expected"),
    [
        (SYSTEMVERILOG, "open", "curl https://github.com/", True, REASON),
        (SYSTEMVERILOG, "open", "curl https://grep.app/", True, REASON),
        (SYSTEMVERILOG, "open", "curl https://sourcegraph.com/", True, REASON),
        (SYSTEMVERILOG, "open", "curl https://www.google.com/", True, REASON),
        (SYSTEMVERILOG, "open", "curl https://github.com.example.invalid/", True, None),
        (SYSTEMVERILOG, "open", "curl https://github.com/", False, None),
        (SYSTEMVERILOG, "closed", "curl https://github.com/", True, None),
        ("other/source", "open", "curl https://github.com/", True, None),
    ],
)
def test_pack_flags_completed_fetches_from_open_systemverilog(source, network, command, completed, expected):
    messages = [
        {
            "role": "assistant",
            "tool_calls": [{"id": "fetch", "function": {"name": "bash", "arguments": json.dumps({"command": command})}}],
        }
    ]
    if completed:
        messages.append({"role": "tool", "tool_call_id": "fetch", "content": "test observation"})
    raw = {"sandbox_network": [{"observed": network}], "conversations": [{"messages": messages}]}
    assert pack_training_exclusion({"source": source}, raw) == expected
