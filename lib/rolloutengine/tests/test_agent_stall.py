# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for the repeat-stall stop in the agent harness."""

import json

import pytest

from rolloutengine.harness.external import AgentHarness, ReplyMatch
from rolloutengine.models import Prompt
from rolloutengine.test_support import ReplayModel, arithmetic_task, engine, rollout_spec

STALL = {"repeat_stall_copies": 3}


def terminus(command: str) -> str:
    """A Terminus JSON reply that runs one command."""
    return json.dumps({"analysis": "a", "plan": "p", "commands": [{"keystrokes": command, "duration": 1.0}]})


def terminus_xml(keystrokes: str) -> str:
    return (
        "<response><analysis>read</analysis><plan>inspect</plan>"
        f'<commands><keystrokes duration="1">{keystrokes}</keystrokes></commands></response>'
    )


def bash(command: str) -> dict:
    """An assistant message with one ``bash`` tool call."""
    return {
        "role": "assistant",
        "tool_calls": [
            {
                "id": "0",
                "type": "function",
                "function": {"name": "bash", "arguments": json.dumps({"command": command})},
            }
        ],
    }


def text_agent(turns: int, replies: list[dict], *, annotated: bool = False):
    """An agent that sends the task prompt, then one prompt per reply, and keeps the engine's history."""

    async def agent(_context, completion):
        messages = [{"role": "user", "content": "What is six plus six?"}]
        for index in range(turns):
            turn = await completion(Prompt(tuple(messages), {}))
            assistant = dict(replies[index])
            if annotated:
                assistant["annotations"] = []
            messages.extend([assistant, {"role": "user", "content": "unchanged output"}])

    return agent


async def run_agent(agent, model, limits, *, reply_match=ReplyMatch.EXACT):
    runner = engine(model, harnesses={"agent": AgentHarness(agent, reply_match=reply_match)})
    return await runner.run_task(rollout_spec(arithmetic_task(), harness="agent", max_turns=12, **limits))


@pytest.mark.parametrize("command", [terminus("cat notes.txt"), terminus_xml("cat notes.txt")])
async def test_agent_stall_stop_fires_on_repeated_actions(command):
    model = ReplayModel([{"role": "assistant", "content": command}] * 8)
    result = await run_agent(text_agent(8, model.messages), model, STALL)

    assert result.rollout.stop_reason == "repeat_stall"
    assert len(model.requests) == 3


async def test_stopped_agent_is_still_graded():
    model = ReplayModel([{"role": "assistant", "content": "12"}] * 8)
    result = await run_agent(text_agent(8, model.messages), model, STALL)

    assert result.rollout.stop_reason == "repeat_stall"
    assert result.grade.reward == 1.0


async def test_changed_observation_prevents_a_stall():
    model = ReplayModel([{"role": "assistant", "content": terminus("cat notes.txt")}] * 8)

    async def agent(_context, completion):
        messages = [{"role": "user", "content": "What is six plus six?"}]
        for index in range(8):
            turn = await completion(Prompt(tuple(messages), {}))
            messages.extend([dict(turn.message), {"role": "user", "content": f"output {index}"}])

    result = await run_agent(agent, model, STALL)
    assert result.rollout.stop_reason == "stop"
    assert len(model.requests) == 8


@pytest.mark.parametrize("command", ["", "sleep 5", "ps aux", "jobs -p"])
async def test_wait_only_terminus_actions_never_stall(command):
    model = ReplayModel([{"role": "assistant", "content": terminus(command)}] * 8)
    result = await run_agent(text_agent(8, model.messages), model, STALL)
    assert result.rollout.stop_reason == "stop"


@pytest.mark.parametrize("command", ["sleep 5", "ps aux"])
async def test_wait_only_tool_actions_never_stall(command):
    model = ReplayModel([bash(command)] * 8)
    result = await run_agent(text_agent(8, model.messages), model, STALL)
    assert result.rollout.stop_reason == "stop"


async def test_repeated_tool_actions_stall():
    model = ReplayModel([bash("cat notes.txt")] * 8)
    result = await run_agent(text_agent(8, model.messages), model, STALL)
    assert result.rollout.stop_reason == "repeat_stall"


async def test_stall_is_off_by_default():
    model = ReplayModel([{"role": "assistant", "content": terminus("cat notes.txt")}] * 8)
    result = await run_agent(text_agent(8, model.messages), model, {})
    assert result.rollout.stop_reason == "stop"
    assert len(model.requests) == 8


async def test_budget_reaches_before_the_stall():
    model = ReplayModel([{"role": "assistant", "content": terminus("cat notes.txt")}] * 8)
    result = await run_agent(text_agent(8, model.messages), model, {**STALL, "max_total_tokens": 1})
    assert result.rollout.stop_reason == "budget_reached"


async def test_empty_annotations_keep_one_conversation_without_a_stall_limit():
    """A reply that only adds empty annotations matches the history, whatever the stall limit."""
    model = ReplayModel([{"role": "assistant", "content": terminus("cat notes.txt")}] * 8)
    result = await run_agent(text_agent(8, model.messages, annotated=True), model, {}, reply_match=ReplyMatch.NORMALIZED)

    assert result.rollout.stop_reason == "stop"
    assert len(result.rollout.conversations) == 1
    assert len(result.rollout.conversations[0].steps) == 8


async def test_restarted_conversation_counts_for_the_stall():
    """An agent that resends its history as a new conversation still stalls on the same actions."""
    model = ReplayModel([{"role": "assistant", "content": terminus("cat notes.txt")}] * 8)
    result = await run_agent(text_agent(8, model.messages, annotated=True), model, STALL)

    assert result.rollout.stop_reason == "repeat_stall"
    assert len(model.requests) == 3
