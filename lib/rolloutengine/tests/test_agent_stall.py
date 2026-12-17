# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for the repeat-stall stop in the agent harness."""

import json

import pytest

from rolloutengine.agents.terminus.agent import TerminusParser, terminus_stall_actions
from rolloutengine.harness.external import AgentHarness, ReplyMatch, default_stall_actions
from rolloutengine.models import ModelTurn, Prompt
from rolloutengine.test_support import ReplayModel, arithmetic_task, engine, rollout_spec, tool_call

TURNS = 8


def stall_limits() -> dict:
    return {"repeat_stall_copies": 3}


TERMINUS_JSON = terminus_stall_actions(TerminusParser.JSON)
TERMINUS_XML = terminus_stall_actions(TerminusParser.XML)


def terminus(command: str) -> str:
    """A Terminus JSON reply that runs one command."""
    return json.dumps({"analysis": "a", "plan": "p", "commands": [{"keystrokes": command, "duration": 1.0}]})


def terminus_xml(keystrokes: str) -> str:
    return (
        "<response><analysis>read</analysis><plan>inspect</plan>"
        f'<commands><keystrokes duration="1">{keystrokes}</keystrokes></commands></response>'
    )


def replay_agent(turns: int, replies: list[dict], *, annotated: bool = False):
    """An agent that sends one prompt per turn, rebuilding each assistant message from ``replies``."""

    async def agent(_context, completion):
        messages = [{"role": "user", "content": "What is six plus six?"}]
        for index in range(turns):
            await completion(Prompt(tuple(messages), {}))
            assistant = dict(replies[index])
            if annotated:
                assistant["annotations"] = []
            messages.extend([assistant, {"role": "user", "content": "unchanged output"}])

    return agent


async def run_agent(agent, model, limits, *, actions=default_stall_actions, reply_match=ReplyMatch.EXACT):
    harness = AgentHarness(agent, reply_match=reply_match, stall_actions=actions)
    runner = engine(model, harnesses={"agent": harness})
    return await runner.run_task(rollout_spec(arithmetic_task(), harness="agent", max_turns=12, **limits))


@pytest.mark.parametrize("annotated", [False, True])
@pytest.mark.parametrize(
    "actions, content",
    [
        (TERMINUS_JSON, terminus("cat notes.txt")),
        (TERMINUS_XML, terminus_xml("cat notes.txt")),
    ],
)
async def test_agent_stall_stop_fires_on_repeated_actions(annotated, actions, content):
    """An agent that resends its history as a new conversation still stalls on the same actions."""
    model = ReplayModel([{"role": "assistant", "content": content}] * TURNS)
    result = await run_agent(
        replay_agent(TURNS, model.messages, annotated=annotated), model, stall_limits(), actions=actions
    )

    assert result.rollout.stop_reason == "repeat_stall"
    assert len(model.requests) == 3


async def test_stopped_agent_is_still_graded():
    model = ReplayModel([{"role": "assistant", "content": "12"}] * TURNS)
    result = await run_agent(replay_agent(TURNS, model.messages), model, stall_limits())

    assert result.rollout.stop_reason == "repeat_stall"
    assert result.grade.reward == 1.0


async def test_changed_observation_prevents_a_stall():
    model = ReplayModel([{"role": "assistant", "content": terminus("cat notes.txt")}] * TURNS)

    async def agent(_context, completion):
        messages = [{"role": "user", "content": "What is six plus six?"}]
        for index in range(TURNS):
            turn = await completion(Prompt(tuple(messages), {}))
            messages.extend([dict(turn.message), {"role": "user", "content": f"output {index}"}])

    result = await run_agent(agent, model, stall_limits(), actions=TERMINUS_JSON)
    assert result.rollout.stop_reason == "stop"
    assert len(model.requests) == TURNS


@pytest.mark.parametrize(
    "actions, message",
    [
        (TERMINUS_JSON, {"role": "assistant", "content": terminus(command)})
        for command in ["", "sleep 5", "ps aux", "jobs -p"]
    ]
    + [
        (default_stall_actions, tool_call("bash", {"command": command}, call_id="0"))
        for command in ["sleep 5", "ps aux"]
    ],
)
async def test_wait_only_actions_never_stall(actions, message):
    model = ReplayModel([message] * TURNS)
    result = await run_agent(replay_agent(TURNS, model.messages), model, stall_limits(), actions=actions)
    assert result.rollout.stop_reason == "stop"


async def test_repeated_tool_actions_stall():
    model = ReplayModel([tool_call("bash", {"command": "cat notes.txt"}, call_id="0")] * TURNS)
    result = await run_agent(replay_agent(TURNS, model.messages), model, stall_limits())
    assert result.rollout.stop_reason == "repeat_stall"


async def test_stall_is_off_by_default():
    model = ReplayModel([{"role": "assistant", "content": terminus("cat notes.txt")}] * TURNS)
    result = await run_agent(replay_agent(TURNS, model.messages), model, {}, actions=TERMINUS_JSON)
    assert result.rollout.stop_reason == "stop"
    assert len(model.requests) == TURNS


async def test_budget_reaches_before_the_stall():
    model = ReplayModel([{"role": "assistant", "content": terminus("cat notes.txt")}] * TURNS)
    result = await run_agent(
        replay_agent(TURNS, model.messages), model, {**stall_limits(), "max_total_tokens": 1}, actions=TERMINUS_JSON
    )
    assert result.rollout.stop_reason == "budget_reached"


async def test_empty_annotations_keep_one_conversation_without_a_stall_limit():
    """A reply that only adds empty annotations matches the history, whatever the stall limit."""
    model = ReplayModel([{"role": "assistant", "content": terminus("cat notes.txt")}] * TURNS)
    result = await run_agent(
        replay_agent(TURNS, model.messages, annotated=True),
        model,
        {},
        actions=TERMINUS_JSON,
        reply_match=ReplyMatch.NORMALIZED,
    )

    assert result.rollout.stop_reason == "stop"
    assert len(result.rollout.conversations) == 1
    assert len(result.rollout.conversations[0].steps) == TURNS


@pytest.mark.parametrize("arguments", ["not json", '{"command": "cat notes.txt"'])
def test_unparsable_arguments_have_their_own_identity(arguments):
    """A malformed call and a valid one that spells the same text stay different actions."""

    def turn(arguments):
        message = {"role": "assistant", "tool_calls": [{"function": {"name": "bash", "arguments": arguments}}]}
        return ModelTurn(message, (10,), (20,), (-0.5,), "stop")

    [action] = default_stall_actions(turn(arguments))
    [other] = default_stall_actions(turn(json.dumps(arguments)))
    assert action.arguments_json != other.arguments_json
