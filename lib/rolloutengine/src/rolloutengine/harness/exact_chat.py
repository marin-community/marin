# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One generation from the task's exact conversation prefix."""

from dataclasses import dataclass, field
from typing import Any

from taskcompendium.direct_chat import unsupported_direct_chat_features
from taskcompendium.models import CONVERSATION_ANSWERS, FinalAction, TaskSpec
from taskcompendium.submission import conversation_messages

from rolloutengine.harness.core import Harness, HarnessContext, ModelSession, UnsupportedTask
from rolloutengine.harness.shell import task_prompt
from rolloutengine.models import ContextRecovery, Prompt, RolloutLimits

EXACT_CHAT_HARNESS = "exact_chat"


@dataclass(frozen=True)
class ExactChatHarness(Harness):
    """Generate one reply from the original task conversation.

    For final-action tasks, shell prompt options override caller options. The
    harness records the reply without executing its tool calls.
    """

    context_recovery = ContextRecovery.NEVER

    options: dict[str, Any] = field(default_factory=dict)

    def check(self, task: TaskSpec, limits: RolloutLimits) -> None:
        unsupported = tuple(
            feature for feature in unsupported_direct_chat_features(task) if feature != "grader.placement"
        )
        if unsupported:
            raise UnsupportedTask(f"Exact chat cannot satisfy: {', '.join(unsupported)}")
        if task.answer_type not in CONVERSATION_ANSWERS:
            raise UnsupportedTask("Exact chat requires a conversation answer")
        if task.interaction_tools or task.tool_bindings:
            raise UnsupportedTask("Exact chat does not execute tools")
        if task.final_tools and not isinstance(task.answer_format, FinalAction):
            raise UnsupportedTask("Exact chat advertises final tools only for a final action")

    async def run(self, context: HarnessContext, session: ModelSession) -> None:
        task = context.task
        if task.final_tools:
            prompt = task_prompt(task, None, ())
            await session.start(Prompt(prompt.messages, {**self.options, **prompt.options}))
        else:
            await session.start(Prompt(tuple(conversation_messages(task.context.events)), dict(self.options)))
        session.record()
