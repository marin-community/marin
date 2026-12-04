# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One generation from the task's exact conversation prefix."""

from dataclasses import dataclass, field
from typing import Any

from rltypes.rollouts import chat_messages_from_wire
from taskcompendium.direct_chat import unsupported_direct_chat_features
from taskcompendium.models import CONVERSATION_ANSWERS, TaskSpec
from taskcompendium.submission import conversation_messages

from rolloutengine.harness.core import HarnessContext, ModelSession, UnsupportedTask
from rolloutengine.models import ContextRecovery, Prompt, RolloutLimits

EXACT_CHAT_HARNESS = "exact_chat"


@dataclass(frozen=True)
class ExactChatHarness:
    """Keep the task conversation unchanged and use the caller's sampling options."""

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
        if task.final_tools or task.interaction_tools or task.tool_bindings:
            raise UnsupportedTask("Exact chat does not execute tools")

    async def run(self, context: HarnessContext, session: ModelSession) -> None:
        await session.start(
            Prompt(chat_messages_from_wire(conversation_messages(context.task.context.events)), dict(self.options))
        )
        session.record()
