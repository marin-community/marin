# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One continuation from a pinned token prefix, closed by the task's structure grader.

The reference prefix and its expected completion travel in the task's private session
inputs; the verdict comes from the task's own `structure_closure` grader, so this
episode only sends the prefix and reports the scorer's components as metrics.
"""

from dataclasses import asdict, dataclass

from pydantic import BaseModel, ConfigDict, Field, model_validator
from taskcompendium.models import TaskSpec
from taskcompendium.submission import conversation_messages
from verifyit.closure_scoring import (
    CLOSURE_REGION_SCORER,
    ClosureFormat,
    closure_response_content,
    closure_state,
    score_closure,
    score_closure_region,
)
from verifyit.structure_closure import PrefixStatus

from rolloutengine.harness.core import HarnessContext
from rolloutengine.models import ModelTurn, Prompt, Transition
from rolloutengine.session import session_parameters

STRUCTURE_CLOSURE_SESSION = "structure_closure"
"""The session name a structure-closure task uses for its replay."""
SNOWBALL_TURN_END_MARKERS = ("<|eot_id|>", "<|end_of_text|>")
_FIELDS = ("prompt_token_ids", "format", "family", "control", "prefix", "expected")


class ClosurePrompt(BaseModel):
    """The private structure a closure task continues and the completion it expects."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    prompt_token_ids: tuple[int, ...] = Field(min_length=1)
    format: ClosureFormat
    family: str = Field(min_length=1)
    control: str = Field(min_length=1)
    prefix: str
    expected: str

    @model_validator(mode="after")
    def valid_reference(self) -> "ClosurePrompt":
        if not self.expected.startswith(self.prefix):
            raise ValueError("Closure reference must extend the supplied structure prefix")
        if closure_state(self.prefix, self.format).status != PrefixStatus.EXTENDABLE:
            raise ValueError("Closure task requires an unfinished, extendable prefix")
        if not score_closure(self.expected, self.expected, self.format).success:
            raise ValueError("Closure reference must be complete and valid")
        return self


@dataclass
class StructureClosureEpisode:
    """Send the pinned prefix once and report the closure scorer's components."""

    task: TaskSpec
    prompt: ClosurePrompt

    @classmethod
    def open(cls, context: HarnessContext) -> "StructureClosureEpisode":
        extras = session_parameters(context.task).extras
        missing = [name for name in _FIELDS if name not in extras]
        if missing:
            raise ValueError(f"A structure-closure task is missing its session inputs: {', '.join(missing)}")
        return cls(context.task, ClosurePrompt.model_validate({name: extras[name] for name in _FIELDS}))

    async def prepare(self) -> Prompt:
        return Prompt(
            tuple(conversation_messages(self.task.context.events)),
            {"skip_special_tokens": False},
            token_ids=self.prompt.prompt_token_ids,
        )

    async def advance(self, turn: ModelTurn) -> Transition:
        content = closure_response_content(
            turn.text, stop_reason=turn.stop_reason, terminal_markers=SNOWBALL_TURN_END_MARKERS
        )
        score = score_closure_region(self.prompt.prefix + content, self.prompt.expected, self.prompt.format)
        metric = f"{CLOSURE_REGION_SCORER}/{self.prompt.family}/{self.prompt.control}"
        return Transition(done=True, metrics={f"{metric}/{name}": float(value) for name, value in asdict(score).items()})

    async def close(self) -> None:
        pass
