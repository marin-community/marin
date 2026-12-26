# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Ask a second time for a math answer the first reply got wrong.

The task's own grader decides the rollout; the episode only chooses whether to
spend another turn on a correction prompt. Grading the intermediate reply with the
same verifier keeps the two decisions consistent.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

from taskcompendium.models import TaskSpec, VerifyitGrader, verifyit_spec
from taskcompendium.runtime.resources import resource_bytes
from taskcompendium.submission import conversation_messages
from verifyit.candidate import grade_candidate
from verifyit.grade import Status

from rolloutengine.harness.core import HarnessContext
from rolloutengine.models import ModelTurn, Prompt, Transition

MATH_CORRECTION_SESSION = "math_correction"
"""The session name a math task uses to ask for a correction turn."""
ATTEMPT_PROMPT = (
    "Please provide your step-by-step reasoning, and also include a tentative numeric answer at the end "
    "in the exact format: '#### ANSWER'."
)
FINAL_PROMPT = "Now provide only the final numeric answer in the exact format: '#### ANSWER'."


@dataclass
class MathCorrectionEpisode:
    """One math attempt: the first reply, then a correction prompt while turns remain."""

    task: TaskSpec
    max_turns: int | None
    """The session's turn limit; ``None`` leaves the correction loop to the model's stop."""
    resources: Mapping[str, bytes] = field(default_factory=dict)
    turns: int = 0

    @classmethod
    def open(cls, context: HarnessContext) -> "MathCorrectionEpisode":
        return cls(
            context.task,
            context.limits.max_turns,
            {resource.path: resource_bytes(resource) for resource in context.task.resources.verifier},
        )

    async def prepare(self) -> Prompt:
        return Prompt(tuple(conversation_messages(self.task.context.events)), {})

    async def advance(self, turn: ModelTurn) -> Transition:
        self.turns += 1
        remaining = None if self.max_turns is None else self.max_turns - self.turns
        if (remaining is not None and remaining <= 0) or self._correct(turn.text):
            return Transition(done=True, metrics={"steps": self.turns})
        prompt = ATTEMPT_PROMPT if remaining is None or remaining > 1 else FINAL_PROMPT
        return Transition(
            done=False,
            observations=({"role": "user", "content": prompt},),
            metrics={"steps": self.turns},
        )

    async def close(self) -> None:
        pass

    def _correct(self, text: str) -> bool:
        grader = self.task.grader
        if not isinstance(grader, VerifyitGrader):
            raise TypeError(f"A math correction needs a verifyit grader, not {grader.kind}")
        verdict = grade_candidate(verifyit_spec(grader), text, self.resources)
        return verdict.status is Status.SCORED and verdict.reward == 1.0
