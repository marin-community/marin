"""Session registry: the rollout harness that serves each task session name.

A one-turn task needs no session at all; it runs on the exact-chat harness and the
task's own verifier grades it. A session name selects an episode only when the
rollout itself has steps to take, such as asking again for a math answer or replaying
a pinned structure prefix.
"""

from collections.abc import Callable, Mapping
from concurrent.futures import Executor
from dataclasses import dataclass, replace
from functools import partial

from rolloutengine.harness.core import Harness, HarnessContext, ModelSession
from rolloutengine.harness.math_correction import MATH_CORRECTION_SESSION, MathCorrectionEpisode
from rolloutengine.harness.step import Episode, StepHarness
from rolloutengine.harness.structure_closure import STRUCTURE_CLOSURE_SESSION, StructureClosureEpisode
from rolloutengine.models import ContextRecovery, Prompt, RolloutLimits, TaskRolloutSpec
from taskcompendium.models import TaskSpec

from skyrl_gym.nemotron_tasks import NEMOTRON_ULTRA_SESSION, NemotronTaskSession

EpisodeOpener = Callable[[HarnessContext], Episode]
"""Starts one episode for an attempt."""


def episode_openers() -> dict[str, EpisodeOpener]:
    """The step-style episodes the trainer serves by session name."""
    return {
        MATH_CORRECTION_SESSION: MathCorrectionEpisode.open,
        STRUCTURE_CLOSURE_SESSION: StructureClosureEpisode.open,
    }


def episode_harnesses(
    spec: TaskRolloutSpec, openers: Mapping[str, EpisodeOpener], *, executor: Executor | None = None
) -> dict[str, Harness]:
    """Bind every session name to the harness this attempt serves it with."""
    harnesses: dict[str, Harness] = {name: StepHarness(opener) for name, opener in openers.items()}
    harnesses[NEMOTRON_ULTRA_SESSION] = _NemotronHarness(
        partial(NemotronTaskSession, spec, executor=executor)
    )
    return harnesses


@dataclass(frozen=True)
class _NemotronHarness(Harness):
    """Run one Nemotron row's agent, recording the terminal task grade for the trainer."""

    context_recovery = ContextRecovery.NEVER

    open_episode: Callable[[HarnessContext], NemotronTaskSession]

    def check(self, task: TaskSpec, limits: RolloutLimits) -> None:
        pass

    async def run(self, context: HarnessContext, session: ModelSession) -> None:
        episode = self.open_episode(context)
        context.cleanup.push("episode_close", episode.close)
        turn = await session.start(await episode.prepare())
        while True:
            transition = await episode.advance(turn)
            if transition.done:
                grade = await episode.grade((), stop_reason=turn.stop_reason, outputs={})
                transition = replace(transition, task_grade=grade)
            session.record(
                observations=transition.observations if transition.done else (),
                data=transition.for_harness().data,
                metrics=transition.metrics,
            )
            if transition.done:
                return
            if transition.reset_conversation is not None:
                turn = await session.start(Prompt(transition.reset_conversation, {}))
            else:
                turn = await session.reply(transition.observations, token_ids=transition.token_ids)
