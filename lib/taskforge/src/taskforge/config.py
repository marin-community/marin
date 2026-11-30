# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Runtime composition: Python adapters paired with immutable policy data."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol, cast

from taskcompendium.models import TaskResource

from taskforge.harness.protocol import Harness, Tool
from taskforge.harness.tools.submit import Gate
from taskforge.models import BandRules, Budget, Decision, Exit, Stage, Workpiece
from taskforge.policy import Policy


class ReviewRules(Protocol):
    def __call__(self, workpiece: Workpiece, band: BandRules, budget: Budget) -> Decision: ...


def no_files(_workpiece: Workpiece, _policy: Policy) -> tuple[TaskResource, ...]:
    return ()


@dataclass(frozen=True, slots=True)
class WorkspaceHydration:
    """Files added to every author workspace at ``/<path>``; defaults to none.

    ``rendered`` may depend on the workpiece and must be deterministic. Only the author
    sandbox receives these files; solvers, adversaries, and graders see a file only when
    the author includes it in the task.
    """

    static: tuple[TaskResource, ...] = ()
    rendered: Callable[[Workpiece, Policy], tuple[TaskResource, ...]] = no_files


type Target = Stage | Callable[[Workpiece], Stage | None] | None
type Edge[E: Exit] = tuple[Target, Callable[[Workpiece, E], Workpiece]]
type Transitions = Mapping[tuple[Stage, type[Exit]], Edge[Exit]]


def transition[E: Exit](
    stage: Stage, kind: type[E], target: Target, adapt: Callable[[Workpiece, E], Workpiece]
) -> tuple[tuple[Stage, type[Exit]], Edge[Exit]]:
    """Register a typed stage-exit transition for exact exit-class dispatch."""
    return (stage, kind), (target, cast(Callable[[Workpiece, Exit], Workpiece], adapt))


@dataclass(frozen=True, slots=True)
class TaskforgeConfig:
    """Executable adapters and policy settings driving a workpiece run."""

    policy: Policy
    author: Harness
    adversaries: Mapping[str, Harness]
    tools: Mapping[str, Mapping[str, Tool[object]]]
    submit_gate: Gate
    review: ReviewRules
    band: BandRules
    budget: Budget
    transitions: Transitions
    initial_stage: Stage = Stage.AUTHOR
    workspace: WorkspaceHydration = WorkspaceHydration()
