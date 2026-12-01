# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repair a ``TaskSpec`` written by another source, in process.

``repair`` runs the same workpiece as the driver's ``*.task.json`` inputs: validation and review measure
the task as written, and only a review that asks for changes opens an author session.
"""

from taskcompendium.models import TaskSpec

from taskforge.coordinator import run_workpiece
from taskforge.effects.log import EventLog
from taskforge.model.controls import Control
from taskforge.model.workpiece import Submission, Terminal, Workpiece
from taskforge.policy import SOURCE_IMAGES, SOURCE_TASK_ID, SOURCE_TASK_SOURCE, Policy
from taskforge.policy.defaults import DEFAULT_POLICY
from taskforge.resources.sandbox.factories import grading_environment
from taskforge.stages.classify import replayable_grade
from taskforge.wiring import environment_endpoint, environment_web_key, install, runtime

REPAIR_ARM = "T"
"""Repair authors get the ``validate`` tool, so they can check a fix against the measurements before submitting."""
SOURCE_TASK_NOTES = "source task"


class RepairFailed(Exception):
    """The repair ended without an accepted task: rejected, abandoned, or held.

    A workpiece is held when review cannot decide or when a stage's machines keep failing.
    """

    def __init__(self, workpiece: Workpiece) -> None:
        decision = workpiece.decisions[-1] if workpiece.decisions else None
        super().__init__(f"Repair of workpiece {workpiece.id} ended {workpiece.terminal}: {decision}")
        self.workpiece = workpiece


def source_workpiece(task: TaskSpec, controls: tuple[Control, ...], findings: tuple[str, ...] = ()) -> Workpiece:
    """The new workpiece for a task from another source, with the controls and findings its caller supplies."""
    submission = Submission(task, controls, SOURCE_TASK_NOTES)
    return Workpiece(task.id, submission=submission, source=submission, source_findings=findings)


def source_images(seed: Workpiece) -> tuple[str, ...]:
    """The container images a task from another source brings, for ``sandbox.source_images``; none for a proposal.

    These are the task's and its grader's own images, the pinned image included when the source uses it:
    lowering admits exactly these for the task, so a revision cannot move it onto another image.
    """
    if seed.proposal is not None or seed.submission is None:
        return ()
    task = seed.submission.task
    grader = grading_environment(task)
    images = {task.environment_requirements.docker_image, None if grader is None else grader.docker_image}
    return tuple(sorted(image for image in images if image is not None))


def source_settings(seed: Workpiece) -> dict[str, list[str] | str]:
    """The policy settings owned by ``seed``: a source task's images and identity, unset otherwise."""
    if seed.source is None:
        return {SOURCE_IMAGES: [], SOURCE_TASK_ID: "", SOURCE_TASK_SOURCE: ""}
    task = seed.source.task
    return {
        SOURCE_IMAGES: list(source_images(seed)),
        SOURCE_TASK_ID: task.id,
        SOURCE_TASK_SOURCE: task.source.model_dump_json(),
    }


async def repair(
    task: TaskSpec,
    controls: tuple[Control, ...] = (),
    findings: tuple[str, ...] = (),
    *,
    policy: Policy = DEFAULT_POLICY,
    log: EventLog | None = None,
) -> TaskSpec:
    """Validate ``task`` and revise it until review accepts it; return the accepted task.

    A task whose ``controls`` meet their expected grades and whose solver pass rate is in the band comes
    back unchanged. Otherwise an author revises it, keeping its ``id``, ``source`` and images. The model
    endpoint and keys come from ``GLM_BASE_URL`` or ``GLM_RELAY_JOB``, ``GLM_API_KEY`` and
    ``PARALLEL_API_KEY``; sandboxes need an Iris controller.

    Args:
        task: The task to repair.
        controls: The source's controls for ``task``; without them review always asks the author for some.
        findings: What the caller already knows is wrong with ``task``, one finding per entry. Every repair
            prompt lists them before review's findings. They reach the author only when review asks for
            changes: a task that passes validation as written comes back unchanged.
        policy: Prompts and settings; the source task's images and identity are set from ``task``.
        log: The event log to record into, such as one with a durable sink; an in-memory log by default.

    Raises:
        RepairFailed: review rejected the task, the author abandoned it, or the workpiece was held.
    """
    seed = source_workpiece(task, controls, findings)
    policy = policy.overlaid(source_settings(seed))
    async with runtime(policy, REPAIR_ARM, environment_endpoint(policy), environment_web_key()) as (config, resources):
        result = await run_workpiece(
            seed, config, resources, log or EventLog(replayable=replayable_grade), install=install
        )
    if result.terminal is not Terminal.ACCEPTED:
        raise RepairFailed(result)
    assert result.submission is not None
    return result.submission.task
