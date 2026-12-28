# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run one task attempt: the machines, the harness under the attempt deadline, grading, and cleanup."""

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from contextlib import AsyncExitStack
from dataclasses import asdict, dataclass, replace

from shellbox.context import ShellboxContext
from shellbox.machine import DEFAULT_MACHINE_OUTPUT_LIMIT_BYTES, Machine
from shellbox.transfer import DownloadRejected
from taskcompendium.grading_result import GRADING_DURATION_SECONDS, GRADING_FAILURE, GradeResult, GradingFailure, Outcome
from taskcompendium.models import CONVERSATION_ANSWERS, NoGrader
from taskcompendium.runtime.grading import Verifier
from taskcompendium.runtime.output_capture import captured_output_files
from taskcompendium.submission import conversation_messages

from rolloutengine.cleanup import _Cleanup
from rolloutengine.event_delivery import _EventDelivery
from rolloutengine.grading import _grade_rollout, _grading_attempt
from rolloutengine.harness.core import Harness, HarnessContext
from rolloutengine.machines import _prepare_machine
from rolloutengine.models import (
    ATTEMPT_SECONDS_METRIC,
    CLEANUP_ERRORS_DIAGNOSTIC,
    GRADING_SECONDS_METRIC,
    SETUP_COMPLETED_METRIC,
    SETUP_SECONDS_METRIC,
    AttemptEnded,
    AttemptStarted,
    Graded,
    GradedRollout,
    GradedRolloutInterrupted,
    MachineReady,
    Model,
    RolloutContractError,
    RolloutObserver,
    RolloutOperation,
    TaskGradeSource,
    TaskRolloutSpec,
)
from rolloutengine.recorder import _CleanupScope, _failure_record, _Recorder, _run_harness
from rolloutengine.validation import agent_verifier_capabilities, validate_spec


class _Interrupted(Exception):
    """Carry the failed operation to the attempt boundary; the original error is the cause."""

    def __init__(self, operation: RolloutOperation):
        super().__init__(operation)
        self.operation = operation


@dataclass(frozen=True)
class WorkspaceHooks:
    """Inspect or restore the machine after setup and capture it before grading."""

    prepared: Callable[[Machine], Awaitable[None]]
    finished: Callable[[Machine], Awaitable[None]]


async def _captured_outputs(spec: TaskRolloutSpec, machine: Machine | None) -> dict[str, bytes]:
    task = spec.task
    if machine is None or not task.output_paths:
        return {}
    return await captured_output_files(
        machine,
        task.output_paths,
        timeout=spec.limits.verifier_timeout,
        limit_bytes=DEFAULT_MACHINE_OUTPUT_LIMIT_BYTES,
    )


@dataclass
class _Attempt:
    """One attempt's inputs, and the record, grade, and cleanup that outlive its deadline."""

    spec: TaskRolloutSpec
    harness: Harness
    rollout_id: str
    recorder: _Recorder
    cleanup: _Cleanup
    events: _EventDelivery
    grade: GradeResult
    outputs: dict[str, bytes]
    verify: Callable[[Verifier], Awaitable[GradeResult]] | None = None
    workspace: WorkspaceHooks | None = None
    setup_seconds: float | None = None
    grading_seconds: float | None = None
    grade_source: TaskGradeSource | None = None


class RolloutEngine:
    """Run task attempts with a deployment context and registered harnesses.

    Each run supplies the model under rollout. The harness runs the turns, and
    the engine grades the rollout with the task's grader. An optional observer receives progress events
    while each attempt runs.
    """

    def __init__(
        self,
        machines: ShellboxContext,
        harnesses: Mapping[str, Harness],
        *,
        observer: RolloutObserver | None = None,
        host_environment: Mapping[str, str] | None = None,
    ):
        self.machines = machines
        self.harnesses = harnesses
        self.observer = observer
        self.host_environment = host_environment

    def check(self, spec: TaskRolloutSpec) -> None:
        """Check the task, harness, and machine requirements before any machine starts."""
        if spec.harness not in self.harnesses:
            raise ValueError(f"Unknown harness: {spec.harness!r}")
        harness = self.harnesses[spec.harness]
        validate_spec(spec, self.machines, required_capabilities=harness.required_machine_capabilities)
        harness.check(spec.task, spec.limits)

    async def run_task(
        self,
        spec: TaskRolloutSpec,
        model: Model,
        *,
        rollout_id: str | None = None,
        verify: Callable[[Verifier], Awaitable[GradeResult]] | None = None,
        observer: RolloutObserver | None = None,
        workspace: WorkspaceHooks | None = None,
    ) -> GradedRollout:
        """Run and grade one attempt of ``spec`` with ``model``. Release its resources outside the attempt deadline.

        The events of the attempt and ``Rollout.rollout_id`` carry ``rollout_id``, a new random ID unless the caller
        gives one. A spec runs many attempts, so the ID is an argument of the attempt, not a field of the spec. A
        given ID must be new for each call, a retry included, because ``(rollout_id, index)`` identifies an event. Queued
        events go to the observer within the cleanup deadline after the attempt releases its resources, and
        ``Rollout.metrics`` counts the events that the observer did not receive. An attempt that fails raises
        ``GradedRolloutInterrupted`` with the rollout so far and its grade.
        ``verify``, if supplied, runs the staged verifier using its own machine lifetime.
        ``observer``, if supplied, receives this attempt's events in place of the engine's observer.
        ``workspace`` runs on the task machine at the boundaries before the agent and before grading.
        """
        self.check(spec)
        harness = self.harnesses[spec.harness]
        rollout_id = uuid.uuid4().hex if rollout_id is None else rollout_id
        events = _EventDelivery(self.observer if observer is None else observer, rollout_id, spec.task.id)
        attempt = _Attempt(
            spec,
            harness,
            rollout_id,
            _Recorder(model, spec.limits, spec.trace, events, context_recovery=harness.context_recovery),
            _Cleanup(spec.limits.cleanup_timeout),
            events,
            GradeResult(Outcome.UNAVAILABLE, None, "Execution has no final grade"),
            {},
            verify,
            workspace,
        )
        started = time.monotonic()
        try:
            events.emit(AttemptStarted(spec.harness, spec.trace, spec.task.source.dataset))
            failure = await self._attempt(attempt)
            duration = time.monotonic() - started
            turns, total_tokens = attempt.recorder.turns, attempt.recorder.spent_tokens
            if failure is None:
                events.emit(AttemptEnded(attempt.recorder.stop_reason, None, None, duration, turns, total_tokens))
            else:
                events.emit(AttemptEnded(None, failure[0], repr(failure[1]), duration, turns, total_tokens))
            delivery = await events.close(spec.limits.cleanup_timeout)
        finally:
            events.cancel()
        rollout = attempt.recorder.rollout(rollout_id, attempt.outputs)
        metrics = {**rollout.metrics, **delivery, ATTEMPT_SECONDS_METRIC: duration}
        if spec.task_machine is not None:
            metrics[SETUP_COMPLETED_METRIC] = float(attempt.setup_seconds is not None)
        grade = attempt.grade
        if attempt.cleanup.errors:
            cleanup_errors = [asdict(error) for error in attempt.cleanup.errors]
            grade = replace(grade, diagnostics={**grade.diagnostics, CLEANUP_ERRORS_DIAGNOSTIC: cleanup_errors})
            metrics["cleanup_error_count"] = float(len(cleanup_errors))
        if (
            failure is None
            and attempt.grading_seconds is not None
            and grade.status in {Outcome.GRADED, Outcome.SUBMISSION_FAILURE}
        ):
            metrics[GRADING_SECONDS_METRIC] = attempt.grading_seconds - grade.verifier_setup_seconds
            metrics[SETUP_SECONDS_METRIC] = (attempt.setup_seconds or 0.0) + grade.verifier_setup_seconds
        rollout = replace(rollout, metrics=metrics)
        if failure is None:
            return GradedRollout(rollout, grade, attempt.grade_source)
        operation, cause = failure
        rollout = replace(rollout, failure=_failure_record(operation, cause))
        if isinstance(cause, RolloutContractError):
            cause.partial_rollout = GradedRollout(rollout, grade, attempt.grade_source)
            raise cause
        raise GradedRolloutInterrupted(rollout, operation, grade, attempt.grade_source) from cause

    async def _attempt(self, attempt: _Attempt) -> tuple[RolloutOperation, BaseException] | None:
        """Run the attempt under its deadline and release its resources; return the failure, if any."""
        deadline = asyncio.timeout(attempt.spec.limits.attempt_timeout)
        async with AsyncExitStack() as resources:
            try:
                async with deadline:
                    await self._run(attempt, resources, deadline)
            except TimeoutError as error:
                if not deadline.expired():
                    raise
                return RolloutOperation.ATTEMPT, error
            except _Interrupted as interrupted:
                assert interrupted.__cause__ is not None
                return interrupted.operation, interrupted.__cause__
        return None

    async def _run(self, attempt: _Attempt, resources: AsyncExitStack, deadline: asyncio.Timeout) -> None:
        spec, events = attempt.spec, attempt.events
        task = spec.task
        started = time.monotonic()
        try:
            machine = await _prepare_machine(
                task.environment_requirements,
                spec.task_machine,
                task.resources.all + task.resources.worker,
                self.machines,
                attempt.cleanup,
                resources,
                required_capabilities=attempt.harness.required_machine_capabilities | agent_verifier_capabilities(task),
                host_environment=self.host_environment,
            )
            if machine is not None and attempt.workspace is not None:
                await attempt.workspace.prepared(machine)
        except Exception as error:
            raise _Interrupted(RolloutOperation.START) from error
        if machine is not None:
            attempt.setup_seconds = time.monotonic() - started
            events.emit(MachineReady(attempt.setup_seconds))
        released = AsyncExitStack()
        await resources.enter_async_context(released)
        stopped = AsyncExitStack()
        await resources.enter_async_context(stopped)
        cleanup = _CleanupScope(stopped, released, attempt.cleanup)
        recorder = attempt.recorder
        context = HarnessContext(
            task, spec.limits, machine, events, cleanup, attempt.rollout_id, recorder.begin_turn_budget
        )
        failure = await _run_harness(attempt.harness, context, recorder, attempt_deadline=deadline)
        # Stop the agent before it can race output capture or grading. Services it left on the task machine
        # stay available to the grader until the machine is released.
        await stopped.aclose()
        if failure is None and not recorder.has_response and task.answer_type in CONVERSATION_ANSWERS:
            attempt.grade = GradeResult(Outcome.UNAVAILABLE, None, recorder.no_response_reason)
        # A model failure leaves the completed turns intact, so the engine grades them. An attempt that ended
        # before the first response, at a limit or with an agent that gave up, leaves its answer on the machine.
        elif failure is None or (
            failure[0] == RolloutOperation.MODEL
            and recorder.has_response
            and not isinstance(failure[1], RolloutContractError)
        ):
            try:
                if machine is not None and attempt.workspace is not None:
                    await attempt.workspace.finished(machine)
                await self._grade(attempt, machine, resources)
            except _Interrupted as interrupted:
                if failure is None:
                    raise
                # The model failure stays the attempt's failure, and its cause names the grading failure.
                failure[1].add_note(f"Grading the completed turns failed: {interrupted.__cause__!r}")
        if failure is not None:
            raise _Interrupted(failure[0]) from failure[1]

    async def _grade(self, attempt: _Attempt, machine: Machine | None, resources: AsyncExitStack) -> None:
        spec, recorder = attempt.spec, attempt.recorder
        conversation = recorder.graded_conversation()
        if conversation is None:
            # The attempt ended before the first response, so the grader sees an empty reply to the task.
            messages = (*conversation_messages(spec.task.context.events), {"role": "assistant", "content": ""})
            model_message_indices = ()
        else:
            messages = conversation.messages
            model_message_indices = tuple(step.message_index for step in conversation.steps)
        started = time.monotonic()
        failure = None
        deadline = asyncio.timeout(spec.limits.verifier_timeout)
        try:
            async with deadline:
                attempt.grade_source = TaskGradeSource.OUTPUT_CAPTURE
                try:
                    attempt.outputs = await _captured_outputs(spec, machine)
                except DownloadRejected as error:
                    attempt.grade = GradeResult(Outcome.SUBMISSION_FAILURE, 0.0, f"Output file rejected: {error}")
                else:
                    grader = spec.task.grader
                    if isinstance(grader, NoGrader):
                        attempt.grade_source = None
                        attempt.grade = GradeResult(Outcome.UNAVAILABLE, None, grader.reason)
                    else:
                        attempt.grade_source = TaskGradeSource.SUBMISSION_VALIDATION
                        submission = _grading_attempt(
                            messages, model_message_indices, attempt.outputs, stop_reason=recorder.stop_reason
                        )
                        if isinstance(submission, GradeResult):
                            attempt.grade = submission
                        else:
                            attempt.grade_source = TaskGradeSource.TASK_GRADING
                            attempt.grade = await _grade_rollout(
                                spec,
                                submission,
                                machine,
                                self.machines,
                                attempt.cleanup,
                                resources,
                                verify=attempt.verify,
                            )
        except TimeoutError as error:
            # A timeout of its own, such as a verifier machine that did not start, is an execution failure.
            if deadline.expired():
                attempt.grade = GradeResult(
                    Outcome.INFRA_ERROR, None, "Verifier deadline expired", failure=GradingFailure.VERIFIER_DEADLINE
                )
            else:
                failure = GradingFailure.EXECUTION
            raise _Interrupted(RolloutOperation.GRADE) from error
        except asyncio.CancelledError:
            # If the attempt deadline fired during grading, the caller receives this observation.
            failure = GradingFailure.TIMEOUT
            raise
        except Exception as error:
            failure = GradingFailure.EXECUTION
            raise _Interrupted(RolloutOperation.GRADE) from error
        finally:
            duration = time.monotonic() - started
            attempt.grading_seconds = duration
            if not isinstance(spec.task.grader, NoGrader):
                grade = attempt.grade
                diagnostics = {**grade.diagnostics, GRADING_DURATION_SECONDS: duration}
                failure = failure or grade.failure
                if failure is not None:
                    diagnostics[GRADING_FAILURE] = failure.value
                elif grade.status in {Outcome.INFRA_ERROR, Outcome.INVALID_TASK}:
                    diagnostics[GRADING_FAILURE] = grade.status.value
                attempt.grade = replace(grade, diagnostics=diagnostics)
        grade = attempt.grade
        attempt.events.emit(Graded(grade.status, grade.reward, grade.error, grade.failure, duration))
