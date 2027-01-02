# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Keep one reusable verifier machine for a Taskforge round."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass
from functools import partial

from rolloutengine.engine import RolloutEngine, WorkspaceHooks
from rolloutengine.models import GradedRollout, Model, TaskRolloutSpec
from shellbox.machine import Machine, MachineSpec, MachineTerminated
from shellbox.process_session import await_cleanup, own_cleanup
from taskcompendium.grading_result import GradeResult
from taskcompendium.runtime.grading import Verifier

from taskforge.resources.execution import Notify, close_resource


class RoundVerifier:
    """Serialize grades on one machine and reset it before reuse."""

    def __init__(self, engine: RolloutEngine, cleanup_timeout: float) -> None:
        self.engine = engine
        self.cleanup_timeout = cleanup_timeout
        self.machine: Machine | None = None
        self.request: MachineSpec | None = None
        self._closing: set[asyncio.Task[None]] = set()
        self.lock = asyncio.Lock()
        self.notify: Notify = logging.warning
        self.rollouts = SolverRollouts(self)
        self.grades = CandidateReplays(self)

    def _take_machine(self) -> Machine | None:
        machine, self.machine, self.request = self.machine, None, None
        return machine

    async def _close_machine(self, machine: Machine) -> None:
        closing = own_cleanup(machine.close())
        self._closing.add(closing)
        closing.add_done_callback(self._closing.discard)
        await close_resource(lambda: asyncio.shield(closing), self.notify, timeout=self.cleanup_timeout)

    async def close(self) -> None:
        machine = self._take_machine()
        if machine is not None:
            await self._close_machine(machine)

    async def shutdown(self) -> None:
        """Drain any close that outlived a round's cleanup deadline."""
        await await_cleanup(own_cleanup(self._shutdown()))

    async def _shutdown(self) -> None:
        await self.close()
        await asyncio.gather(*self._closing, return_exceptions=True)

    async def _machine(self, request: MachineSpec) -> Machine:
        if self.machine is not None and self.request == request:
            try:
                if await self.machine.reset():
                    return self.machine
            except MachineTerminated:
                pass
        await self.close()
        machine = await self.engine.machines.create_machine(request)
        self.machine, self.request = machine, request
        # The Iris backend captures its clean baseline on the first reset.
        await machine.reset()
        return machine

    async def grade(self, cleanup: AsyncExitStack, verifier: Verifier) -> GradeResult:
        """Run a staged verifier. The caller holds the round's lock."""
        try:
            async with asyncio.timeout_at(verifier.startup_deadline):
                machine = await self._machine(verifier.request)
            return await verifier.grade(machine)
        except BaseException:
            machine = self._take_machine()
            if machine is not None:
                cleanup.push_async_callback(self._close_machine, machine)
            raise

    async def grade_after_solver(self, cleanup: AsyncExitStack, verifier: Verifier) -> GradeResult:
        async with asyncio.timeout_at(verifier.startup_deadline):
            await self.lock.acquire()
        try:
            return await self.grade(cleanup, verifier)
        finally:
            self.lock.release()

    async def run(
        self,
        spec: TaskRolloutSpec,
        model: Model,
        rollout_id: str | None,
        verify: Callable[[AsyncExitStack, Verifier], Awaitable[GradeResult]],
        workspace: WorkspaceHooks | None = None,
    ) -> GradedRollout:
        # A failed verifier is retired immediately. Its close runs outside the rollout deadlines.
        async with AsyncExitStack() as cleanup:
            return await self.engine.run_task(
                spec, model, rollout_id=rollout_id, verify=partial(verify, cleanup), workspace=workspace
            )


@dataclass(frozen=True, slots=True)
class SolverRollouts:
    verifier: RoundVerifier

    async def run_task(
        self,
        spec: TaskRolloutSpec,
        model: Model,
        *,
        rollout_id: str | None = None,
        workspace: WorkspaceHooks | None = None,
    ) -> GradedRollout:
        return await self.verifier.run(spec, model, rollout_id, self.verifier.grade_after_solver, workspace)


@dataclass(frozen=True, slots=True)
class CandidateReplays:
    verifier: RoundVerifier

    async def run_task(
        self,
        spec: TaskRolloutSpec,
        model: Model,
        *,
        rollout_id: str | None = None,
        workspace: WorkspaceHooks | None = None,
    ) -> GradedRollout:
        if spec.verifier_machine is None:
            return await self.verifier.engine.run_task(spec, model, rollout_id=rollout_id, workspace=workspace)
        # Admission wait is outside the replay's rollout deadline.
        async with self.verifier.lock:
            return await self.verifier.run(spec, model, rollout_id, self.verifier.grade, workspace)
