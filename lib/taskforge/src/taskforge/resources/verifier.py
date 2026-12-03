# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Keep one reusable verifier machine for a Taskforge round."""

import asyncio
import logging
from dataclasses import dataclass

from rolloutengine.engine import RolloutEngine
from rolloutengine.models import GradedRollout, Model, TaskRolloutSpec
from shellbox.machine import Machine, MachineSpec, MachineTerminated
from shellbox.process_session import own_cleanup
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
        self.lock = asyncio.Lock()
        self.notify: Notify = logging.warning
        self.rollouts = SolverRollouts(self)
        self.grades = CandidateReplays(self)

    async def close(self) -> None:
        machine, self.machine, self.request = self.machine, None, None
        if machine is not None:
            closing = own_cleanup(machine.close())
            await close_resource(lambda: asyncio.shield(closing), self.notify, timeout=self.cleanup_timeout)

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

    async def grade(self, verifier: Verifier) -> GradeResult:
        """Run a staged verifier while holding the round's lock."""
        try:
            async with asyncio.timeout_at(verifier.startup_deadline):
                machine = await self._machine(verifier.request)
            return await verifier.grade(machine)
        except BaseException:
            await self.close()
            raise

    async def grade_after_solver(self, verifier: Verifier) -> GradeResult:
        async with asyncio.timeout_at(verifier.startup_deadline):
            await self.lock.acquire()
        try:
            return await self.grade(verifier)
        finally:
            self.lock.release()


@dataclass(frozen=True, slots=True)
class SolverRollouts:
    verifier: RoundVerifier

    async def run_task(self, spec: TaskRolloutSpec, model: Model, *, rollout_id: str | None = None) -> GradedRollout:
        return await self.verifier.engine.run_task(
            spec, model, rollout_id=rollout_id, verify=self.verifier.grade_after_solver
        )


@dataclass(frozen=True, slots=True)
class CandidateReplays:
    verifier: RoundVerifier

    async def run_task(self, spec: TaskRolloutSpec, model: Model, *, rollout_id: str | None = None) -> GradedRollout:
        if spec.verifier_machine is None:
            return await self.verifier.engine.run_task(spec, model, rollout_id=rollout_id)
        # Admission wait is outside the replay's rollout deadline.
        async with self.verifier.lock:
            return await self.verifier.engine.run_task(spec, model, rollout_id=rollout_id, verify=self.verifier.grade)
