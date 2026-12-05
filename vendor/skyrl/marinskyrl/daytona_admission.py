"""Share a configured Daytona disk allowance across one job's rollout workers."""

import asyncio
import math
import os
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from uuid import uuid4

import ray
from loguru import logger
from omegaconf import DictConfig
from ray.actor import ActorHandle
from rolloutengine.models import TaskRolloutSpec
from shellbox.machine import MachineSpec
from skyrlrecipe.declared import DAYTONA_EVAL_BACKEND
from taskcompendium.models import GraderMachine, NoGrader, VerifyitGrader, grades_with_judge
from shellbox.process_session import own_cleanup


@dataclass(frozen=True)
class DaytonaBudget:
    """Owner-supplied disk quota, concurrent arms and headroom for one job."""

    org_disk_gib: int
    sandbox_disk_gib: int
    concurrent_arms: int
    reserve_fraction: float

    def __post_init__(self) -> None:
        if min(self.org_disk_gib, self.sandbox_disk_gib, self.concurrent_arms) <= 0:
            raise ValueError("Daytona disk quotas and concurrent arms must be positive")
        if not 0 <= self.reserve_fraction < 1:
            raise ValueError("Daytona reserve_fraction must lie in [0, 1)")
        if self.sandbox_limit < 1:
            raise ValueError("The configured Daytona job allowance cannot fit one sandbox")

    @property
    def sandbox_limit(self) -> int:
        return math.floor(
            self.org_disk_gib * (1 - self.reserve_fraction) / self.concurrent_arms / self.sandbox_disk_gib
        )

    def slots(self, storage_mb: int | None) -> int:
        # Unspecified disk is reserved at the configured sandbox shape. Explicit larger disks
        # consume multiple slots without changing the authored machine's resource request.
        return max(1, math.ceil((storage_mb or 0) / (self.sandbox_disk_gib * 1024)))


class DaytonaCapacityPool:
    """One job's leases; lost workers and failed deletion keep capacity reserved."""

    def __init__(self, limit: int):
        if limit <= 0:
            raise ValueError("Daytona capacity must be positive")
        self.limit = limit
        self.leases: dict[str, int] = {}
        self.used = 0
        self.available = asyncio.Condition()

    async def acquire(self, token: str, slots: int) -> None:
        if not 0 < slots <= self.limit:
            raise ValueError("One sandbox exceeds the job's configured Daytona disk allowance")
        async with self.available:
            await self.available.wait_for(lambda: self.used + slots <= self.limit)
            if token in self.leases:
                raise ValueError("Duplicate Daytona reservation token")
            self.leases[token] = slots
            self.used += slots

    async def release(self, token: str) -> None:
        async with self.available:
            self.used -= self.leases.pop(token)
            self.available.notify_all()


_RESERVATION: ContextVar["_AttemptReservation | None"] = ContextVar("daytona_reservation", default=None)


@dataclass
class _AttemptReservation:
    owner: "RayDaytonaAdmission"
    token: str
    slots: int
    children: dict[str, int] = field(default_factory=dict)
    closing: bool = False
    release_task: asyncio.Task | None = None

    def acquire(self, slots: int) -> str:
        if self.closing or sum(self.children.values()) + slots > self.slots:
            raise ValueError("Daytona machine exceeds its declared attempt reservation")
        token = uuid4().hex
        self.children[token] = slots
        self.owner.children[token] = self
        return token

    async def release(self, token: str) -> None:
        self.children.pop(token)
        self.owner.children.pop(token)
        await self._release_when_idle()

    async def close(self) -> None:
        self.closing = True
        await self._release_when_idle()

    async def _release_when_idle(self) -> None:
        if not self.closing or self.children:
            return
        if self.release_task is None:
            self.release_task = own_cleanup(self.owner._release_remote(self.token))
        await asyncio.shield(self.release_task)


@dataclass(frozen=True)
class RayDaytonaAdmission:
    """Serializable client sharing job leases across worker processes and attempt scopes."""

    pool: ActorHandle
    budget: DaytonaBudget
    shares_evaluation_account: bool
    children: dict[str, _AttemptReservation] = field(default_factory=dict, init=False, repr=False)

    async def _release_after(self, acquisition: asyncio.Future, token: str) -> None:
        await acquisition
        await self._release_remote(token)

    async def _acquire_slots(self, slots: int) -> str:
        token = uuid4().hex
        acquisition = asyncio.ensure_future(self.pool.acquire.remote(token, slots))
        try:
            await asyncio.shield(acquisition)
        except asyncio.CancelledError:
            # A pending remote grant remains owned even when its local waiter is cancelled.
            own_cleanup(self._release_after(acquisition, token))
            raise
        return token

    async def acquire(self, spec: MachineSpec) -> str:
        slots = self.budget.slots(spec.storage_mb)
        reservation = _RESERVATION.get()
        if reservation is not None and reservation.owner is self:
            return reservation.acquire(slots)
        return await self._acquire_slots(slots)

    async def _release_remote(self, token: str) -> None:
        await self.pool.release.remote(token)

    async def release(self, token: str) -> None:
        reservation = self.children.get(token)
        if reservation is not None:
            await reservation.release(token)
        else:
            await self._release_remote(token)

    @asynccontextmanager
    async def reserve_attempt(self, spec: TaskRolloutSpec):
        """Reserve task and separate grader machines together, preventing nested-acquire deadlock."""
        backends = {"daytona"}
        if self.shares_evaluation_account:
            backends.add(DAYTONA_EVAL_BACKEND)
        machines = [spec.task_machine]
        grader = spec.task.grader
        remote_judge = isinstance(grader, VerifyitGrader) and grades_with_judge(grader)
        if not isinstance(grader, NoGrader) and not remote_judge and isinstance(grader.placement, GraderMachine):
            machines.append(spec.verifier_machine)
        slots = sum(
            self.budget.slots(machine.storage_mb) for machine in machines if machine and machine.backend in backends
        )
        if not slots:
            yield
            return
        reservation = _AttemptReservation(self, await self._acquire_slots(slots), slots)
        context = _RESERVATION.set(reservation)
        try:
            yield
        finally:
            _RESERVATION.reset(context)
            await asyncio.shield(own_cleanup(reservation.close()))


def job_daytona_admission(config: DictConfig) -> RayDaytonaAdmission | None:
    """Create the driver-owned capacity actor once, before serializing worker specs."""
    settings = config.environment.task_sessions.get("daytona")
    capacity = None if settings is None else settings.get("capacity")
    if capacity is None:
        return None
    budget = DaytonaBudget(**dict(capacity))
    logger.info(
        "Daytona disk admission: {} slots of {} GiB; org={} GiB arms={} reserve={}",
        budget.sandbox_limit,
        budget.sandbox_disk_gib,
        budget.org_disk_gib,
        budget.concurrent_arms,
        budget.reserve_fraction,
    )
    workers = config.trajectory_runner.rollout_workers.num_workers
    tasks = config.trajectory_runner.max_concurrent_tasks
    # Every start may wait concurrently; leave room for every holder's release RPC too.
    # Otherwise queued acquires can occupy Ray's default actor concurrency and deadlock release.
    concurrency = workers * tasks + budget.sandbox_limit + 1
    actor = ray.remote(num_cpus=0, max_restarts=0, max_concurrency=concurrency)(DaytonaCapacityPool)
    evaluation_key_env = settings.get("eval_api_key_env")
    shares_evaluation_account = (
        not evaluation_key_env or os.environ[evaluation_key_env] == os.environ[settings.api_key_env]
    )
    return RayDaytonaAdmission(actor.remote(budget.sandbox_limit), budget, shares_evaluation_account)
