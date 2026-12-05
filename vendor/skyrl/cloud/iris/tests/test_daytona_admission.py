"""Daytona capacity belongs to the job, including queued starts and cleanup."""

import asyncio
from types import SimpleNamespace

import pytest
from daytona import DaytonaNotFoundError
from marinskyrl.daytona_admission import DaytonaBudget, DaytonaCapacityPool, RayDaytonaAdmission
from marinskyrl.task_machine_factories import task_machine_factories
from omegaconf import OmegaConf
from rolloutengine.machines import task_machine
from shellbox.backends.daytona.connection import DaytonaConnection
from shellbox.image import RegistryImage
from shellbox.machine import Backend, MachineSpec
from skyrl_train.rollouts.machines import OwnedMachineFactory
from tests.cpu.task_specs import NATIVE_ENVIRONMENT, lowered_task, machine_runtime, text_task
from taskcompendium.models import GraderMachine, ScriptGrader, ExitCodeReward


class RemoteMethod:
    """In-process transport for the Ray RPC boundary, retaining asynchronous grants."""

    def __init__(self, call):
        self.call = call

    def remote(self, *args):
        return asyncio.create_task(self.call(*args))


class PoolRPC:
    def __init__(self, pool):
        self.released = asyncio.Queue()
        self.acquire = RemoteMethod(pool.acquire)

        async def release(token):
            await pool.release(token)
            self.released.put_nowait(token)

        self.release = RemoteMethod(release)


class SandboxProvider:
    def __init__(self):
        self.live = set()
        self.peak = 0
        self.created = 0

    def client(self):
        provider = self

        class Client:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_args):
                pass

            async def create(self, params, *, timeout):
                async def execute(*args, **kwargs):
                    return SimpleNamespace(exit_code=0, result="/work\n")

                provider.live.add(params.name)
                provider.created += 1
                provider.peak = max(provider.peak, len(provider.live))
                return SimpleNamespace(id=params.name, process=SimpleNamespace(exec=execute))

            async def get(self, name):
                if name not in provider.live:
                    raise DaytonaNotFoundError("gone", status_code=404)
                return SimpleNamespace(id=name)

            async def delete(self, sandbox, *, wait=False):
                provider.live.remove(sandbox.id)

        return Client()


@pytest.mark.asyncio
@pytest.mark.parametrize("arms, expected", [(2, 838), (3, 558)])
async def test_disk_quota_is_shared_with_reserve_instead_of_multiplying_per_worker(arms, expected):
    budget = DaytonaBudget(org_disk_gib=18626, sandbox_disk_gib=10, concurrent_arms=arms, reserve_fraction=0.1)
    pool = PoolRPC(DaytonaCapacityPool(budget.sandbox_limit))
    workers = [RayDaytonaAdmission(pool, budget, True), RayDaytonaAdmission(pool, budget, True)]
    spec = MachineSpec(source=RegistryImage("fixture:latest"), storage_mb=10240)
    leases = await asyncio.gather(*(workers[index % 2].acquire(spec) for index in range(expected)))
    queued = asyncio.create_task(workers[1].acquire(spec))
    try:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(asyncio.shield(queued), 0.02)
        await workers[0].release(leases.pop())
        leases.append(await asyncio.wait_for(queued, 1))
        assert len(leases) == expected
    finally:
        queued.cancel()
        await asyncio.gather(*(workers[0].release(token) for token in leases))


@pytest.mark.asyncio
async def test_cancelled_remote_waiter_returns_its_eventual_grant():
    budget = DaytonaBudget(10, 10, 1, 0)
    pool = PoolRPC(DaytonaCapacityPool(1))
    admission = RayDaytonaAdmission(pool, budget, True)
    spec = MachineSpec(source=RegistryImage("fixture:latest"))
    first = await admission.acquire(spec)
    queued = asyncio.create_task(admission.acquire(spec))
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(asyncio.shield(queued), 0.02)
    queued.cancel()
    with pytest.raises(asyncio.CancelledError):
        await queued
    await admission.release(first)
    assert await pool.released.get() == first
    cancelled_token = await asyncio.wait_for(pool.released.get(), 1)
    assert cancelled_token != first
    replacement = await asyncio.wait_for(admission.acquire(spec), 1)
    await admission.release(replacement)


@pytest.mark.asyncio
async def test_all_worker_factories_queue_outside_startup_and_reserve_larger_disks(monkeypatch):
    provider = SandboxProvider()
    monkeypatch.setattr(DaytonaConnection, "client_factory", lambda connection: provider.client)
    monkeypatch.setenv("DAYTONA_CAPACITY_TEST", "fake-provider-key")
    budget = DaytonaBudget(20, 10, 1, 0)
    admission = RayDaytonaAdmission(PoolRPC(DaytonaCapacityPool(2)), budget, True)
    sessions = OmegaConf.create(
        {
            "daytona": {
                "api_key_env": "DAYTONA_CAPACITY_TEST",
                "ttl_minutes": 150,
                "image_build": "declarative",
                "capacity": {"org_disk_gib": 20, "sandbox_disk_gib": 10, "concurrent_arms": 1, "reserve_fraction": 0},
            }
        }
    )
    factories = [
        OwnedMachineFactory(task_machine_factories(sessions, daytona_admission=admission)[Backend.DAYTONA], "daytona")
        for _ in range(2)
    ]
    # One 20 GiB machine occupies both 10 GiB reservations, including its provider startup.
    large = await factories[0].create(MachineSpec(source=RegistryImage("fixture:latest"), storage_mb=20480))
    task = text_task().model_copy(update={"environment_requirements": NATIVE_ENVIRONMENT})
    runtime = machine_runtime("daytona").model_copy(update={"startup_timeout": 0.01, "storage_mb": 10240})
    finished = asyncio.Event()

    async def start():
        async with task_machine(task, factories[1], runtime, cleanup_timeout=1):
            finished.set()

    pending = asyncio.create_task(start())
    try:
        # This queue interval is five times the startup budget. No provider request can start yet.
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(asyncio.shield(pending), 0.05)
        assert provider.created == 1
        await large.close()
        await asyncio.wait_for(pending, 1)
        assert finished.is_set() and provider.created == 2 and not provider.live
        assert provider.peak == 1
    finally:
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
        await large.close()
        for factory in factories:
            await factory.close(asyncio.get_running_loop().time() + 1)


@pytest.mark.asyncio
async def test_separate_grader_is_reserved_with_the_agent_without_nested_slot_deadlock():
    budget = DaytonaBudget(20, 10, 1, 0)
    admission = RayDaytonaAdmission(PoolRPC(DaytonaCapacityPool(2)), budget, True)
    runtime = machine_runtime("daytona").model_copy(update={"storage_mb": 10240})
    task = text_task().model_copy(
        update={
            "environment_requirements": NATIVE_ENVIRONMENT,
            "grader": ScriptGrader(
                argv=("true",), reward=ExitCodeReward(), placement=GraderMachine(environment=NATIVE_ENVIRONMENT)
            ),
        }
    )
    spec = lowered_task(task).model_copy(update={"task_machine": runtime, "verifier_machine": runtime})
    machine = MachineSpec(source=RegistryImage("fixture:latest"), storage_mb=10240)
    competing = asyncio.Event()

    async def second_attempt():
        async with admission.reserve_attempt(spec):
            competing.set()
            agent = await admission.acquire(machine)
            verifier = await admission.acquire(machine)
            await admission.release(verifier)
            await admission.release(agent)

    async with admission.reserve_attempt(spec):
        agent = await admission.acquire(machine)
        pending = asyncio.create_task(second_attempt())
        try:
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(asyncio.shield(pending), 0.02)
            verifier = await asyncio.wait_for(admission.acquire(machine), 1)
            await admission.release(verifier)
            await admission.release(agent)
            assert not competing.is_set()
        except BaseException:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
            raise
    await asyncio.wait_for(pending, 1)
    assert competing.is_set()


@pytest.mark.asyncio
async def test_failed_child_cleanup_keeps_the_attempt_reservation_after_its_scope_exits():
    budget = DaytonaBudget(10, 10, 1, 0)
    admission = RayDaytonaAdmission(PoolRPC(DaytonaCapacityPool(1)), budget, True)
    runtime = machine_runtime("daytona").model_copy(update={"storage_mb": 10240})
    spec = lowered_task(text_task()).model_copy(update={"task_machine": runtime})
    machine = MachineSpec(source=RegistryImage("fixture:latest"), storage_mb=10240)
    async with admission.reserve_attempt(spec):
        child = await admission.acquire(machine)
    pending = asyncio.create_task(admission.acquire(machine))
    try:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(asyncio.shield(pending), 0.02)
        await admission.release(child)
        token = await asyncio.wait_for(pending, 1)
        await admission.release(token)
    finally:
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)
