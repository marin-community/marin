import asyncio
import json
import os
from contextlib import AsyncExitStack
from pathlib import Path
from dataclasses import dataclass
from types import SimpleNamespace
import psutil
import pytest
import ray
from omegaconf import DictConfig, OmegaConf
from tests.cpu.tiny_training.tiny_model import build_tiny_policy
from tests.cpu.task_specs import lowered_task, task_input, text_task
from skyrl_train.config.rollout_validation import RolloutWorkerPlacement
from skyrl_train.rollouts.activity import ResponseActivity
from skyrl_train.rollouts.buffer import RolloutLease, RolloutTask
from skyrl_train.trajectory_runners.types import TaskRequestBatch
from skyrl_train.utils.algorithm_registry import sync_registries
from skyrl_train.rollouts.workers import RolloutWorkerPool, RolloutWorkerResources, WorkerShard


@pytest.mark.asyncio
@pytest.mark.parametrize("slots_per_worker", [1, 2])
async def test_sandbox_group_uses_free_permits_on_another_worker(slots_per_worker):
    config = OmegaConf.create({"trajectory_runner": {"max_concurrent_training_machine_tasks": 2 * slots_per_worker}})
    pool = RolloutWorkerPool(SimpleNamespace(config=config), RolloutWorkerResources(2, 1, 1, 30, 0))
    release = [asyncio.Event(), asyncio.Event()]
    started = asyncio.Queue()
    next_assignment = asyncio.Queue()

    def actor(index):
        activity = ResponseActivity(machine_limit=slots_per_worker)

        async def report():
            return activity.snapshot()

        async def run_task(task, writer, observe):
            if task.lease.lease_id == "next-sandbox":
                next_assignment.put_nowait(index)
            async with AsyncExitStack() as slots:
                for row in task.request.rows:
                    await slots.enter_async_context(activity.machines.hold(required=row.spec.task_machine is not None))
                await started.put((task.lease.lease_id, index))
                if task.lease.lease_id != "next-sandbox":
                    await release[index].wait()
                return 1, None

        return SimpleNamespace(
            response_activity=SimpleNamespace(remote=report),
            run_task=SimpleNamespace(remote=run_task),
        )

    def group(name, *, machine, size=1):
        row = task_input(lowered_task(text_task(name), machine=machine))
        request = TaskRequestBatch((row,) * size)
        return RolloutTask(RolloutLease(name, 0, 1), {}, request)

    submitting = asyncio.Event()

    async def submit_next_group():
        submitting.set()
        return await pool.run_task(group("next-sandbox", machine=True, size=slots_per_worker), None)

    pool._actors = [actor(0), actor(1)]
    async with asyncio.TaskGroup() as pending:
        try:
            async with asyncio.timeout(5):
                pending.create_task(pool.run_task(group("busy-sandbox", machine=True), None))
                assert await started.get() == ("busy-sandbox", 0)
                second = pending.create_task(pool.run_task(group("worker-1", machine=slots_per_worker == 2), None))
                assert await started.get() == ("worker-1", 1)
                next_group = pending.create_task(submit_next_group())
                await submitting.wait()
                if slots_per_worker == 2:
                    # Each worker has one permit free. Free the second worker for the whole group.
                    release[1].set()
                    await second
                assigned_worker = await next_assignment.get()
                if assigned_worker == 1:
                    assert await next_group == 1
        finally:
            for worker in release:
                worker.set()
    assert assigned_worker == 1


@dataclass(frozen=True)
class _FailingBuildSpec:
    config: DictConfig

    def build(self, tokenizer, shard: WorkerShard):
        records = Path(self.config.startup_records)
        (records / f"worker-{shard.index}.json").write_text(json.dumps({"pid": os.getpid()}))

        async def startup():
            if shard.index == 1:
                raise RuntimeError("runner startup failed")

        async def shutdown():
            pass

        return SimpleNamespace(startup=startup, shutdown=shutdown)


@pytest.mark.slow
@pytest.mark.parametrize("start_interval_seconds", [0, 0.01])
@pytest.mark.asyncio
async def test_shutdown_kills_every_worker_after_startup_failure(ray_init, tmp_path, start_interval_seconds):
    model = build_tiny_policy(tmp_path / "model")
    # The driver owns registries so a failed worker cannot terminate them during imports.
    sync_registries()
    records = tmp_path / "records"
    records.mkdir()
    spec = _FailingBuildSpec(
        OmegaConf.create(
            {
                "trainer": {"policy": {"model": {"tokenizer_path": str(model)}}, "disable_fast_tokenizer": False},
                "generator": {"chat_template": None},
                "startup_records": str(records),
            }
        ),
    )
    pool = RolloutWorkerPool(
        spec,
        RolloutWorkerResources(
            num_workers=3,
            cpus_per_worker=1,
            executor_threads=1,
            progress_timeout_seconds=30,
            start_interval_seconds=start_interval_seconds,
        ),
    )
    # Retain the failed startup task while shutdown releases its workers.
    startup = asyncio.create_task(pool.startup())
    with pytest.raises(ray.exceptions.RayTaskError, match="runner startup failed"):
        await asyncio.wait_for(startup, timeout=120)
    expected_workers = 3 if start_interval_seconds == 0 else 2
    async with asyncio.timeout(30):
        while len(list(records.glob("worker-*.json"))) < expected_workers:
            await asyncio.sleep(0.01)
    processes = [json.loads((records / f"worker-{index}.json").read_text())["pid"] for index in range(expected_workers)]
    assert all(psutil.pid_exists(pid) for pid in processes)
    await asyncio.wait_for(pool.shutdown(), timeout=30)
    for pid in processes:
        try:
            await asyncio.to_thread(psutil.Process(pid).wait, timeout=15)
        except (psutil.NoSuchProcess, psutil.TimeoutExpired):
            pass
        assert not psutil.pid_exists(pid), "worker survived shutdown"


@dataclass(frozen=True)
class _ExportProbeSpec:
    config: DictConfig

    def build(self, tokenizer, shard: WorkerShard):
        # Resolve the relative export path in each actor's simulated local filesystem.
        os.chdir(self.config.worker_roots[shard.index])

        async def idle():
            pass

        return SimpleNamespace(startup=idle, shutdown=idle)


@pytest.mark.slow
@pytest.mark.parametrize(("shared", "start_interval_seconds"), [(True, 0), (False, 0.01)])
@pytest.mark.asyncio
async def test_spread_workers_require_shared_export(ray_init, tmp_path, monkeypatch, shared, start_interval_seconds):
    model = build_tiny_policy(tmp_path / "model")
    sync_registries()
    driver, isolated = tmp_path / "driver", tmp_path / "isolated"
    driver.mkdir()
    isolated.mkdir()
    monkeypatch.chdir(driver)
    spec = _ExportProbeSpec(
        OmegaConf.create(
            {
                "trainer": {
                    "policy": {"model": {"tokenizer_path": str(model)}},
                    "disable_fast_tokenizer": False,
                    "export_path": "exports",
                },
                "generator": {"chat_template": None},
                "worker_roots": [str(driver), str(driver if shared else isolated)],
            }
        )
    )
    pool = RolloutWorkerPool(
        spec,
        RolloutWorkerResources(
            num_workers=2,
            cpus_per_worker=1,
            executor_threads=1,
            progress_timeout_seconds=30,
            start_interval_seconds=start_interval_seconds,
            placement=RolloutWorkerPlacement.SPREAD,
        ),
    )
    try:
        if shared:
            await asyncio.wait_for(pool.startup(), timeout=120)
            assert len(pool.activity_readers()) == 2
        else:
            with pytest.raises(RuntimeError, match="requires trainer.export_path to be shared"):
                await asyncio.wait_for(pool.startup(), timeout=120)
        assert not list(tmp_path.rglob(".rollout-worker-probe-*"))
    finally:
        await asyncio.wait_for(pool.shutdown(), timeout=30)
