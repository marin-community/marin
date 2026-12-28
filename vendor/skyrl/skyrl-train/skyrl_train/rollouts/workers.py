"""Rollout workers: processes that each host one trajectory runner, and the pool the trainer uses as its runner."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from typing import Protocol, TypeVar
from uuid import uuid4

import ray
from finestore.rl.run_records import run_records_root
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from ray.actor import ActorHandle
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
from rigging.filesystem.storage_path import StoragePath
from transformers import PreTrainedTokenizerBase

from skyrl_train.config.rollout_validation import RolloutWorkerPlacement
from skyrl_train.rollout_observability import RolloutTimings, current_rollout_observation, measure_rollout
from skyrl_train.rollouts.activity import ResponseActivity, Snapshot
from skyrl_train.rollouts.buffer import RolloutTask, RolloutWriter
from skyrl_train.tokenizer import tokenizer_from_config
from skyrl_train.trajectory_runners.base import TrajectoryRunner
from skyrl_train.trajectory_runners.types import TrainingPhase, TrajectoryBatch, TaskRequestBatch
from skyrl_train.utils.fd_monitor import start_fd_monitor
from skyrl_train.utils.utils import configure_ray_worker_logging
from skyrl_train.worker_setup import configure_worker_process

_Result = TypeVar("_Result")
_SANDBOX_CAPACITY_INTERVAL = 1.0


class RolloutWorkers(Protocol):
    """The rollout processes a coordinator hands tasks to."""

    async def run_task(self, task: RolloutTask, writer: RolloutWriter) -> int:
        """Generate and write one group, returning its response token count."""
        ...


def detached_config(config: DictConfig) -> DictConfig:
    """Return a resolved copy without OmegaConf parent references, to send to a rollout worker."""
    return OmegaConf.create(OmegaConf.to_container(config, resolve=True))


@dataclass(frozen=True)
class WorkerShard:
    """A worker's position in its pool, for runners that divide per-process limits among the workers."""

    index: int
    count: int


class WorkerRunner(TrajectoryRunner, Protocol):
    activity: ResponseActivity


class RunnerSpec(Protocol):
    """Picklable inputs that build a trajectory runner inside a rollout worker process."""

    config: DictConfig

    def build(self, tokenizer: PreTrainedTokenizerBase, shard: WorkerShard) -> WorkerRunner: ...


@dataclass(frozen=True)
class RolloutWorkerResources:
    """Size of a rollout worker pool, how its workers start, and how long a worker may go without completing a request.

    A positive ``start_interval_seconds`` staggers worker imports and tokenizer loads.
    Zero starts every worker at once.
    """

    num_workers: int
    cpus_per_worker: int
    executor_threads: int
    progress_timeout_seconds: float
    start_interval_seconds: float
    placement: RolloutWorkerPlacement = RolloutWorkerPlacement.DRIVER

    @classmethod
    def from_config(cls, config: DictConfig) -> RolloutWorkerResources:
        workers = config.trajectory_runner.rollout_workers
        return cls(
            placement=RolloutWorkerPlacement(workers.placement),
            num_workers=int(workers.num_workers),
            cpus_per_worker=int(workers.cpus_per_worker),
            executor_threads=int(workers.executor_threads),
            progress_timeout_seconds=float(workers.progress_timeout_seconds),
            start_interval_seconds=float(workers.start_interval_seconds),
        )


class RolloutWorkerStalledError(TimeoutError):
    """A rollout worker completed no request before its progress deadline."""


@ray.remote
class RolloutWorker:
    """One rollout process; its event loop runs many requests concurrently on one trajectory runner."""

    def __init__(self, spec: RunnerSpec, shard: WorkerShard, executor_threads: int):
        configure_worker_process()
        configure_ray_worker_logging()
        start_fd_monitor()
        self._executor_threads = executor_threads
        self._runner = spec.build(tokenizer_from_config(spec.config), shard)

    async def startup(self) -> None:
        asyncio.get_running_loop().set_default_executor(
            ThreadPoolExecutor(max_workers=self._executor_threads, thread_name_prefix="rollout-worker")
        )
        await self._runner.startup()

    async def write_export_probe(self, path: StoragePath, token: str) -> str:
        """Write a startup probe and return the node that wrote it."""
        node = ray.get_runtime_context().get_node_id()
        try:
            await asyncio.to_thread(path.write_text, token)
        except Exception as error:
            raise RuntimeError(f"Rollout worker on Ray node {node} could not write export probe {path}") from error
        return node

    async def remove_export_probe(self, path: StoragePath) -> None:
        await asyncio.to_thread(path.rm)

    async def shutdown(self) -> None:
        await self._runner.shutdown()

    async def response_activity(self) -> Snapshot:
        return self._runner.activity.snapshot()

    async def run(
        self, input_batch: TaskRequestBatch, observe: bool
    ) -> tuple[TrajectoryBatch, RolloutTimings | None]:
        with measure_rollout(enabled=observe) as observation:
            output = await self._runner.run(input_batch)
        return output, None if observation is None else observation.timings()

    async def run_task(
        self, task: RolloutTask, writer: RolloutWriter, observe: bool
    ) -> tuple[int, RolloutTimings | None]:
        with measure_rollout(enabled=observe) as observation:
            response_tokens = await self._runner.run_task(task, writer)
        return response_tokens, None if observation is None else observation.timings()

    async def start_eval_session(
        self,
        *,
        run_name: str,
        eval_step: int,
        val_set_name: str | None,
    ) -> None:
        await self._runner.start_eval_session(run_name=run_name, eval_step=eval_step, val_set_name=val_set_name)

    async def stop_eval_session(self) -> None:
        await self._runner.stop_eval_session()


class RolloutWorkerPool:
    """Rollout worker actors that the trainer uses as its trajectory runner.

    Each training request goes whole to one worker. Sandbox groups use available machine permits,
    and other groups use pending request counts. Evaluation uses the same pool and blocks new training submissions.
    Active training requests drain first unless the runner permits overlap. A request fails with
    ``RolloutWorkerStalledError`` when its worker completes nothing for the progress timeout.

    Workers default to the driver node. Spread placement distributes their memory use across Ray nodes.
    """

    def __init__(self, spec: RunnerSpec, resources: RolloutWorkerResources):
        self._spec = spec
        self._resources = resources
        self._actors: list[ActorHandle] = []
        # Ray async actors accept every request concurrently, and a runner may queue them behind its own limits, so
        # a worker is stalled only when none of its requests completes, not when one request is slow.
        self._pending = [0] * resources.num_workers
        self._last_progress: list[float | None] = [None] * resources.num_workers
        self._routing = asyncio.Condition()
        self._eval_session_active = False
        self._has_machine_limit = (
            OmegaConf.select(spec.config, "trajectory_runner.max_concurrent_training_machine_tasks") is not None
        )
        self._machine_free: list[int | None] = []
        self._next_capacity_sample = 0.0

    def activity_readers(self) -> list[Callable[[], Awaitable[Snapshot]]]:
        return [actor.response_activity.remote for actor in self._actors]

    async def startup(self) -> None:
        count = self._resources.num_workers
        interval = self._resources.start_interval_seconds
        if interval == 0:
            actors = [self._launch_worker(index) for index in range(count)]
            self._actors = actors
            await asyncio.gather(*(self._start_worker(actor) for actor in actors))
            logger.info("Rollout workers started: count={}", count)
            return
        for index in range(count):
            if index:
                await asyncio.sleep(interval)
            actor = self._launch_worker(index)
            self._actors.append(actor)
            await self._start_worker(actor)
            logger.info("Rollout worker {}/{} started", index + 1, count)

    async def _start_worker(self, actor: ActorHandle) -> None:
        if self._resources.placement is RolloutWorkerPlacement.SPREAD:
            export_path = str(self._spec.config.trainer.export_path)
            token = uuid4().hex
            probe = StoragePath(run_records_root(export_path)) / f".rollout-worker-probe-{token}"
            node = await actor.write_export_probe.remote(probe, token)
            try:
                contents = await asyncio.to_thread(probe.read_text)
                if contents != token:
                    raise ValueError("Export probe contents differ from what the worker wrote")
            except Exception as error:
                raise RuntimeError(
                    f"The driver could not verify the rollout export probe from Ray node {node} at {probe}. "
                    "Spread placement requires trainer.export_path to be shared by the driver and all rollout workers."
                ) from error
            finally:
                try:
                    await actor.remove_export_probe.remote(probe)
                except Exception as error:
                    logger.warning("Could not remove rollout export probe {} from Ray node {}: {}", probe, node, error)
        await actor.startup.remote()

    def _launch_worker(self, index: int) -> ActorHandle:
        strategy = (
            "SPREAD"
            if self._resources.placement is RolloutWorkerPlacement.SPREAD
            else NodeAffinitySchedulingStrategy(node_id=ray.get_runtime_context().get_node_id(), soft=False)
        )
        worker = RolloutWorker.options(num_cpus=self._resources.cpus_per_worker, scheduling_strategy=strategy)
        return worker.remote(self._spec, WorkerShard(index, self._resources.num_workers), self._resources.executor_threads)

    async def shutdown(self) -> None:
        actors, self._actors = self._actors, []
        # Kill every worker before reporting any that failed to shut down cleanly.
        results = await asyncio.gather(*(actor.shutdown.remote() for actor in actors), return_exceptions=True)
        for actor in actors:
            ray.kill(actor)
        errors = [result for result in results if isinstance(result, Exception)]
        if errors:
            raise ExceptionGroup("rollout worker shutdown failed", errors)

    async def run(self, input_batch: TaskRequestBatch) -> TrajectoryBatch:
        return await self._observed(
            input_batch, lambda actor, observe: actor.run.remote(input_batch, observe)
        )

    async def run_task(self, task: RolloutTask, writer: RolloutWriter) -> int:
        return await self._observed(
            task.request, lambda actor, observe: actor.run_task.remote(task, writer, observe)
        )

    async def start_eval_session(
        self,
        *,
        run_name: str,
        eval_step: int,
        val_set_name: str | None = None,
    ) -> None:
        """Give evaluation priority and begin one frozen session."""
        async with self._routing:
            if self._eval_session_active:
                raise RuntimeError("an eval session is already active")
            self._eval_session_active = True
            self._eval_dispatch_counts = [0] * len(self._actors)
            logger.info(
                "Evaluation session requested: run={} step={} workers={}", run_name, eval_step, len(self._actors)
            )
        try:
            if not self._spec.config.trainer.overlap_eval_with_rollouts:
                async with self._routing:
                    await self._routing.wait_for(lambda: not any(self._pending))

            async def start(actor):
                await actor.start_eval_session.remote(run_name=run_name, eval_step=eval_step, val_set_name=val_set_name)

            async with asyncio.TaskGroup() as tasks:
                for actor in self._actors:
                    tasks.create_task(start(actor))
        except BaseException:
            await self.stop_eval_session()
            raise

    async def stop_eval_session(self) -> None:
        try:
            await asyncio.gather(*(actor.stop_eval_session.remote() for actor in self._actors))
        finally:
            logger.info("Evaluation worker dispatch counts: {}", self._eval_dispatch_counts)
            await self._release_eval_worker()

    async def _release_eval_worker(self) -> None:
        async with self._routing:
            self._eval_session_active = False
            self._routing.notify_all()

    async def _sample_machine_capacity(self) -> None:
        async def free_slots(actor: ActorHandle) -> int | None:
            try:
                async with asyncio.timeout(_SANDBOX_CAPACITY_INTERVAL):
                    return (await actor.response_activity.remote()).machine_free
            except (TimeoutError, ray.exceptions.RayError):
                return None

        self._machine_free = await asyncio.gather(*(free_slots(actor) for actor in self._actors))
        self._next_capacity_sample = asyncio.get_running_loop().time() + _SANDBOX_CAPACITY_INTERVAL

    async def _training_worker(self, sandbox_rows: int) -> int:
        """Choose a worker while holding the routing condition."""
        while True:
            await self._routing.wait_for(lambda: not self._eval_session_active and bool(self._actors))
            if not sandbox_rows:
                return min(range(len(self._actors)), key=self._pending.__getitem__)
            if asyncio.get_running_loop().time() >= self._next_capacity_sample:
                await self._sample_machine_capacity()
            available = [index for index, free in enumerate(self._machine_free) if free is not None and free > 0]
            if available:
                index = max(available, key=lambda worker: (self._machine_free[worker] or 0, -self._pending[worker]))
                free = self._machine_free[index]
                assert free is not None
                # Charge new groups to the snapshot while the worker starts their responses.
                self._machine_free[index] = max(0, free - sandbox_rows)
                return index
            unobserved = [index for index, free in enumerate(self._machine_free) if free is None]
            if unobserved:
                return min(unobserved, key=self._pending.__getitem__)
            # Keep the request in the pool until a worker can start it. The next snapshot
            # can observe released permits even while all running groups are still open.
            with suppress(TimeoutError):
                async with asyncio.timeout_at(self._next_capacity_sample):
                    await self._routing.wait()

    async def _observed(
        self,
        request: TaskRequestBatch,
        submit: Callable[[ActorHandle, bool], Awaitable[tuple[_Result, RolloutTimings | None]]],
    ) -> _Result:
        """Run one request on a worker, adding the waits and phases it measured to the caller's rollout observation.

        Rollout waits happen inside the worker, but the caller's observation publishes them with the call.
        """
        observation = current_rollout_observation()
        phase = _training_phase(request)
        sandbox_rows = (
            sum(row.spec.task_machine is not None for row in request.rows)
            if phase == "train" and self._has_machine_limit
            else 0
        )
        result, timings = await self._dispatch(phase, sandbox_rows, lambda actor: submit(actor, observation is not None))
        if observation is not None and timings is not None:
            observation.absorb(timings)
        return result

    async def _dispatch(
        self, phase: TrainingPhase, sandbox_rows: int, submit: Callable[[ActorHandle], Awaitable[_Result]]
    ) -> _Result:
        async with self._routing:
            if phase == "eval":
                if not self._eval_session_active:
                    raise RuntimeError("evaluation request received without an active eval session")
                index = min(range(len(self._actors)), key=self._pending.__getitem__)
                self._eval_dispatch_counts[index] += 1
            else:
                index = await self._training_worker(sandbox_rows)
            loop = asyncio.get_running_loop()
            if self._pending[index] == 0:
                self._last_progress[index] = loop.time()
            self._pending[index] += 1
        try:
            return await self._await_progress(index, submit(self._actors[index]))
        finally:
            async with self._routing:
                self._pending[index] -= 1
                if self._pending[index] == 0:
                    self._last_progress[index] = None
                self._routing.notify_all()

    async def _await_progress(self, index: int, request: Awaitable[_Result]) -> _Result:
        """Wait for one request, failing it when its worker completes nothing for the progress timeout."""
        loop = asyncio.get_running_loop()
        result = asyncio.ensure_future(request)
        try:
            while True:
                observed = self._last_progress[index]
                assert observed is not None
                deadline = asyncio.timeout_at(observed + self._resources.progress_timeout_seconds)
                try:
                    async with deadline:
                        output = await asyncio.shield(result)
                except TimeoutError as error:
                    if not deadline.expired():
                        raise
                    if self._last_progress[index] != observed:
                        # Another request on this worker completed while this one waited, so the worker is live.
                        continue
                    # Cancel the remote request too, so the runner unwinds its work instead of leaving it detached.
                    ray.cancel(request, force=False, recursive=True)
                    raise RolloutWorkerStalledError(
                        f"rollout worker {index} completed no request for {self._resources.progress_timeout_seconds:g}s"
                    ) from error
                self._last_progress[index] = loop.time()
                return output
        except asyncio.CancelledError:
            ray.cancel(request, force=False, recursive=True)
            raise
        finally:
            # An abandoned request's result would otherwise surface later as an unretrieved error.
            result.cancel()


def _training_phase(input_batch: TaskRequestBatch) -> TrainingPhase:
    metadata = input_batch.batch_metadata
    return metadata.training_phase if metadata is not None else "train"
