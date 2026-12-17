"""Rollout state of one training run and the coordinator loop that feeds its buffer."""

from __future__ import annotations

import asyncio
import collections
import dataclasses
import json
from collections.abc import Awaitable, Callable
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass
from typing import Any, TypeVar

import ray
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from ray.actor import ActorHandle
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

from marinskyrl.environment_contract import TrainingType
from rigging.telemetry.serialization import MAX_STRING_LENGTH
from skyrl_train.config.rollout_validation import (
    FAMILY_COLUMN,
    GROUPS_PER_FAMILY_KEY,
    SPARE_PROMPTS_PER_POOL,
    BatchPolicy,
    Refill,
    minimum_family_pool_sizes,
    validate_family_pools,
    validate_groups_per_family,
)
from skyrl_train.curriculum import CurriculumConfig, CurriculumOrder, SamplingKind
from skyrl_train.dataset import PromptDataset
from skyrl_train.domain_sampling import DomainWeightedOrder
from skyrl_train.dynamic_sampling import (
    DynamicSamplingType,
    GroupSelectionPolicy,
    resolve_dynamic_sampling_criteria,
)
from skyrl_train.grader_reporting import write_grader_report
from skyrl_train.group_admission import GroupAdmissionPolicy, GroupAdvantageInvariant
from skyrl_train.inference_engines.utils import get_sampling_params_for_backend
from skyrl_train.rollouts.buffer import (
    Admission,
    AdmittedRollout,
    BufferReading,
    BufferSnapshot,
    ReadyRollout,
    RolloutBuffer,
    RolloutBufferConfig,
    RowFacts,
    RolloutContentPolicy,
    RolloutGroup,
    RolloutTask,
)
from skyrl_train.rollouts.loader import PromptLoader, PromptLoaderState, PromptGroupDataset, PromptOrder, SeededPasses
from skyrl_train.rollouts.payloads import MemoryPayloads, ObjectStorePayloads, PayloadStore
from skyrl_train.rollouts.payloads import RolloutReader, PAYLOAD_IO_THREADS
from skyrl_train.rollout_observability import dispatch_wait, observe_rollout_call, record_group_disposition
from skyrl_train.rollouts.workers import RolloutWorkers
from skyrl_train.telemetry import TRAINER_ROLE, GeneratedWork, record_event, record_generated_work, record_rollout_buffer, telemetry
from skyrlrecipe.declared import MaskedRowBudget
from skyrl_train.trajectory_runners.trajectory_processing import prepare_trajectory_request
from skyrl_train.config.objective_spec import rollout_logprobs_required
from skyrl_train.utils.algorithm_registry import PolicyLossRegistry

_T = TypeVar("_T")
CANDIDATE_FIELDS = frozenset({"student_topk_indices", "behavior_topk_logprobs"})
_BUFFER_INTERVAL = 15
_buffer_read_failures = telemetry.counter("rollout_buffer_read_failures", unit="{read}")


def _report_buffer(reading: BufferReading) -> None:
    fields = asdict(reading)
    if reading.families is not None:
        encoded = json.dumps(reading.families, separators=(",", ":"))
        fields["families"] = encoded if len(encoded) <= MAX_STRING_LENGTH else None
    if fields["families"] is None:
        fields["omitted"] = "size"
    record_event("rollout_buffer_snapshot", fields, attributes={"role": TRAINER_ROLE})


@dataclass(frozen=True)
class TrainingContextState:
    """Checkpointed rollout state: the loader, including prompts to regenerate, and committed groups.

    Each ready rollout's ``payload`` holds the durable form its payload store checkpoints: the ``RolloutGroup``
    for payloads in memory, or the URI of its object under ``object_store_root``.
    The masked-row history covers completed batches. Pending work includes every commit awaiting reporting,
    including rejected groups. Checkpoints without these fields read their empty defaults.
    """

    loader: PromptLoaderState
    ready: list[ReadyRollout]
    object_store_root: str | None
    masked_row_counts: tuple[tuple[int, int], ...] = ()
    pending_generated_work: tuple[tuple[int, GeneratedWork], ...] = ()


@dataclass(frozen=True)
class RolloutBatchMetadata:
    """Ordered selected groups and metrics, without reading their trajectory payloads."""

    batch_id: int
    groups: tuple[AdmittedRollout, ...]
    metrics: dict[str, float]


def prompt_order_from_config(config: DictConfig, dataset: PromptGroupDataset) -> PromptOrder:
    """Build the loader's prompt order: seeded passes by default, or the ``data.sampling`` order."""
    sampling = config.data.sampling
    if sampling.kind is None:
        return SeededPasses(len(dataset), seed=config.trainer.seed, shuffle=config.data.shuffle)
    if config.trainer.step_wise_training:
        raise ValueError("data.sampling.kind requires one group per prompt; step_wise_training is not supported")
    if not isinstance(dataset, PromptDataset):
        raise ValueError(f"data.sampling.kind requires a prompt dataset, got {type(dataset).__name__}")
    seed = sampling.seed if sampling.seed is not None else config.trainer.seed
    batch_size = config.trainer.train_batch_size
    if SamplingKind(sampling.kind) is SamplingKind.DOMAIN_WEIGHTED:
        return DomainWeightedOrder(dataset.dataframe, sampling.domain_weights, seed=seed, window_size=batch_size)
    curriculum = CurriculumConfig.from_dict_config(sampling, group_size=config.generator.n_samples_per_prompt)
    return CurriculumOrder(dataset, curriculum, seed=seed, window_size=batch_size)


def start_rollout_buffer(config: RolloutBufferConfig) -> ActorHandle:
    """Start the rollout buffer actor on this node, beside the trainer that reads every payload through it."""
    node = NodeAffinitySchedulingStrategy(node_id=ray.get_runtime_context().get_node_id(), soft=False)
    return ray.remote(RolloutBuffer).options(num_cpus=0, scheduling_strategy=node).remote(config)


@dataclass(frozen=True)
class _GraderReportTarget:
    directory: str
    attempt_id: str


class TrainingContext:
    """The prompt loader, the rollout buffer, and the rollout tasks in flight between them.

    ``buffer`` is a ``RolloutBuffer`` actor, usually from ``start_rollout_buffer``; the context kills it on ``close``.
    ``start`` runs the coordinator loop: for every lease the buffer grants, it takes the next prompt
    from the loader and hands one task to a rollout worker, which writes the result to the buffer. A failed
    task fails training: the next ``next_batch`` or ``publish`` raises its error. With ``rollout_spans`` it
    records each rollout call, the loop's waits, and every group's disposition.

    A uid is live from dispatch until the buffer reports that its group left: trained, rejected, discarded by
    dynamic sampling, or returned for regeneration. The loader offers only uids that are not live, and a lease
    waits for one to free up rather than generate a copy the batch would reject.
    """

    def __init__(
        self,
        loader: PromptLoader,
        config: RolloutBufferConfig,
        buffer: ActorHandle,
        content_policy: RolloutContentPolicy,
        workers: RolloutWorkers,
        payloads: PayloadStore,
        *,
        sampling_params: dict,
        rollout_spans: bool,
        grader_report: _GraderReportTarget | None = None,
        masked_row_budget: MaskedRowBudget | None = None,
    ):
        self.loader = loader
        self.config = config
        self._sampling_params = sampling_params
        self._workers = workers
        self._rollout_spans = rollout_spans
        self._grader_report = grader_report
        self._masked_row_budget = masked_row_budget
        self._masked_row_counts = collections.deque(maxlen=masked_row_budget.window_steps if masked_row_budget else 0)
        self.mode = TrainingType.SYNC if config.max_staleness_steps == 0 else TrainingType.ASYNC
        self._policy_step = 0
        self._buffer = buffer
        self._payloads = payloads
        self._admission = content_policy.admission
        self._writer = payloads.writer(self._buffer, content_policy)
        self._in_flight: dict[str, RolloutTask] = {}
        self._live_uids: collections.Counter[str] = collections.Counter()
        self._uids_released = asyncio.Condition()
        self._running: set[asyncio.Task] = set()
        self._dispatcher: asyncio.Task | None = None
        self._monitor: asyncio.Task | None = None
        self._failure: asyncio.Future | None = None
        self._submission_allowed = asyncio.Event()
        self._submission_allowed.set()

    @classmethod
    def from_config(cls, config: DictConfig, dataset: PromptGroupDataset, workers: RolloutWorkers) -> TrainingContext:
        algorithm = config.trainer.algorithm
        dynamic_sampling = algorithm.dynamic_sampling
        selection = GroupSelectionPolicy(
            DynamicSamplingType(dynamic_sampling.type) if dynamic_sampling.type is not None else None,
            criteria=resolve_dynamic_sampling_criteria(
                dynamic_sampling.informative_on,
                float(dynamic_sampling.min_reward_std),
                dynamic_sampling.max_mean_reward,
            ),
        )
        batch_size = config.trainer.train_batch_size
        max_sample_batches = int(dynamic_sampling.max_sample_batches)
        groups_per_family = validate_groups_per_family(config)
        refill = Refill(config.trainer.rollout_buffer.refill)
        buffer_config = RolloutBufferConfig(
            refill=refill,
            samples_per_prompt=config.generator.n_samples_per_prompt,
            batch_size=batch_size,
            max_in_flight=config.trainer.rollout_buffer.max_in_flight,
            max_staleness_steps=config.trainer.rollout_buffer.max_staleness_steps,
            dispatch_batches=config.trainer.rollout_buffer.get("dispatch_batches"),
            batch_policy=BatchPolicy(config.trainer.rollout_buffer.batch_policy),
            dynamic_sampling=selection.sampling_type,
            max_candidate_groups=max_sample_batches * batch_size if max_sample_batches > 0 else None,
            groups_per_family=groups_per_family,
        )
        families: dict[str, str] = {}
        if groups_per_family:
            if not isinstance(dataset, PromptDataset) or FAMILY_COLUMN not in dataset.dataframe.column_names:
                raise ValueError(f"{GROUPS_PER_FAMILY_KEY} requires a {FAMILY_COLUMN} column in the training rows")
            column = dataset.dataframe.with_format(None)[FAMILY_COLUMN]
            families = {dataset.uid(index): family for index, family in enumerate(column)}
            validate_family_pools(groups_per_family, collections.Counter(families.values()), buffer_config.window)
        sampling_params = get_sampling_params_for_backend(config.generator.backend, config.generator.sampling_params)
        width = sampling_params["logprobs"]
        admission = GroupAdmissionPolicy(
            GroupAdvantageInvariant.from_config(algorithm.resolved_group_advantage),
            rollout_logprobs_required=rollout_logprobs_required(
                algorithm, loss_spec=PolicyLossRegistry.spec(algorithm.policy_loss_type)
            ),
            student_topk_width=width if width is not None and width > 0 else None,
        )
        object_store_root = config.trainer.rollout_buffer.object_store_root
        report_graders = bool(config.trainer.get("dump_grader_report", False))
        budget = config.trainer.rollout_buffer.get("masked_row_budget")
        masked_row_budget = (
            MaskedRowBudget.model_validate(OmegaConf.to_container(budget, resolve=True)) if budget is not None else None
        )
        return cls(
            PromptLoader(
                dataset,
                prompt_order_from_config(config, dataset),
                batch_size=batch_size,
                minimum_pool_size=buffer_config.max_untrained_groups + SPARE_PROMPTS_PER_POOL,
                max_stale_retries=config.trainer.rollout_buffer.max_stale_retries,
                max_unusable_groups=config.trainer.rollout_buffer.max_unusable_groups,
                families=families,
                family_minimums=minimum_family_pool_sizes(groups_per_family, buffer_config.window),
            ),
            buffer_config,
            start_rollout_buffer(buffer_config),
            RolloutContentPolicy(
                admission,
                selection,
                report_graders=report_graders,
                record_diagnostics=bool(config.trainer.rollout_spans),
            ),
            workers,
            ObjectStorePayloads(object_store_root) if object_store_root is not None else MemoryPayloads(),
            sampling_params=sampling_params,
            rollout_spans=config.trainer.rollout_spans,
            masked_row_budget=masked_row_budget,
            grader_report=(
                _GraderReportTarget(str(config.trainer.grader_report_dir), str(config.runtime.attempt_id))
                if report_graders
                else None
            ),
        )

    def start(self) -> None:
        """Start dispatching; the buffer grants no lease before the first ``publish``."""
        self._failure = asyncio.get_running_loop().create_future()
        self._dispatcher = asyncio.create_task(self._dispatch())
        if self._rollout_spans and telemetry.runtime_status().configured:
            self._monitor = asyncio.create_task(self._monitor_buffer())

    @logger.catch(reraise=True, message="Periodic buffer sampling stopped")
    async def _monitor_buffer(self) -> None:
        # A single outstanding read bounds the load if the actor stalls.
        while True:
            await asyncio.sleep(_BUFFER_INTERVAL)
            try:
                reading = await self._buffer.sample.remote()
            except ray.exceptions.RayError as error:
                _buffer_read_failures.add(1, attributes={"role": TRAINER_ROLE})
                logger.warning("Buffer sample unavailable: {}", type(error).__name__)
                continue
            if reading is not None:
                _report_buffer(reading)

    async def close(self) -> dict[str, float]:
        """Stop dispatch and return any expiry counts since the last batch."""
        tasks = [task for task in (self._dispatcher, self._monitor, *self._running) if task is not None]
        for task in tasks:
            task.cancel()
        try:
            await asyncio.gather(*tasks, return_exceptions=True)
            await self._write_grader_report()
            if self.config.groups_per_family and self.config.batch_policy is BatchPolicy.ROLLING:
                return await self._buffer.take_expiry_metrics.remote()
            return {}
        finally:
            ray.kill(self._buffer)

    async def _write_grader_report(self) -> None:
        if self._grader_report is None:
            return
        try:
            async with asyncio.timeout(10):
                summary = await self._buffer.grader_summary.remote()
        except (TimeoutError, ray.exceptions.RayError) as error:
            logger.warning("Grader summary unavailable: {}", type(error).__name__)
            return
        if summary["subsets"]:
            write_grader_report(
                self._grader_report.directory,
                self._grader_report.attempt_id,
                {"training": summary["subsets"], "training_tasks": summary["tasks"]},
            )

    async def pause_and_drain(self) -> None:
        """Stop dispatching new generation and finish already submitted groups."""
        self._submission_allowed.clear()
        if self._running:
            await self.wait(asyncio.gather(*self._running))

    def resume(self) -> None:
        self._submission_allowed.set()

    async def publish(self, policy_step: int, *, last_step: int | None = None) -> None:
        """Acknowledge the previous batch and lease rollouts at ``policy_step``, whose weights are now live."""
        await self.wait(self._buffer.publish.remote(policy_step, last_step=last_step))
        self._policy_step = policy_step

    def _training_group(self, group: RolloutGroup) -> RolloutGroup:
        # A resumed batch may mix saved candidate rows with new ordinary PPO
        # rows. Ignore unused channels before describing or concatenating them.
        batch = group.trajectory_batch
        if self._admission.student_topk_width is not None or CANDIDATE_FIELDS.isdisjoint(batch):
            return group
        batch = batch.copy()
        for field in CANDIDATE_FIELDS:
            batch.pop(field, None)
        return dataclasses.replace(group, trajectory_batch=batch)

    async def next_batch(
        self,
        *,
        stall_timeout: float,
        on_admitted: Callable[[list[RolloutGroup]], Awaitable[None]],
    ) -> tuple[list[RolloutGroup], RolloutBatchMetadata]:
        """Wait for the current step's batch and return its groups with selection and prompt-order metrics.

        Groups reach ``on_admitted`` as they are admitted, before the batch is complete. Every group judged for
        the batch, kept or discarded, then updates the loader's prompt order.

        Raises:
            GroupAdmissionStalledError: No group was admitted, or admitted payloads did not arrive, for
                ``stall_timeout`` seconds.
        """
        groups: list[RolloutGroup] = []

        async def fetch_admitted(admitted: tuple[AdmittedRollout, ...]) -> None:
            reader = RolloutReader(self._buffer, self._payloads, admitted, stall_timeout)
            fetched = await self.wait(reader.read(self._policy_step, tuple(group.index for group in admitted)))
            fetched = [self._training_group(group) for group in fetched]
            groups.extend(fetched)
            await on_admitted(fetched)

        metadata = await self.next_batch_metadata(stall_timeout=stall_timeout, on_admitted=fetch_admitted)
        return groups, metadata

    def reader(self, metadata: RolloutBatchMetadata, *, stall_timeout: float) -> RolloutReader:
        """Construct the bounded reader for an admitted batch's ordered groups."""
        return RolloutReader(self._buffer, self._payloads, metadata.groups, stall_timeout)

    async def next_batch_metadata(
        self,
        *,
        stall_timeout: float,
        on_admitted: Callable[[tuple[AdmittedRollout, ...]], Awaitable[None]] | None = None,
    ) -> RolloutBatchMetadata:
        """Wait for a selected batch without reading its trajectory payloads."""
        loop = asyncio.get_running_loop()
        groups: list[AdmittedRollout] = []
        logged_errors: set[str] = set()
        masked_rows = total_rows = 0
        deadline = loop.time() + stall_timeout
        while True:
            timeout = max(deadline - loop.time(), 0.0)
            admission = await self.wait(self._buffer.admit.remote(timeout, observe=self._monitor is not None))
            for reading in admission.readings:
                _report_buffer(reading)
            await self._release(admission)
            for policy_step, work in admission.generated:
                record_generated_work(work, policy_step, logged_errors)
                masked_rows += work.masked_rows
                total_rows += work.sample_count
            if self._rollout_spans:
                for outcome in admission.dispositions:
                    record_group_disposition(outcome, step=self._policy_step)
            record_rollout_buffer(admission.ready_count, self.config.max_untrained_groups)
            if admission.admitted:
                admitted = tuple(admission.admitted)
                groups.extend(admitted)
                if on_admitted is not None:
                    await on_admitted(admitted)
                deadline = loop.time() + stall_timeout
            if admission.selection is not None:
                if len(groups) != self.config.batch_size:
                    raise ValueError(f"selected batch has {len(groups)} groups, expected {self.config.batch_size}")
                if any(group.index != index for index, group in enumerate(groups)):
                    raise ValueError("selected batch group indices are not ordered from zero")
                self._check_masked_row_budget(masked_rows, total_rows)
                await self._write_grader_report()
                return RolloutBatchMetadata(
                    self._policy_step,
                    tuple(groups),
                    {**admission.selection.metrics, **self.loader.observe(admission.selection.judged)},
                )

    def _check_masked_row_budget(self, masked_rows: int, total_rows: int) -> None:
        if (budget := self._masked_row_budget) is None:
            return
        self._masked_row_counts.append((masked_rows, total_rows))
        if len(self._masked_row_counts) < budget.window_steps:
            return
        masked, total = map(sum, zip(*self._masked_row_counts, strict=True))
        if total and masked / total > budget.max_fraction:
            raise RuntimeError(
                f"Masked row budget exceeded at step {self._policy_step}: {masked}/{total} rows over "
                f"{budget.window_steps} steps exceeds {budget.max_fraction:.0%}"
            )

    async def state_dict(self) -> TrainingContextState:
        """Capture every dispatched group that no trained batch has consumed.

        The loader position and in-flight tasks are read together, before the buffer snapshot, so a task
        that commits meanwhile appears in the buffer and not also among the prompts to regenerate.
        """
        in_flight = dict(self._in_flight)
        loader = self.loader.state_dict()
        snapshot: BufferSnapshot = await self._buffer.snapshot.remote()
        uncommitted = [task.prompt for lease_id, task in in_flight.items() if lease_id in snapshot.leases]
        payloads = await asyncio.gather(*(self._payloads.checkpoint(rollout.payload) for rollout in snapshot.ready))
        ready = [
            # The buffer's clock does not carry across processes.
            dataclasses.replace(
                rollout,
                payload=payload,
                committed_at=None,
                verdict=dataclasses.replace(rollout.verdict, row_facts=None),
            )
            for rollout, payload in zip(snapshot.ready, payloads, strict=True)
        ]
        retries = [*loader.retries, *snapshot.retries, *uncommitted]
        return TrainingContextState(
            loader=dataclasses.replace(loader, retries=retries),
            ready=ready,
            object_store_root=self._payloads.object_store_root,
            masked_row_counts=tuple(self._masked_row_counts),
            pending_generated_work=snapshot.pending_generated_work,
        )

    async def load_state_dict(self, state: TrainingContextState, *, next_step: int) -> None:
        """Restore a checkpoint's rollout state before ``start``."""
        if self._dispatcher is not None:
            raise RuntimeError("rollout state must be restored before dispatching starts")
        # Object URIs are absolute, so a resumed run may write new payloads under a different root, but it must
        # read the checkpoint's payloads the way they were stored.
        if state.ready and (state.object_store_root is None) != (self._payloads.object_store_root is None):
            raise ValueError(
                f"the checkpoint's rollout payloads are in {state.object_store_root or 'memory'}, but this run "
                f"keeps them in {self._payloads.object_store_root or 'memory'}; set "
                "trainer.rollout_buffer.object_store_root to match"
            )
        regenerate: dict[int, dict] = {}
        ready = [
            dataclasses.replace(rollout, payload=self._payloads.restore(rollout.payload)) for rollout in state.ready
        ]
        for start in range(0, len(ready), PAYLOAD_IO_THREADS):
            indices = [
                index
                for index in range(start, min(start + PAYLOAD_IO_THREADS, len(ready)))
                if ready[index].verdict.trainable
            ]
            groups = await self._payloads.fetch([ready[index].payload for index in indices])
            for index, group in zip(indices, groups, strict=True):
                # Enabling candidate capture or changing K can invalidate a saved group.
                # Regenerate only those prompts with the current sampling settings.
                if self._admission.student_topk_width is not None and not self._admission.evaluate(group).accepted:
                    regenerate[index] = group.prompt
                    continue
                facts = RowFacts.from_batch(self._training_group(group).trajectory_batch)
                verdict = dataclasses.replace(ready[index].verdict, row_facts=facts)
                ready[index] = dataclasses.replace(ready[index], verdict=verdict)
        ready = [group for index, group in enumerate(ready) if index not in regenerate]
        retries = [*regenerate.values(), *state.loader.retries]
        self.loader.load_state_dict(dataclasses.replace(state.loader, retries=retries))
        await self._buffer.restore.remote(
            BufferSnapshot(
                ready=ready, retries=[], leases=frozenset(), pending_generated_work=state.pending_generated_work
            ),
            next_step=next_step,
        )
        self._masked_row_counts.extend(state.masked_row_counts)
        self._live_uids.update(rollout.verdict.uid for rollout in ready)
        logger.info(
            "Restored rollout state: {} committed groups and {} prompts to regenerate",
            len(ready),
            len(retries),
        )

    async def _dispatch(self) -> None:
        try:
            while True:
                await self._submission_allowed.wait()
                with self._wait("slot"):
                    lease = await self._buffer.acquire_lease.remote()
                with self._wait("prompt"):
                    async with self._uids_released:
                        prompt = await self._uids_released.wait_for(
                            lambda: self.loader.next_prompt(self._live_uids, lease.family)
                        )
                        self._live_uids[prompt["uid"]] += 1
                # A lease or prompt wait may span an evaluation boundary. Keep the
                # single acquired lease, but do not submit its generation yet.
                await self._submission_allowed.wait()
                request, _ = prepare_trajectory_request(
                    [prompt], self.config.samples_per_prompt, self._sampling_params, "train", lease.policy_step
                )
                task = RolloutTask(lease, prompt, request)
                self._in_flight[lease.lease_id] = task
                running = asyncio.create_task(self._run(task))
                self._running.add(running)
                running.add_done_callback(self._running.discard)
        except Exception as error:
            self._fail(error)

    async def _release(self, admission: Admission) -> None:
        """Free the uids of groups that left the buffer, queue prompts to regenerate, and wake dispatch."""
        if not admission.dispositions and not admission.retries:
            return
        async with self._uids_released:
            self._live_uids -= collections.Counter(outcome.uid for outcome in admission.dispositions)
            for outcome in admission.dispositions:
                self.loader.record_disposition(outcome.uid, outcome.disposition)
            for prompt in admission.retries:
                self.loader.retry(prompt)
            self._uids_released.notify_all()

    def _wait(self, name: str) -> AbstractContextManager[None]:
        return dispatch_wait(name, step=self._policy_step, mode=self.mode, enabled=self._rollout_spans)

    async def _run(self, task: RolloutTask) -> None:
        try:
            with observe_rollout_call(
                step=task.lease.policy_step, mode=self.mode, enabled=self._rollout_spans
            ) as observation:
                response_tokens = await self._workers.run_task(task, self._writer)
                if observation is not None:
                    observation.response_tokens = response_tokens
        except Exception as error:
            self._fail(error)
        finally:
            del self._in_flight[task.lease.lease_id]

    def _fail(self, error: Exception) -> None:
        logger.opt(exception=error).error("Rollout dispatch failed; training will stop")
        assert self._failure is not None
        if not self._failure.done():
            self._failure.set_exception(error)

    async def wait(self, awaitable: Awaitable[_T]) -> _T:
        """Await ``awaitable`` unless a rollout task fails first, then raise that failure."""
        assert self._failure is not None, "start the training context before reading from it"
        work: asyncio.Future[Any] = asyncio.ensure_future(awaitable)
        await asyncio.wait({work, self._failure}, return_when=asyncio.FIRST_COMPLETED)
        if work.done():
            return work.result()
        work.cancel()
        return self._failure.result()
