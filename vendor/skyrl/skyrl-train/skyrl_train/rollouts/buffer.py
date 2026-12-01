"""Rollout buffer: leases generation capacity to rollout workers and selects training batches.

A rollout worker writes each completed prompt group through a ``RolloutWriter``. The writer checks the
group's content where the payload already is, stores the payload in the run's payload store
(``skyrl_train.rollouts.payloads``), and commits a small verdict together with a reference to the payload, so
the buffer, a Ray actor, selects batches without reading payloads. The trainer fetches only the payloads it
trains on.
"""

from __future__ import annotations

import asyncio
import collections
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol

from skyrl_train.config.rollout_validation import FAMILY_COLUMN, GROUPS_PER_FAMILY_KEY, BatchPolicy, FullBatchFill
from skyrl_train.dynamic_sampling import DynamicSamplingType, GroupSelectionPolicy, GroupSelectionResult
from skyrl_train.group_admission import (
    AdmissionRejection,
    GroupAdmissionPolicy,
    GroupAdmissionStalledError,
    TrainingGroupInvariantError,
)
from skyrl_train.rollout_diagnostics import (
    CONSUMED_DISPOSITION,
    GroupDisposition,
    TrajectorySummary,
    prompt_data_source,
    summarize_trajectories,
)
from skyrl_train.rollout_observability import rollout_wait
from skyrl_train.rollouts.loader import JudgedGroup
from skyrl_train.telemetry import GeneratedWork, record_event
from skyrl_train.trajectory_runners.trajectory_processing import get_outcome_rewards, get_trajectory_passes
from skyrl_train.trajectory_runners.trajectory_reward_shaping import NormalizedReward
from skyrl_train.trajectory_runners.types import TrajectoryBatch, TrajectoryRequestBatch
from math import fsum
import numpy as np
from loguru import logger
from skyrl_gym.verification import VerificationStatus
from skyrl_train.inference_engines.base import UNSTAMPED_POLICY_STEP
from skyrl_train.trajectory_runners.trajectory_processing import (
    graded_row_indices,
    normalized_verifier_scores,
    rollout_successes,
)
from skyrl_train.trajectory_runners.types import BatchFields, RewardShapingComponents


@dataclass(frozen=True)
class RolloutBufferConfig:
    """Batch shape, generation concurrency, and selection rules of one training run.

    ``max_in_flight`` caps concurrent rollouts and ``max_candidate_groups`` bounds the dynamic-sampling candidates
    one batch may inspect; None leaves either unbounded.
    """

    batch_size: int
    max_in_flight: int | None
    max_staleness_steps: int
    batch_policy: BatchPolicy
    dynamic_sampling: DynamicSamplingType | None
    max_candidate_groups: int | None
    consumed_route_quotas: dict[str, int] = field(default_factory=dict)
    groups_per_family: dict[str, int] = field(default_factory=dict)
    full_batch_fill: FullBatchFill | None = None

    def __post_init__(self) -> None:
        if self.full_batch_fill is not None and (
            self.batch_policy is not BatchPolicy.FULL_BATCH or self.dynamic_sampling is not None
        ):
            raise ValueError("Bounded batch fill requires full_batch without dynamic sampling")
        if self.consumed_route_quotas:
            if sum(self.consumed_route_quotas.values()) != self.batch_size or any(value < 1 for value in self.consumed_route_quotas.values()):
                raise ValueError("Consumed route quotas must be positive and sum to batch_size")
        if self.batch_size < 1:
            raise ValueError(f"rollout batch size must be positive, got {self.batch_size}")
        if self.max_in_flight is not None and self.max_in_flight < 1:
            raise ValueError(f"max in-flight rollouts must be positive, got {self.max_in_flight}")
        if self.max_staleness_steps < 0:
            raise ValueError(f"max_staleness_steps must be non-negative, got {self.max_staleness_steps}")

    @property
    def max_untrained_groups(self) -> int:
        """Groups leased, committed, or batched that the next ``max_staleness_steps + 1`` steps can train on."""
        return (self.max_staleness_steps + 1) * self.batch_size

    @property
    def max_concurrent_rollouts(self) -> int:
        """The most groups that can generate at once."""
        if self.max_in_flight is None:
            return self.max_untrained_groups
        return min(self.max_in_flight, self.max_untrained_groups)


@dataclass(frozen=True)
class RolloutLease:
    """Permission to generate one prompt group for batch ``batch_id`` with the policy published at ``policy_step``.

    A batch id is the training step expected to train the group; the batch policy decides whether it must.
    """

    lease_id: str
    policy_step: int
    batch_id: int
    route: str | None = None
    family: str | None = None
    stratum: RolloutStratum | None = None


@dataclass(frozen=True)
class RolloutStratum:
    """A sampled curriculum slot; replacements must keep all three labels."""

    source: str
    route: str | None
    family: str | None

    @classmethod
    def from_prompt(cls, prompt: dict) -> RolloutStratum:
        source = prompt["input"].metadata.data_source
        if not source:
            raise ValueError("Bounded batch fill requires source provenance on every prompt")
        return cls(source, prompt.get("group_route"), prompt.get(FAMILY_COLUMN))


class BatchFillDeadlineExceeded(GroupAdmissionStalledError):
    """A full curriculum-preserving batch was unavailable by its absolute deadline."""


@dataclass(frozen=True)
class RolloutTask:
    """One prompt group to generate under a buffer lease."""

    lease: RolloutLease
    prompt: dict
    request: TrajectoryRequestBatch


@dataclass
class RolloutGroup:
    """One prompt's samples, generated under one lease."""

    trajectory_batch: TrajectoryBatch
    uid: str
    policy_step: int
    prompt: dict


@dataclass(frozen=True)
class GroupRewards:
    """Per-sample rewards of one group: each sample's optimization reward total and its outcome reward.

    ``passed`` is whether any sample succeeded, by its verifier's verdict when it has one.
    """

    optimization: tuple[float, ...]
    outcome: tuple[float, ...]
    passed: bool

    @classmethod
    def from_batch(cls, batch: TrajectoryBatch) -> GroupRewards:
        return cls(
            optimization=tuple(NormalizedReward.from_output(reward).total for reward in batch["rewards"]),
            outcome=tuple(get_outcome_rewards(batch)),
            passed=any(get_trajectory_passes(batch)),
        )


@dataclass(frozen=True)
class RowFacts:
    """Per-row summaries for batch assembly and metrics.

    Separate reward totals and mask counts retain their consumers' original
    reduction arithmetic so driver metrics preserve their exact values.
    """

    stamped_loss_tokens: tuple[int, ...]
    spanning_policy_steps: tuple[bool, ...]
    prompt_len: np.ndarray
    response_len: np.ndarray
    loss_tokens: np.ndarray
    is_last_step: np.ndarray
    exclude_from_baseline: np.ndarray
    fields: BatchFields
    rewards: GroupRewards
    loop_credit: bool
    shaping_components: tuple[RewardShapingComponents, ...] | None
    shaping_response_tokens: tuple[int, ...]
    loop_incidence: tuple[bool, ...]
    loop_family_hits: tuple[bool, ...]
    reasoning_span_violations: tuple[int, ...]
    reasoning_span_token_penalties: tuple[float, ...]
    reward_sign_totals: tuple[float, ...]
    metric_totals: tuple[float | np.floating, ...]
    compensated_metric_totals: tuple[float, ...]
    passes: tuple[bool, ...]
    rollout_passes: tuple[bool, ...]
    scalar_values: tuple[float | None, ...]
    verifier_present: tuple[bool, ...]
    verifier_task_pass: tuple[bool | None, ...]
    graded: tuple[bool, ...]
    verifier_scores: tuple[float | None, ...] | None
    verifier_agents: tuple[str | None, ...] | None
    data_sources: tuple[str | None, ...] | None
    env_metrics: tuple[dict, ...] | None
    env_classes: tuple[str, ...] | None
    group_metrics: dict[str, float]
    stop_reasons: tuple[str | None, ...] | None
    unshaped_outcomes: tuple[float, ...] | None

    @classmethod
    def from_batch(cls, batch: TrajectoryBatch) -> RowFacts:
        """Capture finalized row scalars without retaining token arrays or verifier records."""
        responses = batch["response_ids"]
        count = len(responses)
        rewards = GroupRewards.from_batch(batch)
        results = batch.get("verification_results")
        reward_sign_totals = tuple(float(np.sum(reward)) for reward in batch["rewards"])
        scores = normalized_verifier_scores(batch)
        graded = frozenset(graded_row_indices(batch))
        policy_steps = batch.get("rollout_policy_steps")
        masks = [np.asarray(mask) for mask in batch["loss_masks"]]
        stamped_steps = (
            [
                np.asarray(steps)[(np.asarray(steps) != UNSTAMPED_POLICY_STEP) & (mask > 0)]
                for steps, mask in zip(policy_steps, masks, strict=True)
            ]
            if policy_steps is not None
            else [np.empty(0, dtype=np.int32) for _ in responses]
        )
        return cls(
            stamped_loss_tokens=tuple(len(steps) for steps in stamped_steps),
            spanning_policy_steps=tuple(bool(steps.size and steps.min() != steps.max()) for steps in stamped_steps),
            prompt_len=np.asarray([len(row) for row in batch["prompt_token_ids"]], dtype=np.int64),
            response_len=np.asarray([len(row) for row in batch["response_ids"]], dtype=np.int64),
            loss_tokens=np.asarray([mask.sum() for mask in masks], dtype=np.int64),
            is_last_step=np.asarray(batch.get("is_last_step") or [True] * count, dtype=bool),
            exclude_from_baseline=np.asarray(
                batch.get("exclude_from_baseline") or [False] * len(batch["response_ids"]), dtype=bool
            ),
            fields=BatchFields.from_batch(batch),
            rewards=rewards,
            loop_credit=any(np.count_nonzero(row) for row in batch.get("loop_advantages") or ()),
            shaping_components=tuple(dict(values) for values in batch["reward_shaping_components"])
            if batch.get("reward_shaping_components") is not None
            else None,
            shaping_response_tokens=tuple(int(np.count_nonzero(mask)) for mask in masks),
            loop_incidence=tuple(bool(spans) for spans in batch.get("reward_shaping_loop_spans") or [[]] * count),
            loop_family_hits=tuple(
                bool(hit) for hit in batch.get("reward_shaping_loop_family_hits") or [False] * count
            ),
            reasoning_span_violations=tuple(batch.get("reasoning_span_violations") or [0] * count),
            reasoning_span_token_penalties=tuple(batch.get("reasoning_span_token_penalties") or [0.0] * count),
            reward_sign_totals=reward_sign_totals,
            metric_totals=tuple(
                sum(reward) if isinstance(reward, list) else float(reward) for reward in batch["rewards"]
            ),
            compensated_metric_totals=tuple(
                (fsum(reward) if isinstance(reward, list) else float(reward)) if index in graded else 0.0
                for index, reward in enumerate(batch["rewards"])
            ),
            passes=tuple(get_trajectory_passes(batch)),
            rollout_passes=tuple(rollout_successes(batch["rewards"], results)),
            scalar_values=tuple(None if isinstance(reward, list) else float(reward) for reward in batch["rewards"]),
            verifier_present=tuple(result is not None for result in results)
            if results is not None
            else (False,) * count,
            verifier_task_pass=tuple(
                None if result is None else result.passed if result.status is VerificationStatus.VERIFIED else False
                for result in results
            )
            if results is not None
            else (None,) * count,
            graded=tuple(index in graded for index in range(count)),
            verifier_scores=tuple(scores) if scores is not None else None,
            verifier_agents=tuple(
                agent if result is not None and isinstance(agent := result.diagnostics.get("agent"), str) else None
                for result in results
            )
            if results is not None
            else None,
            data_sources=tuple(batch["data_sources"]) if batch.get("data_sources") is not None else None,
            env_metrics=tuple(batch["env_metrics"]) if "env_metrics" in batch else None,
            env_classes=tuple(batch["env_classes"]) if "env_classes" in batch else None,
            group_metrics=dict(batch.get("rollout_metrics") or {}),
            stop_reasons=tuple(batch["stop_reasons"]) if batch.get("stop_reasons") is not None else None,
            unshaped_outcomes=tuple(float(value) for value in batch["unshaped_rewards"])
            if batch.get("unshaped_rewards") is not None
            else None,
        )


@dataclass(frozen=True)
class RolloutVerdict:
    """What the buffer needs to know about a group's content to select it.

    ``selection`` and ``rewards`` are None when a content rejection already excludes the group.
    """

    uid: str
    rejections: tuple[AdmissionRejection, ...]
    selection: GroupSelectionResult | None
    rewards: GroupRewards | None
    work: GeneratedWork
    row_facts: RowFacts | None = None
    masked_reasons: tuple[tuple[str, int], ...] = ()
    trajectory_summaries: tuple[TrajectorySummary, ...] = ()

    @property
    def trainable(self) -> bool:
        return not self.rejections and self.selection is GroupSelectionResult.KEEP


@dataclass(frozen=True)
class RolloutContentPolicy:
    """Content checks that do not depend on when a group is read."""

    admission: GroupAdmissionPolicy
    selection: GroupSelectionPolicy
    record_diagnostics: bool = False

    def verdict(self, group: RolloutGroup) -> RolloutVerdict:
        """Judge one group, raising when it violates the run's structural contract."""
        decision = self.admission.evaluate(group)
        if decision.fatal:
            raise TrainingGroupInvariantError.from_generated_group(
                uid=group.uid, group=group, decision=decision, invariant=self.admission.invariant
            )
        batch = group.trajectory_batch
        work = GeneratedWork.from_batch(batch["response_ids"], batch.get("is_last_step"))
        summaries = (
            summarize_trajectories(batch, uid=group.uid, source=prompt_data_source(group.prompt))
            if self.record_diagnostics
            else ()
        )
        masked_reasons = tuple(
            sorted(
                collections.Counter(
                    summary.exception_type or "no_loss_tokens" for summary in summaries if not summary.has_loss_tokens
                ).items()
            )
        )
        if not decision.accepted:
            return RolloutVerdict(
                group.uid,
                decision.rejections,
                None,
                None,
                work,
                masked_reasons=masked_reasons,
                trajectory_summaries=summaries,
            )
        facts = RowFacts.from_batch(batch)
        return RolloutVerdict(
            group.uid,
            (),
            self.selection.evaluate(group),
            facts.rewards,
            work,
            facts,
            masked_reasons,
            summaries,
        )


class RolloutWriter(Protocol):
    async def write_rollout(self, lease: RolloutLease, group: RolloutGroup) -> None: ...


async def write_trajectory_batch(task: RolloutTask, writer: RolloutWriter, batch: TrajectoryBatch) -> int:
    """Write a completed batch under its prompt group's lease."""
    with rollout_wait("enqueue"):
        await writer.write_rollout(
            task.lease, RolloutGroup(batch, task.prompt["uid"], task.lease.policy_step, task.prompt)
        )
    return sum(len(response) for response in batch["response_ids"])


@dataclass(frozen=True)
class PayloadReference:
    """Nest one reference so Ray passes an ObjectRef to ``commit`` without resolving it."""

    value: object | None


@dataclass
class ReadyRollout:
    """A committed group that no batch has taken yet.

    ``payload`` holds one reference to the ``RolloutGroup``; it is None when the verdict
    excludes the group.
    ``committed_at`` is the buffer process's monotonic time at commit, and None for a group restored from a
    checkpoint.
    """

    lease_id: str
    policy_step: int
    batch_id: int
    prompt: dict
    verdict: RolloutVerdict
    payload: object | None
    committed_at: float | None


@dataclass(frozen=True)
class BufferSnapshot:
    """Committed groups, prompts awaiting regeneration, and leases not yet committed, for a checkpoint."""

    ready: list[ReadyRollout]
    retries: list[dict]
    leases: frozenset[str]
    replacement_slots: dict[int, list[RolloutStratum]] = field(default_factory=dict)
    batch_policy: BatchPolicy = BatchPolicy.FULL_BATCH


@dataclass(frozen=True)
class BatchSelection:
    """How a completed batch was selected: its metrics and every group judged for it, kept or discarded."""

    metrics: dict[str, float]
    judged: list[JudgedGroup]


@dataclass(frozen=True)
class AdmittedRollout:
    """One selected group's stable batch index, identity, and size."""

    index: int
    uid: str
    policy_step: int
    sample_count: int
    response_tokens: int
    row_facts: RowFacts | None = None


@dataclass(frozen=True)
class Admission:
    """Progress toward the current batch since the previous ``admit`` call.

    ``dispositions`` holds every committed group that left the buffer, so its uid may be generated again.
    ``selection`` is set only on the call that completes the batch.
    """

    batch_id: int
    admitted: list[AdmittedRollout]
    retries: list[dict]
    generated: list[tuple[int, GeneratedWork]]
    dispositions: list[GroupDisposition]
    ready_count: int
    selection: BatchSelection | None


@dataclass
class _SelectionStats:
    """Admission and dynamic-sampling outcomes since the previous batch."""

    inspected: int = 0
    rejections: collections.Counter[AdmissionRejection] = field(default_factory=collections.Counter)
    candidates: int = 0
    candidate_samples: int = 0
    samples_per_group: int | None = None
    optimization_reward_sum: float = 0.0
    outcome_reward_sum: float = 0.0
    passed: int = 0
    dynamic_discarded: int = 0
    judged: list[JudgedGroup] = field(default_factory=list)

    def reject(self, rejection: AdmissionRejection) -> None:
        self.inspected += 1
        self.rejections[rejection] += 1

    def observe_candidate(self, rewards: GroupRewards) -> None:
        sample_count = len(rewards.optimization)
        if self.samples_per_group is None:
            self.samples_per_group = sample_count
        elif self.samples_per_group != sample_count:
            raise ValueError(
                "dynamic sampling candidates must have a consistent physical group size: "
                f"got {self.samples_per_group} and {sample_count}"
            )
        self.candidates += 1
        self.candidate_samples += sample_count
        self.optimization_reward_sum += sum(rewards.optimization)
        self.outcome_reward_sum += sum(rewards.outcome)
        self.passed += int(rewards.passed)

    def metrics(self, dynamic_sampling: DynamicSamplingType | None) -> dict[str, float]:
        rejected = sum(self.rejections.values())
        metrics = {
            "async/rejected_count": rejected,
            "async/rejected_rate": rejected / self.inspected,
            **{f"async/rejected_count/{reason.value}": self.rejections[reason] for reason in AdmissionRejection},
        }
        if dynamic_sampling is DynamicSamplingType.FILTER:
            metrics.update(
                {
                    "async/dynamic_sampling/candidate_count": self.candidates,
                    "async/dynamic_sampling/discarded_count": self.dynamic_discarded,
                    "async/dynamic_sampling/discarded_rate": self.dynamic_discarded / self.candidates,
                    "async/dynamic_sampling/candidate_trajectory_count": self.candidate_samples,
                    "async/dynamic_sampling/candidate_optimization_reward_mean": (
                        self.optimization_reward_sum / self.candidate_samples
                    ),
                    "async/dynamic_sampling/candidate_outcome_reward_mean": (
                        self.outcome_reward_sum / self.candidate_samples
                    ),
                    f"async/dynamic_sampling/candidate_pass_at_{self.samples_per_group}": self.passed / self.candidates,
                }
            )
        return metrics


class AsyncRolloutPolicy(Protocol):
    """Which batch a rollout generates for, and which batch it trains in once committed.

    Batch ids are training steps: after ``publish(step)`` the trainer assembles batch ``step``.
    """

    def lease_batch(self, step: int, occupancy: collections.Counter[int]) -> int | None:
        """The batch a lease granted now generates for, or None when generation may not run further ahead.

        ``occupancy`` counts the leased, committed, and admitted groups of each batch id, including the batch the
        trainer has taken until the next publish.
        """
        ...

    def train_batch(self, rollout: ReadyRollout, open_batch: int, admitted: Mapping[int, Sequence[ReadyRollout]]) -> int | None:
        """The batch a committed group joins, or None when it is too stale to join any.

        ``open_batch`` is the earliest batch still taking groups and ``admitted`` holds each batch's selected groups.
        """
        ...


@dataclass(frozen=True)
class FullBatchRolloutPolicy:
    """Train each batch on exactly the groups leased for it.

    Generation for the next ``max_staleness_steps`` batches runs while a batch completes, but a batch waits for its
    slowest group, and groups leased for later batches never join it. A lease opens only within the staleness window
    of its batch, so no group is ever too stale, and neither whether nor when a group trains depends on how long it
    took to generate.
    """

    config: RolloutBufferConfig

    def lease_batch(self, step: int, occupancy: collections.Counter[int]) -> int | None:
        for batch_id in range(step, step + self.config.max_staleness_steps + 1):
            if occupancy[batch_id] < self.config.batch_size:
                return batch_id
        return None

    def train_batch(self, rollout: ReadyRollout, open_batch: int, admitted: Mapping[int, Sequence[ReadyRollout]]) -> int | None:
        if rollout.batch_id < open_batch:
            # Only a checkpoint written under the rolling policy holds such a group.
            raise ValueError(
                f"group {rollout.verdict.uid} was generated for batch {rollout.batch_id}, but batch {open_batch} is "
                f"the earliest still open; resume a {BatchPolicy.ROLLING} checkpoint with that batch policy"
            )
        return rollout.batch_id


@dataclass(frozen=True)
class RollingBatchPolicy:
    """Train groups in the order they commit.

    A batch takes the first groups to commit, within each route when consumed quotas are configured. Every route
    still needs enough completed groups to fill its quota, but no particular lease owns a batch slot. Groups
    that generate quickly therefore train sooner and at lower staleness than slow ones, and a group that would train
    more than ``max_staleness_steps`` after its lease's policy step is discarded and its prompt returned to the prompt
    loader, which regenerates it up to ``max_stale_retries`` times in a row. A prompt whose rollouts outlast that
    window never trains, and for others the regenerated groups that do train are the ones that happened to finish
    quickly.
    """

    config: RolloutBufferConfig

    def lease_batch(self, step: int, occupancy: collections.Counter[int]) -> int | None:
        untrained = sum(occupancy.values())
        if untrained >= self.config.max_untrained_groups:
            return None
        # The batch the group joins if groups commit in lease order.
        return step + untrained // self.config.batch_size

    def train_batch(self, rollout: ReadyRollout, open_batch: int, admitted: Mapping[int, Sequence[ReadyRollout]]) -> int | None:
        batch_id = open_batch
        quotas = self.config.consumed_route_quotas
        route = rollout.prompt.get("group_route")
        capacity = quotas[route] if quotas else self.config.batch_size
        while True:
            batch = admitted.get(batch_id, ())
            occupied = sum(group.prompt.get("group_route") == route for group in batch) if quotas else len(batch)
            if occupied < capacity:
                break
            batch_id += 1
        if batch_id - rollout.policy_step > self.config.max_staleness_steps:
            return None
        return batch_id


def async_rollout_policy(config: RolloutBufferConfig) -> AsyncRolloutPolicy:
    if config.batch_policy is BatchPolicy.FULL_BATCH:
        return FullBatchRolloutPolicy(config)
    return RollingBatchPolicy(config)


class RolloutBuffer:
    """Lease accounting, committed groups, and batch selection for one training run.

    The trainer publishes each policy step after syncing its weights to inference. Leases open only after
    the first publish. Besides any ``max_in_flight`` cap, leases are bounded so that groups not yet trained (leased,
    committed, or in the current batch) never exceed ``max_staleness_steps + 1`` batches: a group leased now
    can only be trained within that many steps, so generating more would only produce stale work.

    Every commit is assigned to a batch by the batch policy and judged against it immediately: a group too stale for
    any batch returns its prompt for regeneration, a content rejection or duplicate UID is dropped, and dynamic
    sampling decides the rest. Groups admitted to a later batch wait for its step.
    """

    def __init__(self, config: RolloutBufferConfig, *, clock: Callable[[], float] = time.monotonic):
        self.config = config
        self._clock = clock
        self._fill_started: float | None = None
        self._replacement_slots: collections.defaultdict[int, list[RolloutStratum]] = collections.defaultdict(list)
        self._policy = async_rollout_policy(config)
        self._policy_step = 0
        self._route_order = collections.deque(config.consumed_route_quotas)
        self._family_order = collections.deque(config.groups_per_family)
        self._leases: dict[str, RolloutLease] = {}
        self._leasing_paused = False
        self._aborted_leases: set[str] = set()
        # Committed groups not yet assigned to a batch; only groups restored before the first publish wait here.
        self._ready: list[ReadyRollout] = []
        self._admitted: collections.defaultdict[int, list[ReadyRollout]] = collections.defaultdict(list)
        self._unreported: list[ReadyRollout] = []
        self._batch_taken = False
        self._retries: list[dict] = []
        self._generated: list[tuple[int, GeneratedWork]] = []
        self._dispositions: list[GroupDisposition] = []
        self._stats: collections.defaultdict[int, _SelectionStats] = collections.defaultdict(_SelectionStats)
        self._changed = asyncio.Condition()
        self._logged_admission_gate: str | None = None

    def _lease_batch(self) -> int | None:
        if self._leasing_paused:
            return None
        if self._policy_step == 0:
            return None
        if self.config.max_in_flight is not None and len(self._leases) >= self.config.max_in_flight:
            return None
        occupancy = collections.Counter(lease.batch_id for lease in self._leases.values())
        occupancy.update(rollout.batch_id for rollout in self._ready)
        occupancy.update({batch_id: len(groups) for batch_id, groups in self._admitted.items()})
        return self._policy.lease_batch(self._policy_step, occupancy)

    async def acquire_lease(self) -> RolloutLease:
        """Wait for generation capacity and lease it at the current policy step."""
        async with self._changed:
            await self._changed.wait_for(self._lease_available)
            batch_id = self._lease_batch()
            assert batch_id is not None
            if self._replacement_slots[batch_id]:
                stratum = self._replacement_slots[batch_id].pop(0)
                lease = RolloutLease(uuid.uuid4().hex, self._policy_step, batch_id, stratum.route, stratum.family, stratum)
                self._leases[lease.lease_id] = lease
                return lease
            route = None
            if self.config.consumed_route_quotas:
                rolling = self.config.batch_policy is BatchPolicy.ROLLING
                occupied = collections.Counter(
                    lease.route for lease in self._leases.values() if rolling or lease.batch_id == batch_id
                )
                occupied.update(
                    rollout.prompt["group_route"] for rollout in self._ready if rolling or rollout.batch_id == batch_id
                )
                occupied.update(
                    rollout.prompt["group_route"] for step, groups in self._admitted.items()
                    if rolling or step == batch_id for rollout in groups
                )
                windows = self.config.max_staleness_steps + 1 if rolling else 1
                # Rotate even when a route repeatedly fails, so it cannot monopolize leases.
                route = next(
                    (name for name in self._route_order if occupied[name] < windows * self.config.consumed_route_quotas[name]),
                    None,
                )
                if route is None:
                    raise RuntimeError("No route slot remains in an unfilled batch")
                while self._route_order[0] != route:
                    self._route_order.rotate(-1)
                self._route_order.rotate(-1)
            family = self._lease_family(batch_id) if self.config.groups_per_family else None
            lease = RolloutLease(uuid.uuid4().hex, self._policy_step, batch_id, route, family)
            self._leases[lease.lease_id] = lease
            return lease

    def _lease_available(self) -> bool:
        batch_id = self._lease_batch()
        gate = None
        if batch_id is None:
            if self._policy_step == 0:
                gate = "policy_not_published"
            elif self.config.max_in_flight is not None and len(self._leases) >= self.config.max_in_flight:
                gate = "max_in_flight"
            else:
                gate = "batch_lookahead"
        if gate != self._logged_admission_gate:
            logger.bind(admission_gate=gate, policy_step=self._policy_step, leased_groups=len(self._leases)).info(
                "rollout_admission_gate gate={} policy_step={} leased_groups={}",
                gate,
                self._policy_step,
                len(self._leases),
            )
            self._logged_admission_gate = gate
        return batch_id is not None

    def _lease_family(self, batch_id: int) -> str:
        occupied = collections.Counter(
            lease.family for lease in self._leases.values() if lease.batch_id == batch_id and lease.family is not None
        )
        occupied.update(group.prompt[FAMILY_COLUMN] for group in self._ready if group.batch_id == batch_id)
        occupied.update(group.prompt[FAMILY_COLUMN] for group in self._admitted[batch_id])
        for _ in range(len(self._family_order)):
            family = self._family_order[0]
            self._family_order.rotate(-1)
            if occupied[family] < self.config.groups_per_family[family]:
                return family
        raise RuntimeError(f"No group slot remains for this family in rollout batch {batch_id}")

    async def commit(self, lease_id: str, prompt: dict, verdict: RolloutVerdict, payload: PayloadReference) -> None:
        """Record a written group and release its lease."""
        async with self._changed:
            if lease_id in self._aborted_leases:
                return
            lease = self._leases[lease_id]
            if self.config.full_batch_fill is not None and RolloutStratum.from_prompt(prompt) != lease.stratum:
                raise ValueError("Committed prompt does not match its curriculum stratum")
            if lease.route is not None and prompt.get("group_route") != lease.route:
                raise ValueError("Committed prompt does not match its consumed-route lease")
            if lease.family is not None and prompt.get(FAMILY_COLUMN) != lease.family:
                raise ValueError("Committed prompt family does not match its rollout lease")
            del self._leases[lease_id]
            self._generated.append((lease.policy_step, verdict.work))
            self._ready.append(
                ReadyRollout(
                    lease_id, lease.policy_step, lease.batch_id, prompt, verdict, payload.value, time.monotonic()
                )
            )
            self._select()
            self._changed.notify_all()

    async def bind_prompt(self, lease_id: str, prompt: dict) -> RolloutLease | None:
        """Pin the source drawn for a slot before generation can become a straggler."""
        async with self._changed:
            if lease_id in self._aborted_leases:
                return None
            lease = self._leases[lease_id]
            stratum = RolloutStratum.from_prompt(prompt)
            if lease.stratum is not None and lease.stratum != stratum:
                raise ValueError("Replacement prompt does not match its curriculum stratum")
            if lease.route != stratum.route or lease.family != stratum.family:
                raise ValueError("Bound prompt does not match its route/family lease")
            lease = replace(lease, stratum=stratum)
            self._leases[lease_id] = lease
            self._exchange_stragglers()
            self._changed.notify_all()
            return self._leases[lease_id]

    async def abort_leases(self) -> tuple[str, ...]:
        """Revoke all uncommitted leases and reject their late results until cleanup finishes."""
        async with self._changed:
            self._leasing_paused = True
            leases = tuple(self._leases)
            if self.config.full_batch_fill is not None:
                for lease in self._leases.values():
                    if lease.stratum is not None:
                        self._replacement_slots[lease.batch_id].append(lease.stratum)
            self._aborted_leases.update(leases)
            self._leases.clear()
            self._changed.notify_all()
            return leases

    async def resume_leasing(self) -> None:
        async with self._changed:
            self._leasing_paused = False
            self._changed.notify_all()

    async def publish(self, policy_step: int) -> None:
        """Acknowledge the taken batch, if any, and lease at the newly synced policy step."""
        async with self._changed:
            if policy_step <= self._policy_step:
                raise ValueError(f"policy step must advance past {self._policy_step}, got {policy_step}")
            if self._policy_step and not self._batch_taken:
                raise RuntimeError("cannot publish a new policy step before taking the current batch")
            self._admitted.pop(self._policy_step, None)
            self._replacement_slots.pop(self._policy_step, None)
            self._policy_step = policy_step
            self._fill_started = None
            self._unreported = list(self._admitted[policy_step])
            self._batch_taken = False
            self._select()
            self._changed.notify_all()

    def payload_refs(self, batch_id: int, indices: Sequence[int]) -> list[object]:
        """Resolve selected group indices while their batch is the current training step."""
        if batch_id != self._policy_step:
            raise ValueError(f"batch {batch_id} is no longer available; current batch is {self._policy_step}")
        batch = self._admitted[batch_id]
        if any(index < 0 or index >= len(batch) for index in indices):
            raise IndexError(f"group index outside batch {batch_id} with {len(batch)} admitted groups")
        refs: list[object] = []
        for index in indices:
            ref = batch[index].payload
            if ref is None:
                raise RuntimeError(f"batch {batch_id} contains an admitted group without a payload")
            refs.append(ref)
        return refs

    async def admit(self, timeout: float) -> Admission:
        """Wait up to ``timeout`` seconds for the current batch to progress.

        Returns newly admitted group metadata, prompts to regenerate, and groups that left the buffer. The call that
        completes the batch also returns how the batch was selected; the batch then counts as taken until the next
        ``publish``.

        Raises:
            GroupAdmissionStalledError: No group was admitted, returned for regeneration, or left the buffer within
                ``timeout``.
            RuntimeError: Dynamic sampling inspected a batch's candidate budget without filling it.
        """
        async with self._changed:
            if self._batch_taken:
                raise RuntimeError("the current batch was already taken; publish the next policy step first")
            if self._fill_started is None:
                self._fill_started = self._clock()
            progress_deadline = self._clock() + timeout
            while True:
                self._exchange_stragglers()
                fill = self.config.full_batch_fill
                elapsed = self._clock() - self._fill_started
                if fill is not None and elapsed >= fill.timeout and not self._batch_complete():
                    deficit = self.config.batch_size - len(self._admitted[self._policy_step])
                    record_event("rollout_batch_fill_deadline", {
                        "batch_id": self._policy_step, "elapsed_seconds": elapsed, "missing_groups": deficit,
                        "pending_strata": [str(lease.stratum) for lease in self._leases.values()
                                           if lease.batch_id == self._policy_step],
                    })
                    raise BatchFillDeadlineExceeded(
                        f"batch {self._policy_step} fill exceeded {fill.timeout}s: missing_groups={deficit}; "
                        "no full curriculum-preserving batch available"
                    )
                if (self._unreported or self._retries or self._dispositions or self._batch_complete()
                        or self._over_budget_batch() is not None):
                    break
                remaining = progress_deadline - self._clock()
                if remaining <= 0:
                    raise GroupAdmissionStalledError(
                        f"no rollout group admitted for {timeout:.0f}s: policy_step={self._policy_step} "
                        f"admitted={len(self._admitted[self._policy_step])}/{self.config.batch_size} "
                        f"leases={len(self._leases)} rejections={dict(self._stats[self._policy_step].rejections)}"
                    )
                if fill is not None:
                    remaining = min(remaining, fill.timeout - elapsed)
                    if elapsed < fill.straggler_timeout:
                        remaining = min(remaining, fill.straggler_timeout - elapsed)
                try:
                    await asyncio.wait_for(self._changed.wait(), remaining)
                except TimeoutError:
                    # Re-evaluate both absolute deadlines, including when no group commits.
                    continue
            selection = None
            if self._batch_complete():
                route_counts = collections.Counter(rollout.prompt.get("group_route") for rollout in self._admitted[self._policy_step])
                if self.config.consumed_route_quotas and route_counts != self.config.consumed_route_quotas:
                    raise RuntimeError("Consumed batch does not meet exact route quotas")
                for rollout in self._admitted[self._policy_step]:
                    self._dispose(rollout, CONSUMED_DISPOSITION, batch_id=self._policy_step)
                stats = self._stats.pop(self._policy_step)
                metrics = stats.metrics(self.config.dynamic_sampling)
                if self.config.consumed_route_quotas:
                    metrics.update({f"async/consumed_route/{name}": float(count) for name, count in route_counts.items()})
                if self.config.groups_per_family:
                    counts = collections.Counter(
                        group.prompt[FAMILY_COLUMN] for group in self._admitted[self._policy_step]
                    )
                    if counts != self.config.groups_per_family:
                        raise RuntimeError(f"Rollout batch does not meet {GROUPS_PER_FAMILY_KEY}")
                selection = BatchSelection(metrics, stats.judged)
                self._batch_taken = True
            elif (batch_id := self._over_budget_batch()) is not None:
                raise RuntimeError(
                    "dynamic sampling inspected its limit of "
                    f"{self.config.max_candidate_groups} candidate groups for batch {batch_id} with "
                    f"{len(self._admitted[batch_id])} of {self.config.batch_size} admitted"
                )
            admission = Admission(
                batch_id=self._policy_step,
                admitted=[
                    AdmittedRollout(
                        index=index,
                        uid=rollout.verdict.uid,
                        policy_step=rollout.policy_step,
                        sample_count=rollout.verdict.work.sample_count,
                        response_tokens=rollout.verdict.work.generated_token_count,
                        row_facts=rollout.verdict.row_facts,
                    )
                    for index, rollout in enumerate(
                        self._unreported, start=len(self._admitted[self._policy_step]) - len(self._unreported)
                    )
                ],
                retries=self._retries,
                generated=self._generated,
                dispositions=self._dispositions,
                ready_count=sum(
                    len(groups) for batch_id, groups in self._admitted.items() if batch_id > self._policy_step
                ),
                selection=selection,
            )
            self._unreported, self._retries, self._generated, self._dispositions = [], [], [], []
            self._changed.notify_all()
            return admission

    def snapshot(self) -> BufferSnapshot:
        """Copy committed groups not yet in a taken batch, and prompts awaiting regeneration."""
        admitted = [
            rollout
            for batch_id, groups in sorted(self._admitted.items())
            if not (self._batch_taken and batch_id == self._policy_step)
            for rollout in groups
        ]
        slots = {batch: list(slots) for batch, slots in self._replacement_slots.items() if slots}
        if self.config.full_batch_fill is not None:
            for lease in self._leases.values():
                if lease.stratum is not None:
                    slots.setdefault(lease.batch_id, []).append(lease.stratum)
        return BufferSnapshot(
            ready=[*admitted, *self._ready], retries=list(self._retries), leases=frozenset(self._leases),
            replacement_slots=slots, batch_policy=self.config.batch_policy,
        )

    async def restore(self, snapshot: BufferSnapshot) -> None:
        """Load a checkpoint's groups into an unpublished, empty buffer."""
        async with self._changed:
            if snapshot.batch_policy is not self.config.batch_policy:
                raise ValueError(
                    f"Cannot resume {self.config.batch_policy} batch policy from {snapshot.batch_policy} checkpoint"
                )
            if snapshot.replacement_slots and self.config.full_batch_fill is None:
                raise ValueError("Checkpoint has pinned replacement slots; restore with full_batch_fill enabled")
            if self._policy_step or self._leases or self._ready or self._retries or any(self._admitted.values()):
                raise RuntimeError("a rollout buffer can only be restored before training starts")
            if self.config.groups_per_family:
                occupied = collections.Counter((row.batch_id, row.prompt.get(FAMILY_COLUMN)) for row in snapshot.ready)
                if any(
                    family is None or count > self.config.groups_per_family.get(family, 0)
                    for (_, family), count in occupied.items()
                ):
                    raise ValueError(f"Checkpoint rollout groups do not fit {GROUPS_PER_FAMILY_KEY}")
            self._ready.extend(snapshot.ready)
            self._retries.extend(snapshot.retries)
            self._replacement_slots.update(snapshot.replacement_slots)

    def _reject(
        self, stats: _SelectionStats, rollout: ReadyRollout, rejection: AdmissionRejection, *, batch_id: int
    ) -> None:
        stats.reject(rejection)
        self._dispose(rollout, rejection.value, batch_id=batch_id, primary_rejection=rejection)
        if self.config.full_batch_fill is not None:
            self._replacement_slots[rollout.batch_id].append(RolloutStratum.from_prompt(rollout.prompt))

    def _dispose(
        self,
        rollout: ReadyRollout,
        disposition: str,
        *,
        batch_id: int,
        primary_rejection: AdmissionRejection | None = None,
    ) -> None:
        dwell = None if rollout.committed_at is None else time.monotonic() - rollout.committed_at
        self._dispositions.append(
            GroupDisposition(
                uid=rollout.verdict.uid,
                disposition=disposition,
                tokens=rollout.verdict.work.generated_token_count,
                dwell_seconds=dwell,
                source=prompt_data_source(rollout.prompt),
                batch_id=batch_id,
                policy_step=rollout.policy_step,
                trajectory_count=rollout.verdict.work.sample_count,
                primary_rejection=primary_rejection,
                masked_reasons=rollout.verdict.masked_reasons,
                trajectories=rollout.verdict.trajectory_summaries,
            )
        )

    def _batch_complete(self) -> bool:
        return not self._batch_taken and len(self._admitted[self._policy_step]) == self.config.batch_size

    def _over_budget_batch(self) -> int | None:
        """A batch whose dynamic-sampling candidates reached the limit before it filled, if any."""
        limit = self.config.max_candidate_groups
        if limit is None:
            return None
        for batch_id, stats in self._stats.items():
            if stats.candidates >= limit and len(self._admitted[batch_id]) < self.config.batch_size:
                return batch_id
        return None

    def _select(self) -> None:
        """Assign committed groups to batches in arrival order and judge each against its batch."""
        if self._policy_step == 0:
            return
        open_batch = self._policy_step + int(self._batch_taken)
        for rollout in self._ready:
            verdict = rollout.verdict
            batch_id = self._policy.train_batch(rollout, open_batch, self._admitted)
            if batch_id is None:
                self._reject(self._stats[open_batch], rollout, AdmissionRejection.STALE, batch_id=open_batch)
                self._retries.append(rollout.prompt)
                continue
            stats = self._stats[batch_id]
            batch = self._admitted[batch_id]
            if verdict.rejections:
                self._reject(stats, rollout, verdict.rejections[0], batch_id=batch_id)
            elif any(admitted_rollout.verdict.uid == verdict.uid for admitted_rollout in batch):
                self._reject(stats, rollout, AdmissionRejection.DUPLICATE_UID, batch_id=batch_id)
            else:
                stats.inspected += 1
                stats.judged.append(JudgedGroup(verdict.uid, verdict.rewards.optimization))
                if self.config.dynamic_sampling is DynamicSamplingType.FILTER:
                    stats.observe_candidate(verdict.rewards)
                if verdict.selection is not GroupSelectionResult.KEEP:
                    stats.dynamic_discarded += 1
                    self._dispose(rollout, verdict.selection.value, batch_id=batch_id)
                    continue
                batch.append(rollout)
                if batch_id == self._policy_step:
                    self._unreported.append(rollout)
        self._ready = []
        self._exchange_stragglers()

    def _exchange_stragglers(self) -> None:
        """Exchange slots, never discard a slow prompt or borrow from a different stratum."""
        fill = self.config.full_batch_fill
        if fill is None or self._fill_started is None or self._batch_taken:
            return
        if self._clock() - self._fill_started < fill.straggler_timeout:
            return
        current = self._admitted[self._policy_step]
        for lease_id, lease in list(self._leases.items()):
            if lease.batch_id != self._policy_step or lease.stratum is None:
                continue
            for donor_batch in sorted(self._admitted):
                if not self._policy_step < donor_batch <= lease.policy_step + self.config.max_staleness_steps:
                    continue
                donor = next((group for group in self._admitted[donor_batch]
                              if RolloutStratum.from_prompt(group.prompt) == lease.stratum
                              and self._policy_step - group.policy_step <= self.config.max_staleness_steps), None)
                if donor is None:
                    continue
                self._admitted[donor_batch].remove(donor)
                promoted = replace(donor, batch_id=self._policy_step)
                current.append(promoted)
                self._unreported.append(promoted)
                self._leases[lease_id] = replace(lease, batch_id=donor_batch)
                old_stats, new_stats = self._stats[donor_batch], self._stats[self._policy_step]
                old_stats.inspected -= 1
                judged = next(group for group in old_stats.judged if group.uid == donor.verdict.uid)
                old_stats.judged.remove(judged)
                new_stats.inspected += 1
                new_stats.judged.append(judged)
                record_event("rollout_batch_straggler_exchange", {
                    "batch_id": self._policy_step, "donor_batch_id": donor_batch,
                    "pending_lease_id": lease_id, "promoted_uid": donor.verdict.uid,
                    "source": lease.stratum.source, "route": lease.stratum.route, "family": lease.stratum.family,
                })
                break
