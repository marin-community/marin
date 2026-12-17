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
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from itertools import groupby, repeat
from typing import Literal, NamedTuple, Protocol

from skyrl_train.config.rollout_validation import FAMILY_COLUMN, GROUPS_PER_FAMILY_KEY, BatchPolicy, Refill, dispatch_window
from skyrl_train.dynamic_sampling import DynamicSamplingType, GroupSelectionPolicy, GroupSelectionResult
from skyrl_train.group_admission import (
    AdmissionRejection,
    GroupAdmissionPolicy,
    GroupAdmissionStalledError,
    ROLLOUT_LOGPROBS_AVAILABLE_KEY,
    TrainingGroupInvariantError,
)
from skyrl_train.grader_reporting import GraderStats, GraderSummary
from skyrl_train.rollout_diagnostics import (
    CONSUMED_DISPOSITION,
    GroupDisposition,
    TrajectorySummary,
    prompt_data_source,
    summarize_trajectories,
)
from skyrl_train.rollout_observability import rollout_wait
from skyrl_train.rollouts.loader import JudgedGroup
from skyrl_train.telemetry import GeneratedWork
from skyrl_train.trajectory_runners.trajectory_processing import get_outcome_rewards, get_trajectory_passes
from skyrl_train.trajectory_runners.trajectory_reward_shaping import NormalizedReward, loop_credit_without_markers
from skyrl_train.trajectory_runners.types import TrajectoryBatch, TaskRequestBatch
from math import fsum
import numpy as np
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

    ``max_in_flight`` caps generation in prompt groups. Completion refill converts the cap to response slots
    by multiplying it by ``samples_per_prompt``. The rollout window bounds outstanding groups in both modes.
    ``max_candidate_groups`` limits how many dynamic-sampling candidates one batch may inspect.
    """

    batch_size: int
    max_in_flight: int | None
    max_staleness_steps: int
    batch_policy: BatchPolicy
    dynamic_sampling: DynamicSamplingType | None
    max_candidate_groups: int | None
    groups_per_family: dict[str, int] = field(default_factory=dict)
    dispatch_batches: int | None = None
    refill: Refill = Refill.GROUP
    samples_per_prompt: int = 1

    def __post_init__(self) -> None:
        if self.samples_per_prompt < 1:
            raise ValueError("samples_per_prompt must be positive")
        if self.batch_size < 1:
            raise ValueError(f"rollout batch size must be positive, got {self.batch_size}")
        if self.max_in_flight is not None and self.max_in_flight < 1:
            raise ValueError(f"max in-flight rollouts must be positive, got {self.max_in_flight}")
        if self.max_staleness_steps < 0:
            raise ValueError(f"max_staleness_steps must be non-negative, got {self.max_staleness_steps}")
        dispatch_window(self.max_staleness_steps, self.dispatch_batches)

    @property
    def window(self) -> int:
        return dispatch_window(self.max_staleness_steps, self.dispatch_batches)

    @property
    def max_untrained_groups(self) -> int:
        """Maximum number of leased, committed or batched groups still awaiting an update."""
        return self.window * self.batch_size

    @property
    def generation_capacity_groups(self) -> int:
        """Generation capacity in units of whole prompt groups."""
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
    family: str | None = None
    refill: Refill = Refill.GROUP


@dataclass(frozen=True)
class RolloutTask:
    """One prompt group to generate under a buffer lease."""

    lease: RolloutLease
    prompt: dict
    request: TaskRequestBatch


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
    rollout_logprobs_available: tuple[bool, ...] | None
    rewards: GroupRewards
    loop_credit_totals: tuple[float, ...]
    charged_loop_credit_runs: tuple[tuple[tuple[float, int], ...], ...]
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

    @classmethod
    def from_batch(cls, batch: TrajectoryBatch) -> RowFacts:
        """Capture row facts for training batch assembly and rollout metrics."""
        responses = batch["response_ids"]
        count = len(responses)
        loop_credit = loop_credit_without_markers(batch)
        rewards = GroupRewards.from_batch(batch)
        results = batch.get("verification_results")
        reward_sign_totals = tuple(float(np.sum(reward)) for reward in batch["rewards"])
        scores = normalized_verifier_scores(batch)
        graded = frozenset(graded_row_indices(batch))
        policy_steps = batch.get("rollout_policy_steps")
        rollout_logprobs_available = batch.get(ROLLOUT_LOGPROBS_AVAILABLE_KEY)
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
            rollout_logprobs_available=(
                tuple(rollout_logprobs_available) if rollout_logprobs_available is not None else None
            ),
            rewards=rewards,
            loop_credit_totals=tuple(sum(row) for row in loop_credit) or (0.0,) * count,
            charged_loop_credit_runs=tuple(
                tuple((value, sum(1 for _ in run)) for value, run in groupby(value for value in row if value < 0))
                for row in loop_credit
            )
            or ((),) * count,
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
    grader_stats: GraderStats | None = None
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
    report_graders: bool = False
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
        grader_stats = None
        if self.report_graders:
            metadata = group.prompt["input"].metadata
            grader_stats = GraderStats()
            grader_stats.add(batch, repeat(metadata, len(batch["rewards"])))
        if not decision.accepted:
            return RolloutVerdict(
                group.uid,
                decision.rejections,
                None,
                None,
                work,
                grader_stats=grader_stats,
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
            grader_stats,
            masked_reasons,
            summaries,
        )


class RolloutWriter(Protocol):
    async def finish_response(self, lease_id: str, index: int) -> None: ...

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

    ``batch_id`` starts as the lease's prediction. With family quotas, admission updates it to the assigned batch.
    Without quotas, it keeps the prediction even if rolling admission moves the group to another batch.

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


# Bound the work and the actor reply independently of the training configuration.
_MAX_OBSERVED_GROUPS = 4096
_MAX_LABEL_CHARACTERS = 8192


class FamilyCounts(NamedTuple):
    quota: int
    leased: int
    # Assigned batch, policy at dispatch and number of groups.
    completed: list[tuple[int, int, int]]


@dataclass(frozen=True)
class BufferReading:
    """One atomic view of the unconsumed batches, ordered within this buffer's lifetime."""

    epoch: str
    ordinal: int
    time_ms: int
    stage: Literal["wait", "sample", "take"]
    step: int
    limit: int
    stale: int
    families: dict[str, FamilyCounts] | None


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
    readings: tuple[BufferReading, ...] = ()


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


class _ExpiryReason(StrEnum):
    ON_ARRIVAL = "on_arrival"
    AT_NEXT_SLOT = "at_next_slot"
    BEYOND_RUN = "beyond_run"


@dataclass(frozen=True)
class _ExpiredSlot:
    """The first available batch was too late for this group."""

    next_batch: int
    deadline: int

    def reason(self, current_step: int, last_step: int | None) -> _ExpiryReason:
        if last_step is not None and self.next_batch > last_step:
            return _ExpiryReason.BEYOND_RUN
        return _ExpiryReason.ON_ARRIVAL if current_step > self.deadline else _ExpiryReason.AT_NEXT_SLOT


class AsyncRolloutPolicy(Protocol):
    """Which batch a rollout generates for, and which batch it trains in once committed.

    Each policy schedules one family, or the whole batch when quotas are unset.
    Batch ids are training steps: after ``publish(step)`` the trainer assembles batch ``step``.
    """

    def lease_batch(self, step: int, occupancy: collections.Counter[int]) -> int | None:
        """The batch a lease granted now generates for, or None when generation may not run further ahead.

        ``occupancy`` counts outstanding leases and admitted groups by batch id for this policy.
        It includes the batch the trainer has taken until the next publish.
        """
        ...

    def train_batch(
        self, rollout: ReadyRollout, open_batch: int, admitted: collections.Counter[int]
    ) -> int | _ExpiredSlot:
        """The batch a committed group joins, or the first slot it missed.

        ``open_batch`` is the earliest batch still taking groups and ``admitted`` counts each batch's admitted groups.
        """
        ...


@dataclass(frozen=True)
class FullBatchRolloutPolicy:
    """Train each batch on exactly the groups leased for it.

    Generation within the dispatch window runs while a batch completes, but a batch waits for its
    slowest group, and groups leased for later batches never join it. A lease opens only within the staleness window
    of its batch, so no group is ever too stale, and neither whether nor when a group trains depends on how long it
    took to generate.
    """

    slots: int
    config: RolloutBufferConfig

    def lease_batch(self, step: int, occupancy: collections.Counter[int]) -> int | None:
        for batch_id in range(step, step + self.config.window):
            if occupancy[batch_id] < self.slots:
                return batch_id
        return None

    def train_batch(self, rollout: ReadyRollout, open_batch: int, admitted: collections.Counter[int]) -> int:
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

    Each family fills its own slots, so a faster group can train ahead of a slower group in the same family.
    If the earliest available slot is more than ``max_staleness_steps`` past the lease's policy step, the loader
    regenerates the prompt up to ``max_stale_retries`` times in a row. This favors groups that finish quickly.
    """

    slots: int
    config: RolloutBufferConfig

    def lease_batch(self, step: int, occupancy: collections.Counter[int]) -> int | None:
        # Lease order predicts the batch, but only commits claim slots.
        ahead = sum(occupancy.values()) // self.slots
        return step + ahead if ahead < self.config.window else None

    def train_batch(
        self, rollout: ReadyRollout, open_batch: int, admitted: collections.Counter[int]
    ) -> int | _ExpiredSlot:
        batch_id = open_batch
        while admitted[batch_id] >= self.slots:
            batch_id += 1
        deadline = rollout.policy_step + self.config.max_staleness_steps
        if batch_id > deadline:
            return _ExpiredSlot(batch_id, deadline)
        return batch_id


@dataclass
class _DispatchWait:
    """Wall time the dispatcher spends waiting on one lease limit between batch selections."""

    elapsed: float = 0.0
    started: float = 0.0
    waiters: int = 0

    async def wait(self, changed: asyncio.Condition) -> None:
        if not self.waiters:
            self.started = time.monotonic()
        self.waiters += 1
        try:
            await changed.wait()
        finally:
            self.waiters -= 1
            if not self.waiters:
                self.elapsed += time.monotonic() - self.started

    def take_seconds(self, now: float) -> float:
        seconds, self.elapsed = self.elapsed, 0.0
        if self.waiters:
            # A lease request can span a selection and the next weight publish.
            seconds += now - self.started
            self.started = now
        return seconds


class RolloutBuffer:
    """Lease accounting, committed groups, and batch selection for one training run.

    The trainer publishes each policy step after syncing its weights to inference. Leases open only after
    the first publish. Besides any ``max_in_flight`` cap, leases are bounded so that groups not yet trained (leased,
    committed, or in the current batch) never exceed the dispatch window. With rolling admission, a slow group can
    still train after the window moves past its predicted batch if it meets the staleness limit.

    Every commit is assigned to a batch by the batch policy and judged against it immediately: a group too stale for
    any batch returns its prompt for regeneration, a content rejection or duplicate UID is dropped, and dynamic
    sampling decides the rest. Groups admitted to a later batch wait for its step.
    """

    def __init__(self, config: RolloutBufferConfig):
        self.config = config
        self._policy_step = 0
        self._last_step: int | None = None
        self._expiry_counts: collections.Counter[str] = collections.Counter()
        policy = FullBatchRolloutPolicy if config.batch_policy is BatchPolicy.FULL_BATCH else RollingBatchPolicy
        self._policies: dict[str | None, AsyncRolloutPolicy] = {
            family: policy(slots, config)
            for family, slots in (config.groups_per_family or {None: config.batch_size}).items()
        }
        self._family_order = collections.deque(self._policies)
        self._admitted_counts = {family: collections.Counter[int]() for family in self._policies}
        self._leases: dict[str, RolloutLease] = {}
        self._pending_responses: dict[str, set[int]] = {}
        self._partial_groups = 0
        self._partial_groups_peak = 0
        self._generation_wait = _DispatchWait()
        self._window_wait = _DispatchWait()
        # Committed groups not yet assigned to a batch; only groups restored before the first publish wait here.
        self._ready: list[ReadyRollout] = []
        self._admitted: collections.defaultdict[int, list[ReadyRollout]] = collections.defaultdict(list)
        self._unreported: list[ReadyRollout] = []
        self._batch_taken = False
        self._retries: list[dict] = []
        self._generated: list[tuple[int, GeneratedWork]] = []
        self._grader_stats = GraderStats()
        self._dispositions: list[GroupDisposition] = []
        self._stats: collections.defaultdict[int, _SelectionStats] = collections.defaultdict(_SelectionStats)
        self._changed = asyncio.Condition()
        self._epoch = uuid.uuid4().hex
        self._ordinal = 0
        self._stale = 0
        self._waiting = False

    def _has_generation_capacity(self) -> bool:
        if self.config.refill is Refill.COMPLETION:
            size = self.config.samples_per_prompt
            active = sum(map(len, self._pending_responses.values()))
            return active + size <= self.config.generation_capacity_groups * size
        return len(self._leases) < self.config.generation_capacity_groups

    def _lease_slot(self) -> tuple[int, str | None] | None:
        # Publish and commit drain ready groups under the same lock before leasing can resume.
        occupancy = {family: counts.copy() for family, counts in self._admitted_counts.items()}
        for lease in self._leases.values():
            occupancy[lease.family][lease.batch_id] += 1

        # Fill the earliest batch first, rotating among families that can contribute to it.
        slot = None
        for family in self._family_order:
            batch_id = self._policies[family].lease_batch(self._policy_step, occupancy[family])
            if batch_id is not None and (slot is None or batch_id < slot[0]):
                slot = batch_id, family
        if slot is not None:
            self._family_order.rotate(-self._family_order.index(slot[1]) - 1)
        return slot

    async def acquire_lease(self) -> RolloutLease:
        """Wait for generation capacity and lease it at the current policy step."""
        async with self._changed:
            await self._changed.wait_for(lambda: self._policy_step > 0)
            while True:
                if not self._has_generation_capacity():
                    await self._generation_wait.wait(self._changed)
                elif (slot := self._lease_slot()) is None:
                    await self._window_wait.wait(self._changed)
                else:
                    break
            batch_id, family = slot
            lease = RolloutLease(uuid.uuid4().hex, self._policy_step, batch_id, family, self.config.refill)
            if lease.refill is Refill.COMPLETION:
                self._pending_responses[lease.lease_id] = set(range(self.config.samples_per_prompt))
            self._leases[lease.lease_id] = lease
            return lease

    async def finish_response(self, lease_id: str, index: int) -> None:
        """Return one generation slot while retaining the group's batch and family reservation."""
        async with self._changed:
            pending = self._pending_responses[lease_id]
            if index not in pending:
                raise ValueError(f"Unexpected response {index} for lease {lease_id}")
            if len(pending) == self.config.samples_per_prompt:
                self._partial_groups += 1
            pending.remove(index)
            if not pending:
                self._partial_groups -= 1
            self._partial_groups_peak = max(self._partial_groups_peak, self._partial_groups)
            self._changed.notify_all()

    def _dispatch_metrics(self) -> dict[str, float]:
        now = time.monotonic()
        metrics = {
            "async/dispatch_wait_generation_seconds": self._generation_wait.take_seconds(now),
            "async/dispatch_wait_window_seconds": self._window_wait.take_seconds(now),
        }
        if self.config.refill is Refill.COMPLETION:
            metrics["async/partial_groups"] = self._partial_groups
            metrics["async/partial_groups_peak"] = self._partial_groups_peak
            self._partial_groups_peak = self._partial_groups
        return metrics

    async def commit(self, lease_id: str, prompt: dict, verdict: RolloutVerdict, payload: PayloadReference) -> None:
        """Record a written group and release its lease."""
        async with self._changed:
            lease = self._leases[lease_id]
            if lease.family is not None and prompt.get(FAMILY_COLUMN) != lease.family:
                raise ValueError("Committed prompt family does not match its rollout lease")
            if lease.refill is Refill.COMPLETION:
                if self._pending_responses[lease_id]:
                    raise ValueError("Cannot commit a group with unfinished responses")
                del self._pending_responses[lease_id]
            del self._leases[lease_id]
            self._generated.append((lease.policy_step, verdict.work))
            if verdict.grader_stats is not None:
                self._grader_stats.merge(verdict.grader_stats)
                verdict = replace(verdict, grader_stats=None)
            self._ready.append(
                ReadyRollout(
                    lease_id, lease.policy_step, lease.batch_id, prompt, verdict, payload.value, time.monotonic()
                )
            )
            self._select()
            self._changed.notify_all()

    async def publish(self, policy_step: int, *, last_step: int | None = None) -> None:
        """Acknowledge the taken batch, if any, and lease at the newly synced policy step."""
        async with self._changed:
            if policy_step <= self._policy_step:
                raise ValueError(f"policy step must advance past {self._policy_step}, got {policy_step}")
            if self._policy_step and not self._batch_taken:
                raise RuntimeError("cannot publish a new policy step before taking the current batch")
            self._admitted.pop(self._policy_step, None)
            for counts in self._admitted_counts.values():
                counts.pop(self._policy_step, None)
            self._waiting = False
            self._policy_step = policy_step
            self._last_step = last_step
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

    def _family_counts(self, step: int) -> dict[str, FamilyCounts] | None:
        """Count outstanding leases and groups awaiting training, or omit an oversized snapshot."""
        if (
            self.config.max_untrained_groups > _MAX_OBSERVED_GROUPS
            or sum(map(len, self.config.groups_per_family)) > _MAX_LABEL_CHARACTERS
        ):
            return None
        leased = collections.Counter(lease.family for lease in self._leases.values())
        counts = {family: collections.Counter[tuple[int, int]]() for family in self._policies}
        for batch, groups in self._admitted.items():
            if batch < step:
                continue
            for group in groups:
                family = group.prompt[FAMILY_COLUMN] if self.config.groups_per_family else None
                counts[family][batch, group.policy_step] += 1
        families = {}
        for family, cells in counts.items():
            quota = self.config.groups_per_family[family] if family is not None else self.config.batch_size
            families[family or "All groups"] = FamilyCounts(
                quota, leased[family], [(batch, policy, n) for (batch, policy), n in cells.items()]
            )
        return families

    def _reading(self, stage: Literal["wait", "sample", "take"]) -> BufferReading:
        step = self._policy_step + int(self._batch_taken)
        self._ordinal += 1
        return BufferReading(
            self._epoch, self._ordinal, time.time_ns() // 1_000_000, stage, step,
            self.config.max_staleness_steps, self._stale, self._family_counts(step),
        )

    async def sample(self) -> BufferReading | None:
        """Report groups that still await training, excluding the last batch taken."""
        async with self._changed:
            return self._reading("sample") if self._policy_step else None

    async def admit(self, timeout: float, *, observe: bool = False) -> Admission:
        """Wait up to ``timeout`` seconds for the current batch to progress.

        With observation enabled, the first call for each batch returns the wait reading immediately,
        even if no group has arrived.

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
            readings = []
            if observe and not self._waiting:
                readings.append(self._reading("wait"))
                self._waiting = True
            try:
                await asyncio.wait_for(
                    self._changed.wait_for(
                        lambda: readings
                        or self._unreported
                        or self._retries
                        or self._dispositions
                        or self._batch_complete()
                        or self._over_budget_batch() is not None
                    ),
                    timeout,
                )
            except TimeoutError as error:
                raise GroupAdmissionStalledError(
                    f"no rollout group admitted for {timeout:.0f}s: policy_step={self._policy_step} "
                    f"admitted={len(self._admitted[self._policy_step])}/{self.config.batch_size} "
                    f"leases={len(self._leases)} rejections={dict(self._stats[self._policy_step].rejections)}"
                ) from error
            selection = None
            if self._batch_complete():
                for rollout in self._admitted[self._policy_step]:
                    self._dispose(rollout, CONSUMED_DISPOSITION, batch_id=self._policy_step)
                stats = self._stats.pop(self._policy_step)
                metrics = stats.metrics(self.config.dynamic_sampling)
                metrics.update(self._dispatch_metrics())
                if self.config.groups_per_family:
                    counts = collections.Counter(
                        group.prompt[FAMILY_COLUMN] for group in self._admitted[self._policy_step]
                    )
                    if counts != self.config.groups_per_family:
                        raise RuntimeError(f"Rollout batch does not meet {GROUPS_PER_FAMILY_KEY}")
                    metrics.update(self.take_expiry_metrics())
                selection = BatchSelection(metrics, stats.judged)
                if observe:
                    readings.append(self._reading("take"))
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
                readings=tuple(readings),
            )
            self._unreported, self._retries, self._generated, self._dispositions = [], [], [], []
            self._changed.notify_all()
            return admission

    def take_expiry_metrics(self) -> dict[str, float]:
        """Report each expiry once, including groups that finish after the last batch was taken."""
        counts, self._expiry_counts = self._expiry_counts, collections.Counter()
        return dict(counts)

    def grader_summary(self) -> GraderSummary:
        """Report all completed groups, including groups rejected for training."""
        return self._grader_stats.summary()

    def snapshot(self) -> BufferSnapshot:
        """Copy committed groups not yet in a taken batch, and prompts awaiting regeneration."""
        admitted = [
            rollout
            for batch_id, groups in sorted(self._admitted.items())
            if not (self._batch_taken and batch_id == self._policy_step)
            for rollout in groups
        ]
        return BufferSnapshot(
            ready=[*admitted, *self._ready], retries=list(self._retries), leases=frozenset(self._leases)
        )

    async def restore(self, snapshot: BufferSnapshot, *, next_step: int) -> None:
        """Load a checkpoint's groups into an unpublished, empty buffer."""
        async with self._changed:
            if self._policy_step or self._leases or self._ready or self._retries or any(self._admitted.values()):
                raise RuntimeError("a rollout buffer can only be restored before training starts")
            if len(snapshot.ready) > self.config.max_untrained_groups:
                raise ValueError("Checkpoint rollout groups exceed the dispatch window")
            if self.config.batch_policy is BatchPolicy.FULL_BATCH:
                occupied_batches = collections.Counter(row.batch_id for row in snapshot.ready)
                if any(
                    not next_step <= batch_id < next_step + self.config.window or count > self.config.batch_size
                    for batch_id, count in occupied_batches.items()
                ):
                    raise ValueError("Checkpoint rollout assignments do not fit the dispatch window")
                if any(row.batch_id - row.policy_step > self.config.max_staleness_steps for row in snapshot.ready):
                    raise ValueError("Checkpoint rollout assignment exceeds the staleness limit")
            if self.config.groups_per_family:
                counts = collections.Counter(row.prompt.get(FAMILY_COLUMN) for row in snapshot.ready)
                if any(counts[family] > slots * self.config.window for family, slots in self.config.groups_per_family.items()):
                    raise ValueError("Checkpoint family groups exceed the dispatch window")
                occupied = collections.Counter((row.batch_id, row.prompt.get(FAMILY_COLUMN)) for row in snapshot.ready)
                if any(
                    family is None or count > self.config.groups_per_family.get(family, 0)
                    for (_, family), count in occupied.items()
                ):
                    raise ValueError(f"Checkpoint rollout groups do not fit {GROUPS_PER_FAMILY_KEY}")
            self._ready.extend(snapshot.ready)
            self._retries.extend(snapshot.retries)

    def _reject(
        self, stats: _SelectionStats, rollout: ReadyRollout, rejection: AdmissionRejection, *, batch_id: int
    ) -> None:
        stats.reject(rejection)
        self._dispose(rollout, rejection.value, batch_id=batch_id, primary_rejection=rejection)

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
            family = rollout.prompt[FAMILY_COLUMN] if self.config.groups_per_family else None
            admitted = self._admitted_counts[family]
            slot = self._policies[family].train_batch(rollout, open_batch, admitted)
            if isinstance(slot, _ExpiredSlot):
                self._stale += 1
                if family is not None:
                    reason = slot.reason(self._policy_step, self._last_step)
                    self._expiry_counts[f"async/stale_count/{family}/{reason}"] += 1
                self._reject(self._stats[open_batch], rollout, AdmissionRejection.STALE, batch_id=open_batch)
                self._retries.append(rollout.prompt)
                continue
            batch_id = slot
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
                if family is not None and rollout.batch_id != batch_id:
                    # Checkpoints validate family counts against the assigned batch.
                    rollout = replace(rollout, batch_id=batch_id)
                batch.append(rollout)
                admitted[batch_id] += 1
                if batch_id == self._policy_step:
                    self._unreported.append(rollout)
        self._ready = []
