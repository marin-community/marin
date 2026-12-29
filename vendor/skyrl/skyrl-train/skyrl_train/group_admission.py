"""Algorithm-aware admission rules for generated rollout groups."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Literal, Mapping, Protocol, Sequence

import numpy as np
from loguru import logger

from marinskyrl.runtime_options import AdvantageEstimator

ROLLOUT_LOGPROBS_AVAILABLE_KEY = "rollout_logprobs_available"


@dataclass(frozen=True)
class ExactPhysicalGroup:
    """Require the estimator's complete physical rollout group."""


@dataclass(frozen=True)
class MinimumBaselineEligibleGroup:
    """Allow a ragged baseline cohort down to a user-configured floor."""


@dataclass(frozen=True)
class NoGroupAdvantage:
    """Declare that the estimator does not compute group-relative advantages."""


GroupAdvantageContract = ExactPhysicalGroup | MinimumBaselineEligibleGroup | NoGroupAdvantage

BUILTIN_GROUP_ADVANTAGE_CONTRACTS: Mapping[str, GroupAdvantageContract] = MappingProxyType(
    {
        AdvantageEstimator.UNIFORM: NoGroupAdvantage(),
        AdvantageEstimator.REWARD: NoGroupAdvantage(),
        AdvantageEstimator.REINFORCE_PP: NoGroupAdvantage(),
        AdvantageEstimator.RLOO: ExactPhysicalGroup(),
        AdvantageEstimator.RLOO_N: MinimumBaselineEligibleGroup(),
        "rloo_n_pbs": MinimumBaselineEligibleGroup(),
        AdvantageEstimator.GRPO: ExactPhysicalGroup(),
    }
)

_INITIAL_ADMISSION_STALL_TIMEOUT = 1800.0
_MINIMUM_ADMISSION_STALL_TIMEOUT = 600.0
_STEP_TIME_MULTIPLIER = 5.0


class GroupAdmissionStalledError(RuntimeError):
    """Admission made no progress before its shared deadline."""


def admission_stall_timeout(
    *, recent_step_times: Sequence[float], timeout_override: float | Literal["disabled"] | None
) -> float | None:
    """Seconds admission may go without progress before training fails.

    A numeric override sets the deadline. ``disabled`` leaves the wait open. The default uses a multiple of the recent
    median step time with a 10-minute floor and starts at 30 minutes.
    """
    if timeout_override == "disabled":
        return None
    if timeout_override is not None:
        if timeout_override <= 0:
            raise ValueError(f"group admission stall_timeout must be positive, got {timeout_override}")
        return float(timeout_override)
    if not recent_step_times:
        return _INITIAL_ADMISSION_STALL_TIMEOUT
    sorted_times = sorted(recent_step_times)
    median = sorted_times[len(sorted_times) // 2]
    return max(median * _STEP_TIME_MULTIPLIER, _MINIMUM_ADMISSION_STALL_TIMEOUT)


class GroupAdvantageKind(StrEnum):
    """Supported group-relative advantage contracts."""

    EXACT_PHYSICAL = "exact_physical"
    MINIMUM_BASELINE_ELIGIBLE = "minimum_baseline_eligible"
    NONE = "none"


@dataclass(frozen=True)
class GroupAdvantageInvariant:
    """Resolved per-run group contract shared by admission and advantage math."""

    kind: GroupAdvantageKind
    physical_group_size: int
    minimum_group_size: int | None

    def __post_init__(self) -> None:
        if self.physical_group_size < 1:
            raise ValueError(f"physical_group_size must be positive, got {self.physical_group_size}")
        if self.kind is GroupAdvantageKind.MINIMUM_BASELINE_ELIGIBLE:
            if self.minimum_group_size is None:
                raise ValueError("minimum_baseline_eligible requires minimum_group_size")
            if not 2 <= self.minimum_group_size <= self.physical_group_size:
                raise ValueError(
                    "minimum_group_size must be between 2 and physical_group_size, got "
                    f"{self.minimum_group_size} and {self.physical_group_size}"
                )
        elif self.minimum_group_size is not None:
            raise ValueError(f"{self.kind} does not accept minimum_group_size")

    @classmethod
    def exact_physical(cls, *, physical_group_size: int) -> GroupAdvantageInvariant:
        return cls(GroupAdvantageKind.EXACT_PHYSICAL, physical_group_size, None)

    @classmethod
    def minimum_baseline_eligible(cls, *, physical_group_size: int, minimum_group_size: int) -> GroupAdvantageInvariant:
        return cls(GroupAdvantageKind.MINIMUM_BASELINE_ELIGIBLE, physical_group_size, minimum_group_size)

    @classmethod
    def no_group_advantage(cls, *, physical_group_size: int) -> GroupAdvantageInvariant:
        return cls(GroupAdvantageKind.NONE, physical_group_size, None)

    @classmethod
    def from_config(cls, config: Mapping[str, object]) -> GroupAdvantageInvariant:
        return cls(
            kind=GroupAdvantageKind(str(config["kind"])),
            physical_group_size=int(config["physical_group_size"]),
            minimum_group_size=(
                int(config["minimum_group_size"]) if config.get("minimum_group_size") is not None else None
            ),
        )

    def to_config(self) -> dict[str, object]:
        return {
            "kind": self.kind.value,
            "physical_group_size": self.physical_group_size,
            "minimum_group_size": self.minimum_group_size,
        }


class AdmissionRejection(StrEnum):
    """Reasons that prevent a completed group from entering training."""

    STALE = "stale"
    FULLY_MASKED = "fully_masked"
    PHYSICAL_GROUP_SIZE = "physical_group_size"
    BELOW_MINIMUM_GROUP_SIZE = "below_minimum_group_size"
    MISSING_ROLLOUT_LOGPROBS = "missing_rollout_logprobs"
    # This rejection covers missing and malformed rows. AdmissionDecision carries the specific failure.
    MISSING_BEHAVIOR_TOPK = "missing_behavior_topk"
    DUPLICATE_UID = "duplicate_uid"


# Rejections that mean the harness broke the run's structural contract; they fail training.
FATAL_REJECTIONS = frozenset(
    {
        AdmissionRejection.PHYSICAL_GROUP_SIZE,
        AdmissionRejection.MISSING_ROLLOUT_LOGPROBS,
        AdmissionRejection.MISSING_BEHAVIOR_TOPK,
    }
)


@dataclass(frozen=True)
class AdmissionDecision:
    """Pure admission result; queue routing is owned by the caller."""

    rejections: tuple[AdmissionRejection, ...] = ()
    validation_error: str | None = None

    @property
    def accepted(self) -> bool:
        return not self.rejections

    @property
    def primary_rejection(self) -> AdmissionRejection | None:
        return self.rejections[0] if self.rejections else None

    @property
    def fatal(self) -> bool:
        return any(rejection in FATAL_REJECTIONS for rejection in self.rejections)


@dataclass(frozen=True)
class BatchGroupAdmission:
    """Admission result for one UID group in a concatenated batch."""

    uid: str
    row_indices: tuple[int, ...]
    decision: AdmissionDecision
    physical_count: int


class TrainingGroupInvariantError(ValueError):
    """A concatenated training group violates its resolved run contract."""

    def __init__(
        self,
        *,
        uid: str,
        decision: AdmissionDecision,
        physical_count: int,
        expected_physical_count: int,
        row_indices: Sequence[int],
    ) -> None:
        self.uid = uid
        self.rejections = decision.rejections
        self.physical_count = physical_count
        self.expected_physical_count = expected_physical_count
        self.row_indices = tuple(row_indices)
        reasons = ", ".join(rejection.value for rejection in decision.rejections)
        if decision.validation_error:
            reasons += f": {decision.validation_error}"
        super().__init__(
            f"training group {uid!r} violates the resolved group invariant: {reasons} "
            f"(physical_count={physical_count}, expected={expected_physical_count}, "
            f"row_count={len(row_indices)}, row_indices={list(row_indices)})"
        )

    @classmethod
    def from_generated_group(
        cls,
        *,
        uid: str,
        group: GeneratedGroup,
        decision: AdmissionDecision,
        invariant: GroupAdvantageInvariant,
    ) -> TrainingGroupInvariantError:
        """Build the same typed invariant error for an asynchronous group."""
        facts = _inspect_group(group)
        response_ids = group.trajectory_batch["response_ids"]
        assert isinstance(response_ids, Sequence)
        return cls(
            uid=uid,
            decision=decision,
            physical_count=facts.physical_count,
            expected_physical_count=invariant.physical_group_size,
            row_indices=range(len(response_ids)),
        )


class GeneratedGroup(Protocol):
    trajectory_batch: Mapping[str, object]


@dataclass(frozen=True)
class _BatchGroup:
    trajectory_batch: Mapping[str, object]


def _aligned_sequence(batch: Mapping[str, object], key: str, row_count: int) -> Sequence[object] | None:
    value = batch.get(key)
    if value is None:
        return None
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError(f"{key} must be a sequence when present")
    if len(value) != row_count:
        raise ValueError(f"{key} must have one entry per response row, got {len(value)} and {row_count}")
    return value


@dataclass(frozen=True)
class _GroupFacts:
    physical_count: int
    trainable_count: int
    baseline_contributor_count: int
    has_rollout_logprobs: bool


def _sampled_scores(scores: np.ndarray, active: np.ndarray, row: int) -> np.ndarray:
    if scores.shape != active.shape:
        raise ValueError(
            f"rollout_logprobs row {row} must align with response_ids, got {scores.shape} and {active.shape}"
        )
    return scores[active]


def _valid_logprobs(scores: np.ndarray) -> bool:
    return np.isfinite(scores).all() and (scores <= 0).all()


def _inspect_group(group: GeneratedGroup) -> _GroupFacts:
    batch = group.trajectory_batch
    response_ids_value = batch.get("response_ids")
    if not isinstance(response_ids_value, Sequence) or isinstance(response_ids_value, (str, bytes)):
        raise ValueError("response_ids must be a sequence")
    if len(response_ids_value) == 0:
        raise ValueError("response_ids must contain at least one response row")
    response_ids = response_ids_value
    row_count = len(response_ids)
    loss_masks = _aligned_sequence(batch, "loss_masks", row_count)
    assert loss_masks is not None

    for row_index, (response, loss_mask) in enumerate(zip(response_ids, loss_masks, strict=True)):
        if not isinstance(response, Sequence) or not isinstance(loss_mask, Sequence):
            raise ValueError(f"response_ids and loss_masks row {row_index} must be sequences")
        if len(response) != len(loss_mask):
            raise ValueError(
                f"loss_masks row {row_index} must align with response_ids, got {len(loss_mask)} and {len(response)}"
            )

    is_last_step = _aligned_sequence(batch, "is_last_step", row_count)
    final_indices = (
        list(range(row_count)) if is_last_step is None else [i for i, value in enumerate(is_last_step) if value]
    )
    if not final_indices:
        raise ValueError("is_last_step must identify at least one final trial row")

    exclusions = _aligned_sequence(batch, "exclude_from_baseline", row_count)
    baseline_contributor_count = (
        len(final_indices) if exclusions is None else sum(not bool(exclusions[index]) for index in final_indices)
    )

    rollout_logprobs = _aligned_sequence(batch, "rollout_logprobs", row_count)
    available = _aligned_sequence(batch, ROLLOUT_LOGPROBS_AVAILABLE_KEY, row_count)
    has_trainable_rollout_logprobs = rollout_logprobs is not None
    if rollout_logprobs is not None:
        for row_index, (loss_mask, logprobs) in enumerate(zip(loss_masks, rollout_logprobs, strict=True)):
            if not isinstance(logprobs, np.ndarray) or logprobs.ndim != 1:
                raise ValueError(f"rollout_logprobs row {row_index} must be a one-dimensional array")
            trained_logprobs = _sampled_scores(logprobs, np.asarray(loss_mask, dtype=bool), row_index)
            if trained_logprobs.size and available is not None and not available[row_index]:
                has_trainable_rollout_logprobs = False
            elif not _valid_logprobs(trained_logprobs):
                has_trainable_rollout_logprobs = False

    return _GroupFacts(
        physical_count=len(final_indices),
        trainable_count=sum(any(bool(token) for token in loss_mask) for loss_mask in loss_masks),
        baseline_contributor_count=baseline_contributor_count,
        has_rollout_logprobs=has_trainable_rollout_logprobs,
    )


def group_is_fully_excluded_from_training(trajectory_batch: Mapping[str, object]) -> bool:
    """Return whether a group contributes neither loss tokens nor a group baseline."""
    facts = _inspect_group(_BatchGroup(trajectory_batch))
    return facts.trainable_count == 0 and facts.baseline_contributor_count == 0


PROBABILITY_TOLERANCE = 1e-4


def validate_response_topk(batch: Mapping[str, object], width: int | None) -> None:
    """Require one full-width row of sampler evidence per response token.

    Training candidates are the sampler's highest-scoring tokens. Masked
    tokens keep their offsets but need no valid scores.
    """
    if not isinstance(width, int) or isinstance(width, bool) or width <= 0:
        raise ValueError("candidate scoring requires a positive integer width")
    responses = batch["response_ids"]
    count = len(responses)
    indices = _aligned_sequence(batch, "student_topk_indices", count)
    scores = _aligned_sequence(batch, "behavior_topk_logprobs", count)
    masks = _aligned_sequence(batch, "loss_masks", count)
    sampled = _aligned_sequence(batch, "rollout_logprobs", count)
    available = _aligned_sequence(batch, ROLLOUT_LOGPROBS_AVAILABLE_KEY, count)
    if indices is None or scores is None or masks is None:
        raise ValueError("student-selected scoring requires rollout top-K indices, behavior scores and loss masks")
    for row, tokens in enumerate(responses):
        ids, values = indices[row], scores[row]
        if not isinstance(ids, np.ndarray) or not isinstance(values, np.ndarray):
            raise ValueError("candidate IDs and scores must be arrays")
        if ids.shape != (len(tokens), width) or values.shape != ids.shape:
            raise ValueError("candidate width and response length must match the training request")
        if ids.dtype.kind not in "iu" or not np.can_cast(ids.dtype, np.int64) or values.dtype.kind not in "iuf":
            raise ValueError("candidate rows require integer token IDs and numeric scores")
        mask = np.asarray(masks[row])
        if mask.shape != (len(tokens),) or not np.isin(mask, (0, 1)).all():
            raise ValueError("student-selected loss masks must align with response tokens")
        # Keep temporary arrays, especially the sort, to one response.
        active = mask.astype(bool)
        ids = ids[active]
        values = values[active].astype(np.float32, copy=False)
        ordered = np.sort(ids, axis=-1)
        if (ids < 0).any() or (ordered[:, 1:] == ordered[:, :-1]).any():
            raise ValueError("trainable candidate IDs must be nonnegative and unique")
        if not _valid_logprobs(values):
            raise ValueError("trainable candidate scores must be finite and nonpositive")
        mass = np.exp(values).sum(-1)
        if sampled is not None and (available is None or available[row]):
            chosen = _sampled_scores(np.asarray(sampled[row]), active, row)
            if not _valid_logprobs(chosen):
                raise ValueError("sampled scores must be finite and nonpositive")
            matches = ids == np.asarray(tokens)[active, None]
            rows, cols = np.nonzero(matches)
            if not np.allclose(values[rows, cols], chosen[rows], rtol=0, atol=PROBABILITY_TOLERANCE):
                raise ValueError("behavior top-k and sampled scores disagree for the same token IDs")

            # Training rows hold the sampler's actual top K. Count a sampled token outside that set once.
            omitted = ~matches.any(axis=1)
            if (omitted & (chosen > values.min(axis=1) + PROBABILITY_TOLERANCE)).any():
                raise ValueError("sampled token outside the top K outranks a candidate")
            mass[omitted] += np.exp(chosen[omitted])
        if (mass > 1 + PROBABILITY_TOLERANCE).any():
            raise ValueError("candidate and sampled probabilities exceed unit mass")


class GroupAdmissionPolicy:
    """Check a completed group's content against the run's training contract.

    Staleness depends on when a group is read, so the rollout buffer checks it separately.
    """

    def __init__(
        self,
        invariant: GroupAdvantageInvariant,
        *,
        rollout_logprobs_required: bool,
        student_topk_width: int | None = None,
    ) -> None:
        self.invariant = invariant
        self.rollout_logprobs_required = rollout_logprobs_required
        self.student_topk_width = student_topk_width

    def evaluate(self, group: GeneratedGroup) -> AdmissionDecision:
        facts = _inspect_group(group)
        rejections = []
        if facts.trainable_count == 0:
            rejections.append(AdmissionRejection.FULLY_MASKED)
        if (
            self.invariant.kind is not GroupAdvantageKind.NONE
            and facts.physical_count != self.invariant.physical_group_size
        ):
            rejections.append(AdmissionRejection.PHYSICAL_GROUP_SIZE)
        if (
            self.invariant.kind is GroupAdvantageKind.MINIMUM_BASELINE_ELIGIBLE
            and facts.baseline_contributor_count < self.invariant.minimum_group_size
        ):
            rejections.append(AdmissionRejection.BELOW_MINIMUM_GROUP_SIZE)
        if self.rollout_logprobs_required and facts.trainable_count > 0 and not facts.has_rollout_logprobs:
            rejections.append(AdmissionRejection.MISSING_ROLLOUT_LOGPROBS)
        validation_error = None
        if self.student_topk_width is not None and facts.trainable_count > 0:
            try:
                validate_response_topk(group.trajectory_batch, self.student_topk_width)
            except ValueError as error:
                validation_error = str(error)
                logger.warning("Rejected rollout candidates: {}", validation_error)
                rejections.append(AdmissionRejection.MISSING_BEHAVIOR_TOPK)
        return AdmissionDecision(tuple(rejections), validation_error=validation_error)

    def evaluate_batch(
        self,
        trajectory_batch: Mapping[str, object],
        uids: Sequence[str],
    ) -> tuple[BatchGroupAdmission, ...]:
        """Evaluate each UID group in a concatenated trajectory batch."""
        response_ids = trajectory_batch.get("response_ids")
        if not isinstance(response_ids, Sequence) or isinstance(response_ids, (str, bytes)):
            raise ValueError("response_ids must be a sequence")
        if len(response_ids) != len(uids):
            raise ValueError(f"uids must have one entry per response row, got {len(uids)} and {len(response_ids)}")

        grouped_indices: dict[str, list[int]] = {}
        for row_index, uid in enumerate(uids):
            grouped_indices.setdefault(uid, []).append(row_index)

        aligned_keys = (
            "response_ids",
            "loss_masks",
            "exclude_from_baseline",
            "rollout_logprobs",
            ROLLOUT_LOGPROBS_AVAILABLE_KEY,
            "is_last_step",
            "student_topk_indices",
            "behavior_topk_logprobs",
        )
        admissions = []
        for uid, indices in grouped_indices.items():
            group_batch = {}
            for key in aligned_keys:
                value = _aligned_sequence(trajectory_batch, key, len(response_ids))
                if value is not None:
                    group_batch[key] = [value[index] for index in indices]
            decision = self.evaluate(_BatchGroup(group_batch))
            is_last_step = group_batch.get("is_last_step")
            admissions.append(
                BatchGroupAdmission(
                    uid=uid,
                    row_indices=tuple(indices),
                    decision=decision,
                    physical_count=len(indices) if is_last_step is None else sum(bool(last) for last in is_last_step),
                )
            )
        return tuple(admissions)


def resolve_group_advantage_invariant(
    *,
    advantage_estimator: str,
    physical_group_size: int,
    minimum_group_size: int | None,
    contract: GroupAdvantageContract | None = None,
) -> GroupAdvantageInvariant:
    """Resolve registry metadata and user input into one validated run invariant."""
    if contract is None:
        # Local import breaks the package cycle through skyrl_train.utils.__init__.
        from skyrl_train.utils.algorithm_registry import AdvantageEstimatorRegistry  # noqa: PLC0415

        contract = AdvantageEstimatorRegistry.group_contract(advantage_estimator)
    if isinstance(contract, MinimumBaselineEligibleGroup):
        if isinstance(minimum_group_size, bool) or not isinstance(minimum_group_size, int):
            raise ValueError(f"advantage estimator '{advantage_estimator}' requires integer group_advantage_min_size")
        return GroupAdvantageInvariant.minimum_baseline_eligible(
            physical_group_size=physical_group_size,
            minimum_group_size=minimum_group_size,
        )
    if minimum_group_size is not None:
        raise ValueError(
            f"advantage estimator '{advantage_estimator}' does not use group_advantage_min_size; set it to null"
        )
    if isinstance(contract, ExactPhysicalGroup):
        return GroupAdvantageInvariant.exact_physical(physical_group_size=physical_group_size)
    if isinstance(contract, NoGroupAdvantage):
        return GroupAdvantageInvariant.no_group_advantage(physical_group_size=physical_group_size)
    raise TypeError(f"unsupported group advantage contract: {type(contract).__name__}")


def assert_training_groups_eligible(
    trajectory_batch: Mapping[str, object],
    uids: Sequence[str],
    invariant: GroupAdvantageInvariant,
) -> None:
    """Fail when a synchronous or async training batch violates its group contract."""
    policy = GroupAdmissionPolicy(invariant, rollout_logprobs_required=False)
    for admission in policy.evaluate_batch(trajectory_batch, uids):
        if not admission.decision.accepted:
            raise TrainingGroupInvariantError(
                uid=admission.uid,
                decision=admission.decision,
                physical_count=admission.physical_count,
                expected_physical_count=invariant.physical_group_size,
                row_indices=admission.row_indices,
            )
