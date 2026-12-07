from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Dict, List, Literal, NotRequired, Optional, TypedDict, Union

import numpy as np
from rigging.task_errors import ErrorIdentity

from skyrl_gym.verification import VerificationResult
from verifyit.closure_compiler import StructuralViolation
from taskcompendium.grading_result import Outcome
from skyrl_train.distillation import PreparedTeacherInput, TeacherEvidenceBatch
from skyrl_train.inference_engines.base import ConversationType
from skyrl_train.task_inputs import TaskInput, TrajectoryMetadata, task_messages
from collections.abc import Sequence
from dataclasses import replace

TrainingPhase = Literal["train", "eval"]
REWARD_SHAPING_COMPONENT_NAMES = (
    "passthrough",
    "non_termination",
    "overlong",
    "successful_length",
    "reasoning_span",
    "loop_judge",
    "loop",
)
ROUTED_EXPERTS_KEY = "routed_experts"
RESPONSE_POLICY_STEPS_KEY = "response_policy_steps"
RESPONSE_SPAN_TAGS_KEY = "response_span_tags"
ERROR_IDENTITIES_KEY = "error_identities"
JUDGE_TIMEOUT_LOSS_MASKS_KEY = "judge_timeout_loss_masks"


class TokenProvenance(StrEnum):
    """How response token IDs were obtained from a model transport."""

    ENGINE = "engine"
    RECONSTRUCTED = "reconstructed"


@dataclass
class TrajectoryID:
    instance_id: str
    repetition_id: int

    def to_string(self) -> str:
        return f"{self.instance_id}_{self.repetition_id}"


@dataclass
class BatchMetadata:
    global_step: int | None
    training_phase: TrainingPhase
    evaluation: str | None = None
    rollout_group_id: str | None = None


@dataclass(frozen=True)
class TaskRequestBatch:
    rows: tuple[TaskInput, ...]
    sampling_params: dict[str, Any] | None = None
    trajectory_ids: tuple[TrajectoryID, ...] | None = None
    batch_metadata: BatchMetadata | None = None

    @property
    def metadata(self) -> tuple[TrajectoryMetadata, ...]:
        return tuple(row.metadata for row in self.rows)

    @property
    def public_prompts(self) -> tuple[ConversationType, ...]:
        return tuple(task_messages(row.spec) for row in self.rows)


@dataclass(frozen=True)
class PreferenceRequestBatch:
    prompts: tuple[ConversationType | list[int], ...]
    preferences: tuple[dict[str, Any], ...]
    metadata: tuple[TrajectoryMetadata, ...]
    sampling_params: dict[str, Any] | None = None
    trajectory_ids: tuple[TrajectoryID, ...] | None = None
    batch_metadata: BatchMetadata | None = None

    @property
    def public_prompts(self) -> tuple[ConversationType | list[int], ...]:
        return self.prompts


TrajectoryRequestBatch = TaskRequestBatch | PreferenceRequestBatch


class RewardShapingComponents(TypedDict):
    loop_judge: NotRequired[float]
    passthrough: float
    non_termination: float
    overlong: float
    successful_length: float
    reasoning_span: float
    loop: float


class RewardShapingLoopSpan(TypedDict):
    start: int
    end: int


class VerifierTestRecord(TypedDict):
    record_id: str
    trial_id: TrajectoryID
    test_id: str
    outcome: str
    output: str


class VerifierTestCollection(TypedDict):
    parser: Optional[str]
    complete: bool
    tests: List[VerifierTestRecord]


class TrajectoryBatch(TypedDict):
    """Normalized output shared by trajectory runners and trainer consumers.

    Raw outcomes remain separate from optimization rewards. Optional diagnostic
    channels are absent unless their corresponding feature is active.
    ``env_metrics`` and ``env_classes`` are present together or both absent;
    when present, each has one entry per trajectory row.
    """

    prompt_token_ids: List[List[int]]
    response_ids: List[List[int]]
    data_sources: Optional[List[str | None]]
    rewards: Union[List[float], List[List[float]]]
    unshaped_rewards: Optional[List[float]]
    unshaped_reward_available: Optional[List[bool]]
    reward_shaping_components: Optional[List[RewardShapingComponents]]
    reward_shaping_loop_spans: Optional[List[List[RewardShapingLoopSpan]]]
    # Per row, whether the widened loop-detector family fired on that final row (diagnostic; charged only on failed rows).
    reward_shaping_loop_family_hits: Optional[List[bool]]
    loop_advantages: Optional[List[List[float]]]
    # Malformed reasoning turns per row, and the response positions of those located on a marker token.
    reasoning_span_violations: NotRequired[List[int]]
    reasoning_span_violation_tokens: NotRequired[List[List[int]]]
    # Per row, the total reasoning-span penalty charged to marker tokens in ``loop_advantages``.
    reasoning_span_token_penalties: NotRequired[List[float]]
    closure_violations: NotRequired[list[list[StructuralViolation]]]
    closure_advantages: NotRequired[list[list[float]]]
    reward_shaping_versions: Optional[List[int]]
    verification_results: List[Optional[VerificationResult]]
    evidence_messages: List[Optional[list[dict[str, Any]]]]
    verifier_tests: Optional[List[Optional[VerifierTestCollection]]]
    loss_masks: List[List[int]]
    # Per row, a masked AgentTimeoutError's restore mask. Empty masks are judged
    # but cannot train; None excludes other rows from timeout judging.
    judge_timeout_loss_masks: NotRequired[List[List[int] | None]]
    stop_reasons: Optional[List[str]]
    error_identities: NotRequired[list[ErrorIdentity | None]]
    exception_types: Optional[List[Optional[str]]]
    error_treatments: Optional[List[Optional[str]]]
    server_errors: Optional[List[Optional[Dict[str, Any]]]]
    # Per row, the [start, end) response-token span of each model turn's own sampled
    # tokens, aligned with that row's trailing assistant messages. Observation tokens
    # between turns sit outside every span.
    response_turn_spans: NotRequired[List[List[tuple[int, int]]]]
    rollout_metrics: Optional[Dict[str, Any]]
    env_metrics: NotRequired[List[Dict[str, Any]]]
    env_classes: NotRequired[List[str]]
    rollout_logprobs: Optional[List[np.ndarray]]
    student_topk_indices: Optional[List[np.ndarray]]
    behavior_topk_logprobs: Optional[List[np.ndarray]]
    rollout_routed_experts: Optional[List[np.ndarray]]
    rollout_policy_steps: Optional[List[np.ndarray]]
    teacher_evidence: Optional[TeacherEvidenceBatch]
    distillation: Optional[PreparedTeacherInput]
    token_level_shaping: Optional[List[List[float]]]
    response_span_tags: Optional[List[List[int]]]
    trajectory_ids: Optional[List[TrajectoryID]]
    teacher_route_keys: Optional[List[str]]
    is_last_step: Optional[List[bool]]
    exclude_from_baseline: Optional[List[bool]]
    # DPO pairing evidence: +1 chosen / -1 rejected per row, emitted as adjacent pairs.
    pair_roles: NotRequired[List[int]]
    task_ids: NotRequired[List[str]]
    task_outcomes: NotRequired[List[Outcome]]
    rollout_ids: NotRequired[list[str | None]]


@dataclass(frozen=True)
class BatchFields:
    """Whole-batch channel presence and geometry used by every row slice."""

    present: frozenset[str]
    first_group_list_fields: tuple[str, ...]
    route_geometry: tuple[int, int, np.dtype] | None
    token_rewards: bool

    def without_routes(self) -> "BatchFields":
        return replace(
            self,
            present=self.present - {"rollout_routed_experts"},
            first_group_list_fields=tuple(
                key for key in self.first_group_list_fields if key != "rollout_routed_experts"
            ),
            route_geometry=None,
        )

    @classmethod
    def from_batch(cls, batch: TrajectoryBatch) -> "BatchFields":
        """Describe field presence and the first captured route geometry of one group."""
        geometry = next(
            (
                (*row.shape[1:], row.dtype)
                for row in batch.get("rollout_routed_experts") or ()
                if row is not None and row.ndim == 3
            ),
            None,
        )
        return cls(
            present=frozenset(key for key, value in batch.items() if value is not None),
            first_group_list_fields=tuple(key for key, value in batch.items() if isinstance(value, list)),
            route_geometry=geometry,
            token_rewards=any(isinstance(reward, list) for reward in batch["rewards"]),
        )

    @classmethod
    def from_groups(cls, groups: Sequence["BatchFields"]) -> "BatchFields":
        """Combine ordered group descriptors using the first group's list-field policy."""
        present = frozenset(key for group in groups for key in group.present)
        if "unshaped_rewards" in present and any("unshaped_rewards" not in group.present for group in groups):
            present = present | {"unshaped_reward_available"}
        return cls(
            present=present,
            first_group_list_fields=groups[0].first_group_list_fields,
            route_geometry=next((group.route_geometry for group in groups if group.route_geometry is not None), None),
            token_rewards=any(group.token_rewards for group in groups),
        )
