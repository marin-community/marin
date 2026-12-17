# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from finestore.reader import ReadView
from finestore.rl.rollouts import ROLLOUT_ATTEMPTS_TABLE, GradeStatus, RolloutOutcome

SCAN_EVALUATION = "scan"
_LIMIT_STOPS = {"length", "repetition", "repeat_stall", "max_turns", "total_turn_timeout", "budget_reached"}


class ScanVerdict(StrEnum):
    NO_VALID_ROLLOUT = "no_valid_rollout"
    UNFINISHED = "unfinished"
    ALL_PATHOLOGICAL = "all_pathological"
    SAME_REWARD = "same_reward"
    MIXED = "mixed"


@dataclass(frozen=True)
class ScanRollout:
    outcome: RolloutOutcome
    stop_reason: str
    loop_hit: bool | None = None

    @property
    def valid(self) -> bool:
        return self.outcome.status in (GradeStatus.GRADED, GradeStatus.SUBMISSION_FAILURE, GradeStatus.INVALID_TASK)

    @property
    def hit_limit(self) -> bool:
        return self.stop_reason in _LIMIT_STOPS

    @property
    def reward(self) -> float:
        return self.outcome.reward or 0.0

    @property
    def pathological(self) -> bool:
        return self.reward <= 0 and (self.outcome.status != GradeStatus.GRADED or self.hit_limit)


def scan_progress(rollouts: Sequence[ScanRollout], stages: tuple[int, ...]) -> tuple[ScanVerdict, int]:
    """Return the verdict and remaining valid rollouts to the next stage."""
    valid = [row for row in rollouts if row.valid]
    count = len(valid)
    if not count:
        return ScanVerdict.NO_VALID_ROLLOUT, stages[0]
    if count < stages[0]:
        return ScanVerdict.UNFINISHED, stages[0] - count
    if all(row.pathological for row in valid):
        return ScanVerdict.ALL_PATHOLOGICAL, 0
    if count >= stages[1] and len({row.reward for row in valid}) == 1:
        return ScanVerdict.SAME_REWARD, 0
    for target in stages:
        if count < target:
            return ScanVerdict.UNFINISHED, target - count
    return ScanVerdict.MIXED, 0


def read_scan_rollouts(root: str) -> dict[tuple[str, str], list[ScanRollout]]:
    """Read rollout facts across attempts, grouped by task and content identity."""
    result = defaultdict(list)
    for row in ReadView(root).iter_rows(
        ROLLOUT_ATTEMPTS_TABLE,
        columns=("task_id", "task_digest", "outcome", "stop_reason", "loop_hit"),
        where=[("evaluation", "==", SCAN_EVALUATION)],
    ):
        if digest := row.get("task_digest"):
            result[row["task_id"], digest].append(
                ScanRollout(RolloutOutcome.model_validate(row["outcome"]), row["stop_reason"], row.get("loop_hit"))
            )
    return dict(result)


def scan_rollout_counts(root: str) -> Counter[str]:
    """Count archived scan rollouts by attempt."""
    rows = ReadView(root).iter_rows(
        ROLLOUT_ATTEMPTS_TABLE, columns=("attempt_id",), where=[("evaluation", "==", SCAN_EVALUATION)]
    )
    return Counter(row["attempt_id"] for row in rows)
