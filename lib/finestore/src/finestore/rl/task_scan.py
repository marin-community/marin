# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from finestore.reader import ReadView
from finestore.rl.rollouts import ROLLOUT_ATTEMPTS_TABLE, GradeStatus, RolloutOutcome

SCAN_EVALUATION = "scan"
SCAN_LOOP_METRIC = "scan/loop_hit"
# Stop reasons defined by rolloutengine/models.py.
_LIMIT_STOPS = {"length", "repetition", "repeat_stall", "max_turns", "total_turn_timeout", "budget_reached"}


class ScanVerdict(StrEnum):
    NO_VALID_ROLLOUT = "no_valid_rollout"
    UNFINISHED = "unfinished"
    ALWAYS_LIMITED = "always_limited"
    SAME_REWARD = "same_reward"
    MIXED = "mixed"


@dataclass(frozen=True)
class ScanRollout:
    outcome: RolloutOutcome
    stop_reason: str
    loop_hit: bool = False

    @property
    def valid(self) -> bool:
        return self.outcome.status in (GradeStatus.GRADED, GradeStatus.SUBMISSION_FAILURE, GradeStatus.INVALID_TASK)

    @property
    def hit_limit(self) -> bool:
        return self.stop_reason in _LIMIT_STOPS

    @property
    def failed_by_limit(self) -> bool:
        return (self.outcome.reward or 0) <= 0 and (self.outcome.status != GradeStatus.GRADED or self.hit_limit)


def scan_progress(rollouts: Sequence[ScanRollout], stages: tuple[int, ...]) -> tuple[ScanVerdict, int]:
    """Return the verdict and remaining valid rollouts to the next stage."""
    valid = [row for row in rollouts if row.valid]
    count = len(valid)
    if not count:
        return ScanVerdict.NO_VALID_ROLLOUT, stages[0]
    if count < stages[0]:
        return ScanVerdict.UNFINISHED, stages[0] - count
    if all(row.failed_by_limit for row in valid):
        return ScanVerdict.ALWAYS_LIMITED, 0
    if count >= stages[1] and len({row.outcome.reward or 0 for row in valid}) == 1:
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
        columns=("task_id", "task_digest", "outcome", "stop_reason", "metrics"),
        where=[("evaluation", "==", SCAN_EVALUATION)],
    ):
        if digest := row.get("task_digest"):
            loop_hit = any(metric["name"] == SCAN_LOOP_METRIC and metric["value"] for metric in row.get("metrics") or ())
            result[row["task_id"], digest].append(
                ScanRollout(RolloutOutcome.model_validate(row["outcome"]), row["stop_reason"], loop_hit)
            )
    return dict(result)
