# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Detect numeric reward contracts that discard a structured verifier verdict."""

from dataclasses import dataclass

from taskcompendium.grading import parse_grade_result
from taskcompendium.grading_result import Outcome
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import FileReward, RewardFile, RewardFileFormat, ScriptGrader, TaskSpec
from taskcompendium.pipeline.repair_records import RepairFinding

REPAIR_ID = "script.dropped-verifier-verdict"
REPAIR_VERSION = "1"

NUMERIC_REWARD = RewardFile(path="/logs/verifier/reward.txt", format=RewardFileFormat.NUMBER)
STRUCTURED_VERDICT = RewardFile(path="/logs/verifier/verdict.json", format=RewardFileFormat.VERDICT_JSON)


@dataclass(frozen=True)
class RewardFileObservation:
    """Files freshly written by one verifier run on the digest-pinned input task.

    The caller captures both files from the verifier machine. A saved reward or
    rollout verdict alone does not prove the companion file exists.
    """

    input_sha256: str
    exit_code: int | None
    numeric_reward: bytes
    structured_verdict: bytes


def has_numeric_only_verifier_reward(task: TaskSpec) -> bool:
    """Cheap prefilter; this contract alone does not establish lost evidence."""
    grader = task.grader
    return (
        isinstance(grader, ScriptGrader)
        and isinstance(grader.reward, FileReward)
        and grader.reward.files == (NUMERIC_REWARD,)
    )


def detect_dropped_verifier_verdict(task: TaskSpec, observed: RewardFileObservation) -> RepairFinding | None:
    """Find scored, agreeing rewards where the numeric path discarded nonempty detail."""
    if not has_numeric_only_verifier_reward(task) or observed.exit_code != 0:
        return None
    task_sha256 = canonical_sha256(task.model_dump(mode="json"))
    if observed.input_sha256 != task_sha256:
        return None
    try:
        numeric = float(observed.numeric_reward.decode())
    except (UnicodeDecodeError, ValueError):
        return None
    verdict = parse_grade_result(None, observed.structured_verdict)
    if verdict.status != Outcome.GRADED or verdict.reward != numeric or not verdict.detail:
        return None
    return _finding(task, task_sha256)


def _finding(task: TaskSpec, task_sha256: str) -> RepairFinding:
    return RepairFinding(
        repair_id=REPAIR_ID,
        repair_version=REPAIR_VERSION,
        defect="numeric_reward_discards_structured_detail",
        source=task.source,
        input_sha256=task_sha256,
    )


def with_structured_reward(task: TaskSpec, finding: RepairFinding) -> TaskSpec:
    """Build an unverified candidate that changes only the configured reward file."""
    if finding != _finding(task, canonical_sha256(task.model_dump(mode="json"))):
        raise ValueError("Verdict finding does not match the current task")
    if not has_numeric_only_verifier_reward(task):
        raise ValueError("Expected a numeric-only script reward")
    grader = task.grader
    assert isinstance(grader, ScriptGrader) and isinstance(grader.reward, FileReward)
    reward = grader.reward.model_copy(update={"files": (STRUCTURED_VERDICT,)})
    return task.model_copy(update={"grader": grader.model_copy(update={"reward": reward})})
