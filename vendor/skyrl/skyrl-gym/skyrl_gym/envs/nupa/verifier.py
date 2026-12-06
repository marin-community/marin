"""Source-backed verifier for NUPA-Loose representation-sensitive grading."""

from __future__ import annotations

from dataclasses import dataclass

from rltypes.grading import GradeResult, Outcome
from rltypes.rollouts import ModelTurn
from taskcompendium.importers.evalchemy.scorers.nupa import grade_nupa_answer
from verifyit.grade import Status

from skyrl_gym.envs.nupa.answers import parse_ground_truth


@dataclass(frozen=True)
class NUPAVerifier:
    """Grade a response with the NUPA5K-Loose exact-match metric.

    Reward is the eval's primary metric (``exact_match``); the eval's remaining
    per-sample metrics ride along as diagnostics.
    """

    ground_truth: str

    def verify(self, turn: ModelTurn) -> GradeResult:
        answer, answer_format = parse_ground_truth(self.ground_truth)
        verdict = grade_nupa_answer(
            turn.text,
            answer,
            answer_format,
        )
        if verdict.status is not Status.SCORED:
            return GradeResult(
                Outcome.INFRA_ERROR,
                None,
                "invalid NUPA ground truth",
                diagnostics={"reason": verdict.detail.get("reason")},
            )
        return GradeResult(
            Outcome.GRADED,
            verdict.reward,
            passed=verdict.reward > 0,
            diagnostics={"prediction": verdict.detail.get("extracted"), **verdict.detail["metrics"]},
        )
