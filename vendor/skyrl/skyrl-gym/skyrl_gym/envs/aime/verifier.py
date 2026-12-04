from __future__ import annotations

from dataclasses import dataclass

from rltypes.grading import GradeResult, Outcome
from rltypes.rollouts import ModelTurn

from skyrl_gym.envs.aime.utils import compute_length_penalty, verify
from skyrl_gym.verification import RewardResult


@dataclass(frozen=True)
class AIMEVerifier:
    """Verify an AIME response and report evaluation-budget diagnostics."""

    ground_truth: str
    evaluation_token_budget: int = 8192
    strict_box_verify: bool = False

    def __post_init__(self) -> None:
        if self.evaluation_token_budget <= 0:
            raise ValueError("evaluation_token_budget must be positive")

    def verify(self, turn: ModelTurn) -> GradeResult:
        response = turn.text or ""
        correct, prediction = verify(response[-300:], self.ground_truth, self.strict_box_verify)
        generated_tokens = len(turn.response_token_ids) if turn.response_token_ids else None
        over_budget = generated_tokens is not None and generated_tokens > self.evaluation_token_budget
        parseable_answer = prediction is not None and str(prediction).strip() not in {"", "[INVALID]"}
        return GradeResult(
            Outcome.GRADED,
            1.0 if correct else -1.0,
            passed=bool(correct),
            diagnostics={
                "prediction": prediction,
                "generated_token_count": generated_tokens,
                "evaluation_token_budget": self.evaluation_token_budget,
                "over_evaluation_budget": over_budget,
                "parseable_answer": parseable_answer,
                "answered_within_evaluation_budget": parseable_answer and not over_budget,
            },
        )


@dataclass(frozen=True)
class AIMERewardPolicy:
    """Map an AIME verdict and its evidence to the configured optimization reward."""

    length_penalty_weight: float = 0.0
    target_length: int = 0
    max_generation_tokens: int = 0
    truncated_penalty: float = -2.0
    min_response_length: int = 16

    def evaluate(
        self,
        turn: ModelTurn,
        grade: GradeResult,
    ) -> tuple[RewardResult, dict[str, object]]:
        if grade.reward is None or grade.passed is None:
            raise ValueError("AIME reward policy requires a verified correctness verdict")
        generation_budget = self.max_generation_tokens or turn.generation_token_budget or 0
        reward, diagnostics = compute_length_penalty(
            correct=grade.passed,
            response_length=len(turn.response_token_ids),
            truncated=turn.stop_reason == "length",
            length_penalty_weight=self.length_penalty_weight,
            target_length=self.target_length,
            max_gen_length=generation_budget,
            truncated_penalty=self.truncated_penalty,
            min_response_length=self.min_response_length,
        )
        return (
            RewardResult(
                unshaped_reward=grade.reward,
                optimization_reward=reward,
                components={} if reward == grade.reward else {"length": reward - grade.reward},
            ),
            diagnostics,
        )
