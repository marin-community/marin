# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared execution limits for rollout and evaluation attempts."""

from pydantic import BaseModel, ConfigDict, Field


class ExecutionLimits(BaseModel):
    """Turn, token, and time limits for one rollout or evaluation attempt. ``None`` sets no limit.

    ``max_total_tokens`` stops model requests when the tokens spent, plus the known part of the next
    prompt, reach the threshold. ``total_turn_timeout`` is the agent's time budget (reaching it ends
    the episode, which is still graded). ``attempt_timeout`` is the infrastructure backstop (an
    expired attempt is an infrastructure failure, retried on resume).
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    max_turns: int | None = Field(default=None, gt=0)
    max_total_tokens: int | None = Field(default=None, gt=0)
    model_turn_timeout: float | None = Field(default=None, gt=0)
    tool_turn_timeout: float | None = Field(default=None, gt=0)
    total_turn_timeout: float | None = Field(default=None, gt=0)
    verifier_timeout: float | None = Field(default=None, gt=0)
    attempt_timeout: float | None = Field(default=None, gt=0)
    cleanup_timeout: float | None = Field(default=None, gt=0)

    def override(self, other: "ExecutionLimits") -> "ExecutionLimits":
        """Apply every non-None limit from ``other`` onto ``self``."""
        updates = {name: value for name, value in other.__dict__.items() if value is not None}
        return self.model_copy(update=updates)

    def check_backstop(self) -> "ExecutionLimits":
        """Verify that ``attempt_timeout`` exceeds ``total_turn_timeout + verifier_timeout`` when all are set."""
        agent, verifier, attempt = self.total_turn_timeout, self.verifier_timeout, self.attempt_timeout
        if agent is not None and verifier is not None and attempt is not None and agent + verifier >= attempt:
            raise ValueError("The attempt timeout must exceed the agent and verifier timeouts")
        return self
