# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The authored request budget and its launch-side token limits."""

from typing import Annotated, Self

from pydantic import Field, PositiveInt, model_validator

from .model import Section, _Unset, unset_field


class ContextBudget(Section):
    """Reserve a complete response within one rollout request window."""

    request_window_tokens: PositiveInt
    serving_window_tokens: PositiveInt = unset_field()
    max_new_tokens_per_turn: PositiveInt
    max_turns: PositiveInt
    response_reserve_tokens: PositiveInt = unset_field()
    """Minimum response space required after the prompt.

    Set when single-turn reasoning must use the whole window: the response cap
    becomes the serving window minus this reserve instead of the per-turn
    budget. The runtime clamps every request to the window left after its
    prompt, so multi-turn conversations still fit; the driver rejects a prompt
    that leaves less than this response reserve.
    """
    generated_budget_fraction: Annotated[int | float, Field(gt=0, le=1)] = 0.5
    overlong_cache_fraction: Annotated[int | float, Field(ge=0, le=1)] = 0.25

    @model_validator(mode="after")
    def _response_fits(self) -> Self:
        if self.request_window_tokens <= self.max_new_tokens_per_turn:
            raise ValueError("request_window_tokens must exceed max_new_tokens_per_turn")
        if self.effective_serving_window_tokens < self.request_window_tokens:
            raise ValueError("serving_window_tokens must cover the complete request_window_tokens")
        if self.response_reserve_set and self.response_reserve_tokens >= self.effective_serving_window_tokens:
            raise ValueError("response_reserve_tokens must leave room for a response")
        return self

    @property
    def response_reserve_set(self) -> bool:
        return "response_reserve_tokens" in self.model_fields_set and self.response_reserve_tokens != _Unset.VALUE

    @property
    def effective_serving_window_tokens(self) -> int:
        if "serving_window_tokens" in self.model_fields_set:
            return self.serving_window_tokens
        return self.request_window_tokens

    @property
    def single_turn_response_tokens(self) -> int | None:
        """The derived single-turn response cap, or None when the per-turn budget is the cap."""
        if not self.response_reserve_set:
            return None
        return self.effective_serving_window_tokens - self.response_reserve_tokens

    @property
    def max_input_tokens(self) -> int:
        return self.request_window_tokens - self.max_new_tokens_per_turn

    @property
    def generated_tokens_per_trajectory(self) -> int:
        if self.max_turns == 1:
            return self.single_turn_response_tokens or self.max_new_tokens_per_turn
        return max(1, int(self.request_window_tokens * self.generated_budget_fraction))

    @property
    def overlong_cache_tokens(self) -> int:
        return int(self.generated_tokens_per_trajectory * self.overlong_cache_fraction)

    def derived_values(self) -> dict[str, int]:
        return {
            "trainer.max_prompt_length": self.max_input_tokens,
            "generator.max_input_length": self.max_input_tokens,
            "generator.max_turns": self.max_turns,
            "generator.response_reserve_tokens": (
                self.response_reserve_tokens if self.response_reserve_set else self.max_new_tokens_per_turn
            ),
            "generator.sampling_params.max_generate_length": (
                self.single_turn_response_tokens or self.max_new_tokens_per_turn
            ),
            "generator.engine_init_kwargs.max_model_len": self.effective_serving_window_tokens,
            "generator.trajectory_reward_shaping.overlong.l_max": self.generated_tokens_per_trajectory,
            "generator.trajectory_reward_shaping.overlong.l_cache": self.overlong_cache_tokens,
            "environment.task_sessions.session.max_turns": self.max_turns,
        }
