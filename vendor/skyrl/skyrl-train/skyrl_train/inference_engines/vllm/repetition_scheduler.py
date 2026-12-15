# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stop sustained repetition in vLLM's sampled completion stream."""

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.request import Request, RequestStatus

from skyrl_train.inference_engines.repetition import CHECK_REPETITION, MIN_REPEAT_TOKENS, has_repeating_suffix

CHECK_INTERVAL = 64


class RepetitionStoppingScheduler(AsyncScheduler):
    """Check sampled suffixes when an async decoding batch crosses a check boundary."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.scheduler_config.async_scheduling:
            raise ValueError("RepetitionStoppingScheduler requires vLLM async scheduling")
        minimum = self.vllm_config.additional_config.get("min_repeat_tokens", MIN_REPEAT_TOKENS)
        if not isinstance(minimum, int) or isinstance(minimum, bool) or minimum < 1:
            raise ValueError("additional_config.min_repeat_tokens must be a positive integer")
        self.min_repeat_tokens = minimum

    def _update_request_with_output(
        self, request: Request, new_token_ids: list[int], is_stale: bool = False
    ) -> tuple[list[int], bool]:
        new_token_ids, stopped = super()._update_request_with_output(request, new_token_ids, is_stale)
        end = request.num_output_tokens
        # One speculative batch can cross a check boundary.
        if (
            not stopped
            and end >= self.min_repeat_tokens
            and (end - len(new_token_ids)) // CHECK_INTERVAL < end // CHECK_INTERVAL
            and request.sampling_params is not None
            and end >= request.sampling_params.min_tokens
            and (request.sampling_params.extra_args or {}).get(CHECK_REPETITION, True)
            and has_repeating_suffix(request.output_token_ids, min_repeat_tokens=self.min_repeat_tokens)
        ):
            request.status = RequestStatus.FINISHED_REPETITION
            stopped = True
        return new_token_ids, stopped
