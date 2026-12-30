# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Versioned request defaults for evaluation judges."""

import hashlib

from verifyit.spec import JudgeCompletionPolicy, JudgeSamplingParams, JudgeSpec, render_spec


def eval_reasoning_judge() -> JudgeSpec:
    """Create an evaluation preset for the launcher-selected judge deployment."""
    # December DeepSeek completion maxima were 31,974 on FACTS Grounding and 30,513
    # on FrontierScience Research. GLM exhausted 32K on PHYSICS-Verified:
    # https://github.com/marin-community/marin/pull/11820
    return JudgeSpec(
        max_completion_tokens=32_768,
        incomplete_retry_tokens=65_536,
        strip_reasoning_blocks=True,
        completion_policy=JudgeCompletionPolicy.COMPLETED_TEXT,
        request_timeout=300,
        transport_attempts=3,
        transport_budget=900,
        # On AnswerBench, greedy GLM still exhausted 65K tokens:
        # https://github.com/marin-community/marin/pull/13984
        sampling=JudgeSamplingParams(),
        label_scan="lines",
    )


EVAL_REASONING_JUDGE_REVISION = (
    "eval-reasoning-v1-" + hashlib.sha256(render_spec(eval_reasoning_judge()).encode()).hexdigest()[:12]
)
