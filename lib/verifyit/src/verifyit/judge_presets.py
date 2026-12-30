# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Versioned request defaults for evaluation judges."""

import hashlib

from verifyit.spec import JudgeCompletionPolicy, JudgeSamplingParams, JudgeSpec, render_spec

# December DeepSeek completion maxima were 31,974 on FACTS Grounding and 30,513
# on FrontierScience Research. Together GLM exhausted 32K on PHYSICS-Verified
# (#11820), so give a length-stopped reply one retry at 64K.
EVAL_REASONING_JUDGE = JudgeSpec(
    max_completion_tokens=32_768,
    incomplete_retry_tokens=65_536,
    strip_reasoning_blocks=True,
    completion_policy=JudgeCompletionPolicy.COMPLETED_TEXT,
    request_timeout=300,
    transport_attempts=3,
    transport_budget=900,
    # In IMO-AnswerBench, 58 of 1,596 greedy GLM calls exhausted even the 65,536-token budget.
    sampling=JudgeSamplingParams(),
    label_scan="lines",
)
"""Use with the model, endpoint and reasoning effort selected by the policy or launcher."""

EVAL_REASONING_JUDGE_REVISION = (
    "eval-reasoning-v1-" + hashlib.sha256(render_spec(EVAL_REASONING_JUDGE).encode()).hexdigest()[:12]
)
