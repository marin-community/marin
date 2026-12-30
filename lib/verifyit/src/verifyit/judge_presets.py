# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Versioned request defaults for evaluation judges."""

import hashlib

from verifyit.spec import JudgeCompletionPolicy, JudgeSamplingParams, JudgeSpec, render_spec

# OpenRouter DeepSeek used 13,523 completion tokens on a recovered FACTS Grounding
# item (#13430). Together GLM exhausted 32K on some PHYSICS-Verified items (#11820).
# Start at 32K and give a length-stopped reply one opportunity at 64K.
EVAL_REASONING_JUDGE = JudgeSpec(
    max_completion_tokens=32_768,
    incomplete_retry_tokens=65_536,
    strip_reasoning_blocks=True,
    completion_policy=JudgeCompletionPolicy.COMPLETED_TEXT,
    request_timeout=300,
    transport_attempts=3,
    transport_budget=900,
    sampling=JudgeSamplingParams(),
)
"""Use with the model, endpoint and reasoning effort selected by the policy or launcher."""

EVAL_REASONING_JUDGE_REVISION = (
    "eval-reasoning-v1-" + hashlib.sha256(render_spec(EVAL_REASONING_JUDGE).encode()).hexdigest()[:12]
)
