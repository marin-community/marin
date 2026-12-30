# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Benchmark judge contracts and standalone truncation settings."""

import hashlib

from verifyit.spec import JudgeCompletionPolicy, JudgeSamplingParams, JudgeSpec, render_spec

BENCHMARK_JUDGE_MAX_COMPLETION_TOKENS = 32_768
BENCHMARK_JUDGE_RETRY_TOKENS = 65_536


def benchmark_judge() -> JudgeSpec:
    """Create the benchmark contract for grading without a policy override."""
    return JudgeSpec(
        max_completion_tokens=BENCHMARK_JUDGE_MAX_COMPLETION_TOKENS,
        incomplete_retry_tokens=BENCHMARK_JUDGE_RETRY_TOKENS,
        strip_reasoning_blocks=True,
        completion_policy=JudgeCompletionPolicy.COMPLETED_TEXT,
        sampling=JudgeSamplingParams(),
        label_scan="lines",
    )


BENCHMARK_JUDGE_REVISION = (
    "benchmark-judge-v1-" + hashlib.sha256(render_spec(benchmark_judge()).encode()).hexdigest()[:12]
)
