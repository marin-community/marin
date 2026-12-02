# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""GLM inference-service discovery shared by post-training experiments."""

from iris.client.client import iris_ctx
from iris.cluster.types import JobName
from verifyit.spec import JudgeSamplingParams, ReasoningEffort

GLM_REQUEST_TIMEOUT = 300
GLM_REQUEST_ATTEMPTS = 3
GLM_BULK_TOKEN_ENV = "GLM_BULK_TOKEN"
GLM_MODEL = "glm-5.3"
DEFAULT_GLM_RELAY_JOB = "/muchanem/glm53-relay"
GLM_JUDGE_SAMPLING = JudgeSamplingParams(temperature=0.0, top_p=0.95, reasoning_effort=ReasoningEffort.MEDIUM)
"""Greedy GLM-5.3 judging at the model's own top-p and reasoning effort.

top_p is GLM-5.3's generation_config.json value, the serving engine's default
(https://huggingface.co/zai-org/GLM-5.3/blob/main/generation_config.json); greedy decoding ignores it.
GLM-5.3's chat template runs every effort except low and high, and an absent one, at its maximum,
so medium requests the effort an unset request gets
(https://huggingface.co/zai-org/GLM-5.3/blob/main/chat_template.jinja).
"""


def resolve_glm_base_url(relay_job: str) -> str:
    """Resolve the OpenAI-compatible GLM endpoint registered by an Iris relay job."""

    client = iris_ctx().client
    if client is None:
        raise RuntimeError("Iris client is unavailable inside the task")
    endpoints = client.resolver_for_job(JobName.from_string(relay_job)).resolve(GLM_MODEL).endpoints
    if not endpoints:
        raise RuntimeError("The GLM relay has no registered endpoint")
    base_url = endpoints[0].url.rstrip("/")
    return base_url if base_url.endswith("/v1") else f"{base_url}/v1"
