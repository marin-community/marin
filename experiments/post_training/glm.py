# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""GLM inference-service discovery shared by post-training experiments."""

from collections.abc import Mapping
from types import MappingProxyType

from iris.client.client import iris_ctx
from iris.cluster.types import JobName

GLM_REQUEST_TIMEOUT = 300
GLM_REQUEST_ATTEMPTS = 3
GLM_BULK_TOKEN_ENV = "GLM_BULK_TOKEN"
GLM_MODEL = "glm-5.3"
DEFAULT_GLM_RELAY_JOB = "/muchanem/glm53-relay"
TOGETHER_BASE_URL = "https://api.together.xyz/v1"
"""The Together serverless endpoint the campaign's review and judge route shares."""
TOGETHER_API_BASE_URL = "https://api.together.ai/v1"
"""The Together API host as campaigns pass it through ``--base-url``."""
TOGETHER_MODEL_ROUTES: Mapping[str, str] = MappingProxyType({GLM_MODEL: "zai-org/GLM-5.3"})
"""Spec-pinned judge names translated to their Together-served provider identities.

A spec that pins the relay-local heavy-tier name ``glm-5.3`` reaches Together under
its own provider identity ``zai-org/GLM-5.3``; the shared route serves the declared
judge rather than surfacing the mismatch as a provider 404. An unmapped pin resolves
unchanged, so the provider's own error is what a caller sees."""

_TOGETHER_API_HOSTS = frozenset(
    url.rstrip("/").removesuffix("/v1") for url in (TOGETHER_BASE_URL, TOGETHER_API_BASE_URL)
)


def together_model_routes(base_url: str) -> dict[str, str]:
    """The provider-name translation for a Together base URL, empty for every other endpoint.

    The Together routes serve the relay-local judge name under a different provider
    identity; every other endpoint — the relay included — resolves pinned names
    natively, so a connection built for it carries no translation.
    """
    host = base_url.rstrip("/").removesuffix("/v1")
    return dict(TOGETHER_MODEL_ROUTES) if host in _TOGETHER_API_HOSTS else {}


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
