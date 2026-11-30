# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The candidate platform gate: pinned images must run where the consumers run.

The RST improve's measured finding (2026-11-30): the v4 candidate's pinned images were
arm64-only (the repair campaign's builds) while the consumers run them on Daytona's
x86_64 pool — the task machines entered BUILD_FAILED and the prepare died at
backend-oracle. The gate refuses any claimed row's pinned image whose manifest lacks the
consumer platform, at the host capture, before a queue claim or any payload transfer.

GHCR digest-form quirk (measured 2026-11-30): ghcr.io's manifest GET requires the digest
WITH its ``sha256:`` prefix — the bare hex 404s even for an existing digest, while the
colon-bearing form (raw or URL-encoded) resolves. The callers pass the digest as the
reference carries it (with the prefix); keep that form when probing ghcr endpoints.
"""

import json
import urllib.request
from collections.abc import Iterable

GHCR_PULL_DOCKER_CONFIG_SPEC = (
    "gcp-secret://projects/hai-gcp-models/secrets/GHCR_READ_PULL_DOCKER_CONFIG/versions/latest"
)
"""The pull-side dockercfg the registry probes authenticate with."""

CONSUMER_PLATFORM = "linux/amd64"
"""The platform the consumers run the task images on (Daytona's x86_64 pool)."""

ACCEPT_HEADERS = (
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.oci.image.manifest.v1+json",
)


class CandidatePlatformRefused(ValueError):
    """A candidate's pinned image cannot run on the consumer platform."""


def image_reference(image: str) -> tuple[str, str, str]:
    """Split a pinned image reference into (registry, repository, digest)."""
    reference = image
    if "@" not in reference:
        raise ValueError(f"the candidate image {image!r} is not digest-pinned")
    repository, digest = reference.rsplit("@", 1)
    registry, _, repo = repository.partition("/")
    if "/" not in repo:
        registry, repo = "index.docker.io", reference.rsplit("@", 1)[0]
    return registry, repo, digest


def _pull_token(registry: str, repository: str, auth: str) -> str:
    request = urllib.request.Request(
        f"https://{registry}/token?scope=repository:{repository}:pull&service={registry}",
        headers={"Authorization": f"Basic {auth}"},
    )
    document = json.load(urllib.request.urlopen(request, timeout=60))
    token = document.get("token") or document.get("access_token")
    if not token:
        raise ValueError(f"the registry token exchange for {repository} returned no token")
    return token


def _manifest_platforms(registry: str, repository: str, digest: str, token: str) -> list[str]:
    request = urllib.request.Request(
        f"https://{registry}/v2/{repository}/manifests/{digest}",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": ", ".join(ACCEPT_HEADERS),
        },
    )
    document = json.load(urllib.request.urlopen(request, timeout=60))
    manifests = document.get("manifests")
    platforms = []
    for entry in manifests or ():
        platform = entry.get("platform") or {}
        if platform.get("os") and platform.get("architecture"):
            platforms.append(f"{platform['os']}/{platform['architecture']}")
    if platforms:
        return platforms
    config_digest = (document.get("config") or {}).get("digest")
    if config_digest is None:
        raise ValueError(f"the manifest {digest} of {repository} carries no platform information")
    request = urllib.request.Request(
        f"https://{registry}/v2/{repository}/blobs/{config_digest}",
        headers={"Authorization": f"Bearer {token}"},
    )
    config = json.load(urllib.request.urlopen(request, timeout=60))
    return [f"{config.get('os', 'linux')}/{config.get('architecture', 'unknown')}"]


def registry_auth_from_docker_config(document: bytes, registry: str) -> str:
    """The Basic-auth entry for one registry in a dockercfg document."""
    config = json.loads(document)
    auths = config.get("auths") or config
    entry = auths.get(registry)
    if entry is None:
        raise ValueError(f"the pull dockercfg carries no auth entry for {registry}")
    auth = entry.get("auth")
    if not auth:
        raise ValueError(f"the pull dockercfg's {registry} entry carries no auth")
    return auth


def verify_candidate_platform(
    images: Iterable[str], *, docker_config: bytes, consumer_platform: str = CONSUMER_PLATFORM
) -> dict[str, list[str]]:
    """Refuse any pinned image whose manifest lacks the consumer platform; fail closed.

    Returns the measured platforms per distinct digest. A digest whose manifest lists no
    ``linux/amd64`` variant — or whose probe fails — refuses with
    ``CANDIDATE_PLATFORM_REFUSED``.
    """
    probes: dict[str, list[str]] = {}
    refused: dict[str, str] = {}
    for image in images:
        registry, repository, digest = image_reference(image)
        if digest in probes or digest in refused:
            continue
        try:
            auth = registry_auth_from_docker_config(docker_config, registry)
            token = _pull_token(registry, repository, auth)
            platforms = _manifest_platforms(registry, repository, digest, token)
        except Exception as error:
            refused[digest] = f"probe failed: {type(error).__name__}: {str(error)[:160]}"
            continue
        probes[digest] = platforms
        if consumer_platform not in platforms:
            refused[digest] = ", ".join(platforms)
    if refused:
        detail = "; ".join(f"{digest[:20]}: {reason}" for digest, reason in sorted(refused.items()))
        raise CandidatePlatformRefused(
            f"CANDIDATE_PLATFORM_REFUSED: {len(refused)} pinned image digest(s) cannot run on the "
            f"consumer platform {consumer_platform} ({detail}); the candidate must pin multi-arch "
            "(manifest-list) or amd64 image digests"
        )
    return probes
