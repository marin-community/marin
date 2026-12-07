# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resolve registry tags with bounded retries before recording an image identity."""

import re
import subprocess
from functools import cache

from rigging.timing import ExponentialBackoff, retry_with_backoff

REGISTRY_LOOKUP_ATTEMPTS = 3
REGISTRY_LOOKUP_TIMEOUT = 30
REGISTRY_DIAGNOSTIC_LIMIT = 400


def _registry_lookup_retryable(error: Exception) -> bool:
    if isinstance(error, subprocess.TimeoutExpired):
        return True
    return isinstance(error, subprocess.CalledProcessError) and bool(
        re.search(r"HTTP status: (?:429|5\d\d)\b", error.stderr or error.stdout or "")
    )


@cache
def pinned_registry_reference(reference: str, authfile: str | None = None) -> str:
    """Resolve a registry tag to its immutable digest reference.

    The LOCAL machine spec refuses registry images that are not pinned by
    sha256 digest. Composed toolchain images carry content-addressed tags but
    no digest, so the wave resolves the tag once and pins the manifest digest
    it verified. An already-pinned reference returns unchanged.
    """
    if "@sha256:" in reference:
        return reference
    command = ["skopeo", "inspect", "--format", "{{.Digest}}"]
    if authfile is not None:
        command.extend(("--authfile", authfile))
    # The wave's skopeo rejects a bare registry reference as an unknown
    # transport; the explicit docker:// transport parses everywhere.
    command.append(f"docker://{reference}")

    def lookup() -> str:
        completed = subprocess.run(command, check=False, capture_output=True, text=True, timeout=REGISTRY_LOOKUP_TIMEOUT)
        if completed.returncode != 0:
            raise subprocess.CalledProcessError(completed.returncode, command, completed.stdout, completed.stderr)
        digest = completed.stdout.strip()
        if re.fullmatch(r"sha256:[0-9a-f]{64}", digest) is None:
            detail = digest[:REGISTRY_DIAGNOSTIC_LIMIT]
            raise ValueError(f"Registry digest lookup returned a malformed digest for {reference}: {detail}")
        return f"{reference}@{digest}"

    try:
        return retry_with_backoff(
            lookup,
            retryable=_registry_lookup_retryable,
            max_attempts=REGISTRY_LOOKUP_ATTEMPTS,
            backoff=ExponentialBackoff(initial=1, maximum=2, factor=2, jitter=0),
            operation=f"Registry digest lookup for {reference}",
        )
    except subprocess.TimeoutExpired as error:
        raise ValueError(f"Registry digest lookup timed out for {reference}") from error
    except subprocess.CalledProcessError as error:
        diagnostic = (error.stderr or error.stdout or "").strip()[:REGISTRY_DIAGNOSTIC_LIMIT]
        raise ValueError(
            f"Registry digest lookup failed for {reference} (rc={error.returncode}): {diagnostic}"
        ) from error
