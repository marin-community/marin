# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read released eval policy manifests and persist them into EvalDash's PostgreSQL catalog."""

import logging

from evalrecords.policy_release import PolicyRelease
from rigging.filesystem.factory import open_url
from rigging.filesystem.storage_path import StoragePath, prefix_join
from sqlalchemy.engine import Engine

from .results_db import store_releases

logger = logging.getLogger(__name__)


def read_releases(prefix: str) -> dict[str, PolicyRelease]:
    """Read every released policy manifest JSON under ``prefix``, keyed by version."""
    releases: dict[str, PolicyRelease] = {}
    for path in StoragePath(prefix_join(prefix, "*.json")).glob():
        with open_url(str(path), "rb") as handle:
            release = PolicyRelease.model_validate_json(handle.read())
        expected_name = f"{release.version}.json"
        if path.name != expected_name:
            raise ValueError(f"{path}: filename {path.name!r} does not match release version {release.version!r}")
        releases[release.version] = release
    return releases


def ingest_policy_releases(engine: Engine, releases_prefix: str) -> bool:
    """Sync policy release manifests into PostgreSQL, returning False if reading failed."""
    try:
        releases = read_releases(releases_prefix)
    except Exception:
        logger.exception("policy releases: reading manifests from %s failed; keeping stored releases", releases_prefix)
        return False
    if store_releases(engine, releases):
        logger.info("policy releases: published %d released versions", len(releases))
    return True
