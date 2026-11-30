# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the currently released catalog package factory against a staged load.

The v45 outage: a catalog load staged typed lifecycle evidence the frozen
released package never knew (``ruled_dropped_tasks`` receipts), every
``/sources`` request answered 500, and the load was already selected. This
module builds the guard that catches that class of failure before selection:
the exact released package — fetched from Marina's immutable registry, never
from a release receipt's workstation staging directory — serves the staged load
read-only through the pinned gateway, and any served failure blocks the load
before it is sealed or selected.
"""

import os
from typing import Any
from uuid import UUID

import requests
from marina.applets import AppletStore
from marina.client import AppletQuery, MarinaRequestError, marina_request
from marina.db import database_from_env

from experiments.post_training.task_curation.release_stages.live_applet import live_applet
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from infra.marina.apps.rl_data_catalog.release_check import app_details
from infra.marina.apps.rl_data_catalog.release_gateway import probe_released_compatibility

HOSTED_ROUTES = ("sources?projection=table", "sources", "source-statuses", "taxonomy")


def released_package_source(publication: dict[str, Any], applet_id: str) -> tuple[UUID, int]:
    """Resolve the applet revision the current publication binds.

    The publication's public location names the applet and the exact revision it
    was verified against; the live applet state must still serve that revision,
    so a package that has moved on — or a publication recording a revision that
    is no longer live — fails loudly instead of probing the wrong bytes.
    """
    location = publication.get("public", {}).get("location", {})
    revision = location.get("revision")
    bound_applet = location.get("applet_id")
    if not isinstance(revision, int) or revision <= 0 or bound_applet != applet_id:
        raise ValueError(f"Publication does not bind applet {applet_id} at a concrete revision: {location!r}")
    return UUID(applet_id), revision


def released_factory_probe_callback(
    query: AppletQuery,
    publication: ArtifactRef,
    *,
    applet_id: str,
    service_url: str,
) -> Any:
    """Build the pre-selection compatibility callback for one catalog load.

    The callback runs after every staged lifecycle row validates but before the
    lifecycle seal and selection, so a staged load the released package cannot
    serve fails while the candidate stays resumable and unsealed. It serves the
    core catalog routes through the exact released factory over the pinned
    target load and proves the served snapshot matches the release plan.
    """
    document = read_ref(publication)
    bound_applet, revision = released_package_source(document, applet_id)
    live = live_applet(service_url, applet_id)
    if live.version != revision:
        raise ValueError(
            f"Live applet revision {live.version} is not the publication's bound revision {revision}; "
            "the hosted package must be re-verified before the load can be probed"
        )

    def probe(target_load_id: str, expected_snapshot_id: str) -> dict[str, Any]:
        package = fetch_released_package(applet_id, revision)
        return probe_released_compatibility(
            query,
            target_load_id=target_load_id,
            applet_id=bound_applet,
            version=revision,
            package=package,
            expected_snapshot_id=expected_snapshot_id,
        )

    return probe


def fetch_released_package(applet_id: str, revision: int) -> Any:
    """Fetch the immutable package bytes from Marina's registry.

    The store reads the package bytes and their recorded digest itself; a stored
    package whose bytes do not match its recorded digest raises inside
    ``AppletStore.package``. Never read a package from a release receipt's
    staging directory — that path only exists on the machine that built it.
    """
    database = database_from_env(os.environ)
    if database is None:
        raise RuntimeError("No database configured to fetch the released package")
    store = AppletStore(database)
    try:
        return store.package(UUID(applet_id), revision)
    finally:
        store.close()


def hosted_catalog_root(publication: dict[str, Any], applet_id: str) -> str:
    """The public URL prefix the current publication's package is served from.

    The publication's public location records the root the release was verified
    against; the hosted smoke reads the same prefix, so it checks exactly what
    visitors reach after selection.
    """
    location = publication.get("public", {}).get("location", {})
    root, bound_applet = location.get("root"), location.get("applet_id")
    if not isinstance(root, str) or not root.startswith(("http://", "https://")) or bound_applet != applet_id:
        raise ValueError(f"Publication does not name a hosted root for {applet_id}: {location!r}")
    return root.rstrip("/")


def verify_hosted_catalog(
    publication: dict[str, Any],
    applet_id: str,
    *,
    service_url: str,
    snapshot_id: str,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Fetch the core catalog routes from the hosted release after selection.

    Runs after the serving pointer moves, so a hosted revision that cannot
    serve the freshly selected load fails the stage explicitly — there is no
    rollback, the failure is recorded, and a human decides. The default session
    is one plain ``requests.Session``; the maintained IAP token handling lives
    in ``marina_request`` itself.
    """
    with session or requests.Session() as client:
        root = hosted_catalog_root(publication, applet_id)
        details = app_details(service_url, applet_id, client)
    revision = details.get("current_version")
    if not isinstance(revision, int) or revision <= 0:
        raise ValueError(f"Marina reports no usable live revision for {applet_id}: {revision!r}")
    served: dict[str, Any] = {}
    problems: list[str] = []
    for route in HOSTED_ROUTES:
        try:
            document = marina_request(root, "GET", f"/api/{route}")
        except MarinaRequestError as error:
            problems.append(f"{route}: HTTP {error.status_code}")
            continue
        if not isinstance(document, dict):
            problems.append(f"{route}: served document is not an object")
            continue
        served[route] = document
        if route != "taxonomy" and document.get("snapshot_id") != snapshot_id:
            problems.append(f"{route}: served snapshot {document.get('snapshot_id')!r}, expected {snapshot_id!r}")
    if problems:
        raise ValueError("hosted catalog smoke failed after selection (no rollback): " + "; ".join(problems))
    return {
        "hosted_root": root,
        "hosted_revision": revision,
        "routes": list(HOSTED_ROUTES),
        "snapshot_id": snapshot_id,
        "served_sources": len(served.get("sources", {}).get("sources", [])),
    }
