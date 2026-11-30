# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the currently released catalog package factory against a staged load.

The v45 outage: a catalog load staged typed lifecycle evidence the frozen
released package never knew (``ruled_dropped_tasks`` receipts), every
``/sources`` request answered 500, and the load was already selected. This
module builds the guard that catches that class of failure before selection:
the released package bound by the currently selected publication — fetched
through Marina's authenticated package-export contract, never from a release
receipt's workstation staging directory — serves the staged load through the
read-only pinned gateway, and any served failure blocks the load before it is
sealed or selected.
"""

import json
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse
from uuid import UUID

import requests
from marina.applets import AppletPackage, read_applet_package
from marina.client import LOCAL_HOSTS, MarinaRequestError, bearer_token, marina_request

from experiments.post_training.task_curation.release_stages.history_staging import Query
from experiments.post_training.task_curation.release_stages.live_applet import live_applet
from experiments.post_training.task_curation.release_stages.published_release import (
    PublishedCut,
    read_current_publication,
)
from infra.marina.apps.rl_data_catalog.release_check import app_details
from infra.marina.apps.rl_data_catalog.release_gateway import probe_released_compatibility

HOSTED_ROUTES = ("sources?projection=table", "sources", "source-statuses", "taxonomy")
ORACLE_INVENTORY_PATH = "measurements/oracle-inventory.json"
PACKAGE_ROUTE = "/api/marina/applets/{applet_id}/v/{version}/package"
PackageFetch = Callable[..., Any]


def released_package_source(cut: PublishedCut, applet_id: str) -> tuple[UUID, int]:
    """Resolve the applet revision the selected publication binds.

    The publication's public location names the applet and the exact revision it
    was verified against; the live applet state must still serve that revision,
    so a package that has moved on — or a publication recording a revision that
    is no longer live — fails loudly instead of probing the wrong bytes.
    """
    location = cut.release.public.location
    revision = location.revision
    if location.applet_id != applet_id:
        raise ValueError(
            f"Selected publication binds applet {location.applet_id!r}, expected the target applet {applet_id!r}"
        )
    return UUID(applet_id), revision


def released_factory_probe_callback(
    query: Query,
    *,
    applet_id: str,
    service_url: str,
    package_fetch: PackageFetch | None = None,
    session: requests.Session | None = None,
) -> Callable[[str, str], dict[str, Any]]:
    """Build the pre-selection compatibility callback for one catalog load.

    The callback runs after every staged lifecycle row validates but before the
    lifecycle seal and selection, so a staged load the released package cannot
    serve fails while the candidate stays resumable and unsealed. It resolves the
    selected publication through the applet's own tables — not the release's
    staging wrappers, which describe the release being built rather than what
    visitors reach today — binds the revision that publication was verified
    against, and serves the core catalog routes through that exact released
    factory over the pinned target load through the read-only transport.
    """
    fetch = package_fetch or marina_package_fetch

    def probe(target_load_id: str, expected_snapshot_id: str) -> dict[str, Any]:
        cut = read_current_publication(query, applet_id)
        bound_applet, revision = released_package_source(cut, applet_id)
        live = live_applet(service_url, applet_id)
        if live.version != revision:
            raise ValueError(
                f"Live applet revision {live.version} is not the selected publication's bound revision {revision}; "
                "the hosted package moved on before this load was probed"
            )
        package = fetch(service_url, applet_id, revision, session=session)
        verify_package_oracle_inventory(package)
        served = probe_released_compatibility(
            query,
            target_load_id=target_load_id,
            applet_id=bound_applet,
            version=revision,
            package=package,
            expected_snapshot_id=expected_snapshot_id,
        )
        return {
            **served,
            "publication": {"uri": cut.reference.uri, "sha256": cut.reference.sha256},
            "release_id": cut.release.release_id,
        }

    return probe


def verify_package_oracle_inventory(package: AppletPackage) -> dict[str, Any]:
    """The released package must carry the oracle inventory as a static asset.

    The hosted site serves this file straight from the package's dist tree, so a
    package that lacks it — or carries one no visitor's browser could parse —
    fails the load before selection rather than after it, when the public
    inventory page would already be broken. This is the package-asset half of
    the hosted check: the route itself is verified anonymously after selection.
    """
    body = package.files.get(f"dist/{ORACLE_INVENTORY_PATH}")
    if body is None:
        raise ValueError(f"Released package carries no {ORACLE_INVENTORY_PATH} static asset")
    document = json.loads(body)
    if not isinstance(document, dict) or not isinstance(document.get("sources"), list):
        raise ValueError(f"Released package's {ORACLE_INVENTORY_PATH} is not an oracle inventory object")
    return document


def marina_package_fetch(
    service_url: str,
    applet_id: str,
    revision: int,
    *,
    session: requests.Session | None = None,
) -> AppletPackage:
    """Fetch one immutable released package revision through Marina's export contract.

    The export serves the package tarball exactly as the registry stored it and
    stamps the response with the revision's recorded package digest. The fetch
    re-derives the digest from the bytes it received and refuses a mismatch, so a
    response that is not byte-identical to the published revision fails here.
    Never read a package from a release receipt's staging directory — that path
    only exists on the machine that built it.
    """
    route = PACKAGE_ROUTE.format(applet_id=applet_id, version=revision)
    headers: dict[str, str] = {}
    if urlparse(service_url).hostname not in LOCAL_HOSTS:
        headers["Authorization"] = f"Bearer {bearer_token()}"
    response = (session or requests).get(f"{service_url.rstrip('/')}{route}", headers=headers, timeout=30)
    if response.status_code != 200:
        raise ValueError(f"Marina package export for {applet_id}/v/{revision} answered HTTP {response.status_code}")
    recorded = response.headers.get("ETag", "").strip('"')
    if not recorded:
        raise ValueError(f"Marina package export for {applet_id}/v/{revision} carries no recorded digest")
    package = read_applet_package(response.content)
    if package.digest.hex() != recorded:
        raise ValueError(
            f"Fetched package digest {package.digest.hex()} is not the recorded digest {recorded} "
            f"for {applet_id}/v/{revision}"
        )
    return package


def hosted_catalog_root(cut: PublishedCut, applet_id: str) -> str:
    """The public URL prefix the selected publication's package is served from.

    The publication's public location records the root the release was verified
    against; the hosted smoke reads the same prefix, so it checks exactly what
    visitors reach after selection.
    """
    location = cut.release.public.location
    root, bound_applet = location.root, location.applet_id
    if not isinstance(root, str) or not root.startswith(("http://", "https://")) or bound_applet != applet_id:
        raise ValueError(f"Publication does not name a hosted root for {applet_id}: {location!r}")
    return root.rstrip("/")


def verify_hosted_catalog(
    cut: PublishedCut,
    applet_id: str,
    *,
    service_url: str,
    snapshot_id: str,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Fetch the core catalog routes and the oracle inventory from the hosted release.

    Runs after the serving pointer moves, so a hosted revision that cannot
    serve the freshly selected load fails the stage explicitly — there is no
    rollback, the failure is recorded, and a human decides. The oracle
    inventory is a static package asset, so it is fetched strictly anonymously
    and must answer exactly 200, exactly as a public visitor's browser does.
    """
    with session or requests.Session() as client:
        root = hosted_catalog_root(cut, applet_id)
        details = app_details(service_url, applet_id, client)
        location = cut.release.public.location
        if details.get("current_version") != location.revision:
            raise ValueError(
                f"Live applet revision {details.get('current_version')!r} is not the publication's "
                f"bound revision {location.revision!r}"
            )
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
    inventory = anonymous_hosted_get(root, ORACLE_INVENTORY_PATH)
    if inventory.status_code != 200:
        problems.append(f"{ORACLE_INVENTORY_PATH}: anonymous HTTP {inventory.status_code}, expected 200")
    elif not _valid_oracle_inventory(inventory.text):
        problems.append(f"{ORACLE_INVENTORY_PATH}: served document is not an oracle inventory object")
    if problems:
        raise ValueError("hosted catalog smoke failed after selection (no rollback): " + "; ".join(problems))
    return {
        "hosted_root": root,
        "hosted_revision": location.revision,
        "routes": list(HOSTED_ROUTES),
        "oracle_inventory": ORACLE_INVENTORY_PATH,
        "snapshot_id": snapshot_id,
        "served_sources": len(served.get("sources", {}).get("sources", [])),
    }


def anonymous_hosted_get(root: str, path: str) -> requests.Response:
    """One anonymous GET of a hosted static asset: no credentials, no environment proxies."""
    session = requests.Session()
    session.trust_env = False
    if "Authorization" in session.headers or session.cookies:
        raise AssertionError("the hosted smoke session must start without credentials")
    try:
        return session.get(f"{root}/{path}", timeout=30)
    finally:
        session.close()


def _valid_oracle_inventory(body: str) -> bool:
    try:
        document = json.loads(body)
    except ValueError:
        return False
    return isinstance(document, dict) and isinstance(document.get("sources"), list)
