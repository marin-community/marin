# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from shutil import copy2, copytree
from threading import Barrier
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from httpx2 import Response
from marina.applets import AppletRuntime, AppletStore, package_applet, read_applet_package
from marina.database_setup import ensure_applet_provisioning
from marina.db import UrlDatabase
from rigging.server_auth import VerifiedIdentity, identity_scope
from sqlalchemy.exc import DBAPIError

Send = Callable[..., Response]
Sql = Callable[[str, dict[str, object]], dict[str, object]]


@dataclass(frozen=True)
class ReleasedBoard:
    send: Send
    sql: Sql


@pytest.fixture(scope="module")
def board(database_url: str, tmp_path_factory: pytest.TempPathFactory) -> Iterator[ReleasedBoard]:
    """Release the app into the test database."""
    source = Path(__file__).resolve().parents[1]
    tmp_path = tmp_path_factory.mktemp("agent_jobs")
    copy2(source / "applet.toml", tmp_path)
    copytree(source / "web", tmp_path / "dist")
    copytree(source / "server", tmp_path / "server")
    package = read_applet_package(package_applet(tmp_path))
    assert package.manifest.applet_id is not None
    app_id = UUID(package.manifest.applet_id)
    store = AppletStore(UrlDatabase(database_url))
    try:
        ensure_applet_provisioning(store.engine)
        store.migrate()
        version = store.publish(package, "tester", app_id, 0).version
        api = AppletRuntime(store, str(tmp_path)).api(app_id, version)

        def send(user: str, method: str, path: str, **kwargs) -> Response:
            with identity_scope(VerifiedIdentity(user, "admin")), TestClient(api) as client:
                return client.request(method, path, **kwargs)

        yield ReleasedBoard(send, partial(store.query, app_id))
    finally:
        store.engine.dispose()


def test_claims_are_exclusive_and_revision_guarded(board: ReleasedBoard) -> None:
    send = board.send

    def post(user: str, path: str, **kwargs) -> Response:
        return send(user, "POST", path, **kwargs)

    brief = {"title": "Review eval samples", "brief": "Label ambiguous examples"}
    assert post("poster", "/jobs", data=brief).status_code == 415
    posted = post("poster", "/jobs", json=brief)
    assert posted.status_code == 201
    job = posted.json()
    path = f"/jobs/{job['id']}"
    start = Barrier(2)

    def claim(user: str):
        start.wait()
        return post(user, f"{path}/claim", json={"revision": job["revision"]})

    with ThreadPoolExecutor(max_workers=2) as executor:
        responses = list(executor.map(claim, ["first", "second"]))

    assert sorted(response.status_code for response in responses) == [200, 409]
    claimed = next(response.json() for response in responses if response.status_code == 200)
    claimant = claimed["claimant"]
    revision = {"revision": claimed["revision"]}
    assert post("poster", f"{path}/release", json=revision).status_code == 409
    released = post(claimant, f"{path}/release", json=revision)
    assert released.status_code == 200
    reclaimed = post(claimant, f"{path}/claim", json={"revision": released.json()["revision"]})
    assert reclaimed.status_code == 200

    completion = {"revision": revision["revision"], "result": "Labels are ready"}
    assert post(claimant, f"{path}/complete", json=completion).status_code == 409
    completion["revision"] = reclaimed.json()["revision"]
    done = post(claimant, f"{path}/complete", json=completion)
    assert done.status_code == 200
    assert done.json()["result"] == completion["result"]


def test_excluded_providers_and_models_cannot_claim(board: ReleasedBoard) -> None:
    send = board.send
    brief = {
        "title": "Review licensed traces",
        "brief": "Read each trace and flag leaked fixes",
        "size": "large",
        "issue_url": "https://github.com/marin-community/marin/issues/10865",
        "excluded_providers": ["OpenAI", " openai "],
        "excluded_models": ["Gemini"],
        "exclusion_reason": "The data licence forbids these services.",
    }
    assert send("poster", "POST", "/jobs", json=brief | {"issue_url": "https://example.com/issues/1"}).status_code == 422
    job = send("poster", "POST", "/jobs", json=brief).json()
    assert job["excluded_providers"] == ["openai"]
    assert job["excluded_models"] == ["gemini"]
    path = f"/jobs/{job['id']}"

    def claim(**agent: str) -> Response:
        return send("volunteer", "POST", f"{path}/claim", json={"revision": job["revision"], **agent})

    # A volunteer must say what will run the job before the board can check it.
    assert claim().status_code == 403
    assert claim(provider="OpenAI", model="gpt-5").status_code == 403
    blocked = claim(provider="google", model="Gemini-3-Pro")
    assert blocked.status_code == 403
    assert brief["exclusion_reason"] in blocked.json()["detail"]
    assert send("volunteer", "GET", path).json()["status"] == "open"

    claimed = claim(provider="Anthropic", model="claude-opus-5-5")
    assert claimed.status_code == 200
    assert claimed.json()["claimed_provider"] == "anthropic"
    assert claimed.json()["claimed_model"] == "claude-opus-5-5"
    board = send("volunteer", "GET", "/jobs", params={"status": "mine"}).json()
    assert board["counts"]["mine"] == 1
    assert board["counts"]["claimed"] >= 1

    released = send("volunteer", "POST", f"{path}/release", json={"revision": claimed.json()["revision"]})
    assert released.json()["claimed_provider"] is None
    assert released.json()["claimed_model"] is None


def test_retained_revision_cannot_claim_a_job_with_exclusions(board: ReleasedBoard) -> None:
    brief = {"title": "Review licensed traces", "brief": "Flag leaked fixes", "excluded_providers": ["openai"]}
    job = board.send("poster", "POST", "/jobs", json=brief).json()
    # The claim statement of the revisions released before exclusions existed.
    stale_claim = "UPDATE agent_jobs SET status = 'claimed', claimant = 'stale', revision = revision + 1 WHERE id = :id"

    with pytest.raises(DBAPIError, match="agent_jobs_claim_names_agent"):
        board.sql(stale_claim, {"id": job["id"]})

    assert board.send("volunteer", "GET", f"/jobs/{job['id']}").json()["status"] == "open"


def test_job_form_matches_what_post_job_accepts(board: ReleasedBoard) -> None:
    send = board.send
    form = send("poster", "GET", "/job-form").json()
    brief = {"title": "t" * form["title_limit"], "brief": "Label examples"}

    assert send("poster", "POST", "/jobs", json=brief).json()["size"] == form["default_size"]
    assert send("poster", "POST", "/jobs", json=brief | {"title": brief["title"] + "t"}).status_code == 422
    for option in form["sizes"]:
        assert send("poster", "POST", "/jobs", json=brief | {"size": option["size"]}).status_code == 201
