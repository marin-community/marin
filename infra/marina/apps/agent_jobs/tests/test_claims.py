# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copy2, copytree
from threading import Barrier
from uuid import UUID

from fastapi.testclient import TestClient
from marina.applets import AppletRuntime, AppletStore, package_applet, read_applet_package
from marina.database_setup import ensure_applet_provisioning
from marina.db import UrlDatabase
from rigging.server_auth import VerifiedIdentity, identity_scope


def test_claims_are_exclusive_and_revision_guarded(database_url: str, tmp_path: Path) -> None:
    source = Path(__file__).resolve().parents[1]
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
        store.publish(package, "tester", app_id, 0)
        api = AppletRuntime(store, str(tmp_path)).api(app_id, 1)

        def post(user: str, path: str, **kwargs):
            with identity_scope(VerifiedIdentity(user, "admin")), TestClient(api) as client:
                return client.post(path, **kwargs)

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
    finally:
        store.engine.dispose()
