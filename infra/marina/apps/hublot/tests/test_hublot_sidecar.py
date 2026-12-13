# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from rigging.timing import Duration, ExponentialBackoff

from infra.marina.apps.hublot.backend.sidecar import BuildState, WebBuild, sidecar_app

RUN = "/user/rl-run"


def write_manifest(app_dir: Path, command: str) -> None:
    (app_dir / "applet.toml").write_text(f"title = 'Hublot'\ndescription = 'Fixture'\nbuild_command = {command!r}\n")


def finished_build(app_dir: Path, command: str) -> WebBuild:
    write_manifest(app_dir, command)
    build = WebBuild(app_dir)
    build.start()
    ExponentialBackoff(initial=0.01, maximum=0.1, jitter=0).wait_until_or_raise(
        lambda: build.state is not BuildState.BUILDING, Duration.from_seconds(10), "web build did not finish"
    )
    return build


def client_for(build: WebBuild) -> TestClient:
    api = FastAPI()

    @api.get("/run")
    def run() -> dict[str, str]:
        return {"run": RUN}

    return TestClient(sidecar_app(api, build, run=RUN), follow_redirects=False)


def test_bare_link_opens_the_run_rollouts(tmp_path: Path) -> None:
    client = client_for(finished_build(tmp_path, "mkdir -p dist && echo page > dist/index.html"))

    response = client.get("/")

    assert response.status_code == 307
    assert response.headers["location"] == "?run=%2Fuser%2Frl-run&view=rollouts"
    assert client.get("/" + response.headers["location"]).text == "page\n"


def test_failed_build_keeps_the_api_serving(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    build = finished_build(tmp_path, "exit 3")
    client = client_for(build)

    assert build.state is BuildState.FAILED
    assert any(record.levelname == "WARNING" for record in caplog.records)
    assert client.get("/?run=x").status_code == 503
    assert client.get("/api/run").json() == {"run": RUN}


def test_page_waits_for_a_running_build(tmp_path: Path) -> None:
    write_manifest(tmp_path, "sleep 30")
    build = WebBuild(tmp_path)

    response = client_for(build).get("/?run=x")

    assert response.status_code == 503
    assert "building" in response.text
