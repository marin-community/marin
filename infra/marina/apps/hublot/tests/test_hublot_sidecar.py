# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from finestore.rl.run_records import AttemptRecord, read_attempt, run_records_root, write_attempt
from iris.cluster.types import JobName
from rigging.port_lease import allocate_tcp_port
from rigging.timing import Duration, ExponentialBackoff

from infra.marina.apps.hublot.backend import sidecar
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


@pytest.mark.parametrize("ready", [False, True])
def test_sidecar_records_proxy_address_while_ready(tmp_path, monkeypatch, ready):
    export = str(tmp_path / "exports")
    write_manifest(tmp_path, "mkdir -p dist && echo page > dist/index.html")
    job = JobName.from_wire("/runner/rl-coordinator/child")
    endpoint = "hublot-second"
    expected = "https://iris.oa.dev/proxy/runner.rl-coordinator.hublot-second/"
    port = allocate_tcp_port()
    native = AttemptRecord(run_id="native-run", attempt_id="second", started_at="2026-12-15T02:00:00Z")
    write_attempt(export, native)
    info = SimpleNamespace(
        job_id=job, attempt_uid="task-attempt", ports={}, advertise_host="localhost", worker_region=None
    )

    def register(name, address, metadata):
        assert (name, address, metadata) == (endpoint, f"http://localhost:{port}", {"job_id": job.to_wire()})
        assert read_attempt(export, "second") == native
        return "endpoint-id"

    def serve(*, sockets):
        assert sockets[0].getsockname()[1] == port
        assert read_attempt(export, "second") == native.model_copy(update={"hublot_url": expected if ready else None})

    registry = SimpleNamespace(register=register, unregister=Mock())
    monkeypatch.setattr(sidecar, "APP_DIR", tmp_path)
    monkeypatch.setattr(sidecar, "iris_ctx", lambda: SimpleNamespace(registry=registry))
    monkeypatch.setattr(sidecar, "get_job_info", lambda: info)
    monkeypatch.setattr(sidecar, "hublot_api", lambda *_args, **_kwargs: FastAPI())
    monkeypatch.setattr(sidecar, "allocate_tcp_port", lambda _: port)
    monkeypatch.setattr(sidecar.WebBuild, "start", lambda _, callback: callback() if ready else None)
    server = Mock(side_effect=serve)
    monkeypatch.setattr(sidecar.uvicorn, "Server", lambda _: SimpleNamespace(run=server))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sidecar",
            "--archive",
            run_records_root(export),
            "--run-id",
            "native-run",
            "--attempt-id",
            "second",
            "--endpoint",
            endpoint,
        ],
    )
    sidecar.main()
    server.assert_called_once()
    assert read_attempt(export, "second") == native
    registry.unregister.assert_called_once_with("endpoint-id")
