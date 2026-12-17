# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Serve Hublot for one run from inside that run's Iris task.

The sidecar runs in its own process beside the run's entry point and registers an Iris
endpoint, so ``/proxy/<namespace>.hublot/`` on the Iris dashboard origin opens the run. It reads the
task's regional Finelog store and the run's rollout archive directly. It builds the web
files in a background thread while the API already serves. A build failure only logs a
warning and leaves the page unavailable; the sidecar never signals the run.
"""

import argparse
import logging
import os
import socket
import subprocess
import threading
import time
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path
from urllib.parse import urlencode

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from filelock import FileLock, Timeout
from finelog.client import LogClient
from finestore.rl.run_records import AttemptRecord, write_attempt
from iris.client.client import iris_ctx
from iris.cluster.client.job_info import get_job_info
from iris.cluster.endpoints import LOG_SERVER_ENDPOINT_NAME
from iris.cluster.types import JobName, Namespace
from marina.applets import APPLET_MANIFEST, parse_applet_manifest
from rigging.connect import proxy_path
from rigging.filesystem.storage_path import StoragePath
from rigging.port_lease import allocate_tcp_port

from .app import RunArchive, hublot_api
from .queries import Execution

logger = logging.getLogger(__name__)

ENDPOINT_NAME = "hublot"
IRIS_DASHBOARD_URL = "https://iris.oa.dev"
APP_DIR = Path(__file__).resolve().parents[1]
BUILD_TIMEOUT = 900
OUTPUT_TAIL_CHARS = 4000
UNAVAILABLE_PAGE = """<!doctype html><title>Hublot</title>
<meta http-equiv="refresh" content="15"><p>{message}</p>"""


class BuildState(StrEnum):
    BUILDING = "building"
    READY = "ready"
    FAILED = "failed"


class WebBuild:
    """Runs the app's declared web build once, in a background thread."""

    def __init__(self, app_dir: Path):
        self.dist = app_dir / "dist"
        self._app_dir = app_dir
        command = parse_applet_manifest((app_dir / APPLET_MANIFEST).read_bytes()).build_command
        assert command is not None, f"{app_dir / APPLET_MANIFEST} declares no build_command"
        self._command = command
        self.state = BuildState.BUILDING

    def start(self, on_ready: Callable[[], None] | None = None) -> None:
        def build() -> None:
            self._run()
            if self.state is BuildState.READY and on_ready is not None:
                on_ready()

        threading.Thread(target=build, name="hublot-web-build", daemon=True).start()

    def _run(self) -> None:
        try:
            with FileLock(self._app_dir / ".hublot-build.lock", timeout=BUILD_TIMEOUT):
                ready = self.dist / ".hublot-ready"
                if ready.is_file():
                    self.state = BuildState.READY
                    return
                completed = subprocess.run(
                    self._command,
                    shell=True,
                    cwd=self._app_dir,
                    capture_output=True,
                    text=True,
                    timeout=BUILD_TIMEOUT,
                )
                if completed.returncode == 0:
                    ready.touch()
        except (OSError, Timeout, subprocess.SubprocessError):
            logger.warning("Hublot web build could not run; the page stays unavailable", exc_info=True)
            self.state = BuildState.FAILED
            return
        if completed.returncode != 0:
            output = (completed.stdout + completed.stderr)[-OUTPUT_TAIL_CHARS:]
            logger.warning(
                "Hublot web build exited with %d; the page stays unavailable:\n%s", completed.returncode, output
            )
            self.state = BuildState.FAILED
            return
        logger.info("Hublot web build finished")
        self.state = BuildState.READY


def sidecar_app(api: FastAPI, build: WebBuild, *, run: str) -> FastAPI:
    """Serve the Hublot API at ``/api`` and the built page, opening ``run`` by default."""
    app = FastAPI(openapi_url=None)

    @app.middleware("http")
    async def route_page(request: Request, call_next):
        path = request.url.path
        if path == "/" and "run" not in request.query_params:
            # Relative, because each federation proxy hop prefixes an absolute Location again.
            return RedirectResponse("?" + urlencode({"run": run, "view": "rollouts"}), status_code=307)
        if path.startswith("/api/") or build.state is BuildState.READY:
            return await call_next(request)
        if build.state is BuildState.BUILDING:
            return HTMLResponse(UNAVAILABLE_PAGE.format(message="Hublot is building. This page reloads."), 503)
        return HTMLResponse(UNAVAILABLE_PAGE.format(message="The Hublot web build failed. See the task log."), 503)

    app.mount("/api", api)
    app.mount("/", StaticFiles(directory=build.dist, html=True, check_dir=False))
    return app


def sidecar_url(job_id: JobName, endpoint: str) -> str:
    """Return the dashboard proxy URL for the task's registered endpoint."""
    path = proxy_path(f"/{Namespace.from_job_id(job_id)}/{endpoint}")
    return f"{IRIS_DASHBOARD_URL}{path}/"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", required=True, help="FineStore rollout archive root of this task's run")
    parser.add_argument("--endpoint", default=ENDPOINT_NAME, help="Iris endpoint name within this job's namespace")
    parser.add_argument("--run-id", help="Native RL run that owns the archive")
    parser.add_argument("--attempt-id", help="Native RL attempt to record the endpoint on")
    arguments = parser.parse_args()
    if bool(arguments.run_id) != bool(arguments.attempt_id):
        parser.error("--run-id and --attempt-id must be supplied together")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    ctx = iris_ctx()
    job_info = get_job_info()
    assert job_info is not None and job_info.attempt_uid, "the Hublot sidecar runs inside an Iris task attempt"

    def connect(timeout_ms: int) -> LogClient:
        # A task reaches its regional store; the federation hub admits only controller tokens.
        return LogClient.connect(LOG_SERVER_ENDPOINT_NAME, resolver=ctx.client.resolve_endpoint, timeout_ms=timeout_ms)

    # The run's entry point shares this task, so the run's execution is this task attempt.
    job = job_info.job_id.to_wire()
    execution = Execution(job_info.worker_region or "local", f"iris:{job_info.attempt_uid}", job)
    run_archive = RunArchive(
        execution, StoragePath(arguments.archive), int(time.time() * 1000), arguments.run_id, arguments.attempt_id
    )
    api = hublot_api(connect, finelog_key=LOG_SERVER_ENDPOINT_NAME, run_archive=run_archive)
    port = allocate_tcp_port(job_info.ports.get(arguments.endpoint, 0))
    address = f"http://{job_info.advertise_host}:{port}"
    url = sidecar_url(job_info.job_id, arguments.endpoint)
    ready_lock = threading.Lock()
    serving = True
    published = False

    def record_endpoint(value: str | None) -> None:
        nonlocal published
        if arguments.attempt_id is not None:
            try:
                write_attempt(
                    str(run_archive.root.parent),
                    AttemptRecord(run_id=arguments.run_id, attempt_id=arguments.attempt_id, hublot_url=value),
                )
                published = value is not None
            except Exception:
                logger.warning("Could not update Hublot URL for %s", arguments.attempt_id, exc_info=True)

    def publish_ready() -> None:
        with ready_lock:
            if serving:
                record_endpoint(url)

    build = WebBuild(APP_DIR)
    with socket.create_server((os.environ.get("IRIS_BIND_HOST", "0.0.0.0"), port)) as listener:
        endpoint_id = ctx.registry.register(arguments.endpoint, address, {"job_id": job})
        logger.info("Hublot for %s registered at %s", execution.uid, url)
        try:
            build.start(publish_ready)
            config = uvicorn.Config(sidecar_app(api, build, run=job), log_level="warning")
            uvicorn.Server(config).run(sockets=[listener])
        finally:
            with ready_lock:
                serving = False
                if published:
                    record_endpoint(None)
            ctx.registry.unregister(endpoint_id)


if __name__ == "__main__":
    main()
