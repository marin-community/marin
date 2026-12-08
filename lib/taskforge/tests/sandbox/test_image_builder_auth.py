# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise image-publisher identity and secret isolation at the native HTTP RPC boundary."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

import pytest
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from iris.client.client import IrisContext, iris_ctx_scope
from iris.cluster.client import JobInfo, get_job_info, set_job_info
from iris.cluster.types import JobName
from iris.rpc import controller_pb2, job_pb2
from rigging.secrets import SECRETS_DIR_ENV
from rigging.timing import Duration

from taskforge.sandbox.image_builder import ImageJobPolicy, IrisImageBuilder, RegistryCredential
from taskforge.sandbox.images import BUILD_LIMITS, docker_build_from_directory


@contextmanager
def rejecting_controller() -> Iterator[tuple[str, list[tuple[str | None, controller_pb2.Controller.LaunchJobRequest]]]]:
    """Record actual HTTP requests, then refuse launch before any job can be accepted."""
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = self.rfile.read(int(self.headers["Content-Length"]))
            request = controller_pb2.Controller.LaunchJobRequest.FromString(payload)
            requests.append((self.headers.get("Authorization"), request))
            response = json.dumps({"code": "permission_denied", "message": "fixture refuses all job creation"}).encode()
            self.send_response(403)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response)))
            self.end_headers()
            self.wfile.write(response)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - Match the parent keyword API.
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", requests
        finally:
            server.shutdown()
            thread.join(timeout=5)


@pytest.mark.parametrize("method", ["submit_build_with_timings", "publish_with_timings"])
@pytest.mark.parametrize("origin", ["task", "desktop"])
def test_image_builder_rpc_retains_caller_identity_and_excludes_ambient_secrets(tmp_path, monkeypatch, method, origin):
    storage = {"CW_KEY_ID": "fixture-storage-id", "CW_KEY_SECRET": "fixture-storage-secret"}
    for name, value in {**storage, "UNRELATED_SECRET": "fixture-private-value"}.items():
        (tmp_path / name).write_text(value)
    monkeypatch.setenv(SECRETS_DIR_ENV, str(tmp_path))
    for name in ("MARIN_CLUSTER_TOKEN", "CW_KEY_ID", "CW_KEY_SECRET"):
        monkeypatch.delenv(name, raising=False)
    context = tmp_path / "context"
    context.mkdir()
    (context / "Dockerfile").write_text("FROM example.invalid/base@sha256:" + "a" * 64 + "\n")
    build = docker_build_from_directory(context, BUILD_LIMITS)
    prior = get_job_info()
    with rejecting_controller() as (url, requests):
        info = (
            JobInfo(
                task_id=JobName.from_wire("/fixture/parent").task(0),
                task_token="fixture-native-task-token",
                controller_address=url,
                env={"UNRELATED_ENV_SECRET": "fixture-parent-value"},
            )
            if origin == "task"
            else None
        )
        set_job_info(info)
        if origin == "desktop":
            monkeypatch.setenv("MARIN_CLUSTER_TOKEN", "fixture-desktop-token")
        ambient = IrisContext.from_job_info(info) if info is not None else IrisContext(job_id=None)
        try:
            with iris_ctx_scope(ambient):
                builder = IrisImageBuilder(
                    controller_url=url,
                    target_cluster=None,
                    credential=RegistryCredential("registry.example", "fixture", "fixture-registry-password"),
                    policy=ImageJobPolicy(
                        priority_band=job_pb2.PRIORITY_BAND_BATCH,
                        timeout=Duration.from_seconds(60),
                        scheduling_timeout=Duration.from_seconds(60),
                    ),
                )
                with pytest.raises(ConnectError) as failure:
                    if method == "submit_build_with_timings":
                        builder.submit_build_with_timings(build, "fixture/image")
                    else:
                        builder.publish_with_timings(build, "fixture/image")
                assert failure.value.code == Code.PERMISSION_DENIED
        finally:
            set_job_info(prior)
    assert len(requests) == 1
    authorization, request = requests[0]
    expected = "fixture-native-task-token" if origin == "task" else "fixture-desktop-token"
    assert authorization == f"Bearer {expected}"
    assert dict(request.environment.secrets) == storage
    assert "fixture-private-value" not in request.SerializeToString().decode(errors="ignore")
    assert "fixture-parent-value" not in request.environment.env_vars.values()
    assert "fixture-registry-password" not in request.environment.env_vars.values()
