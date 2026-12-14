# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for the CoreWeave S3 ``credential_process`` helper that Iris tasks run."""

import json
import os
import tempfile
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import botocore.session
import pytest
from iris.cluster import s3_credential_refresh
from iris.cluster.secrets import task_credential_helper
from rigging.secrets import secret_file_contents, secret_file_environment


@dataclass
class _ControllerStub:
    """Answers ``MintStorageCredentials`` in Connect JSON after replying with each status in ``failures``."""

    failures: list[int]
    requests: list[tuple[str, str]] = field(default_factory=list)
    address: str = ""


@pytest.fixture
def controller_stub() -> Iterator[_ControllerStub]:
    stub = _ControllerStub(failures=[])

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            stub.requests.append((self.path, self.headers["Authorization"]))
            if stub.failures:
                status, body = stub.failures.pop(0), {"code": "unavailable", "message": "controller restarting"}
            else:
                status, body = 200, {
                    "accessKeyId": "AKIA_FRESH",
                    "secretAccessKey": "fresh-secret",
                    "expiration": "2099-01-01T00:00:00Z",
                }
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    stub.address = f"http://127.0.0.1:{server.server_port}"
    try:
        yield stub
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.fixture(autouse=True)
def _temporary_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The helper keeps its failure marker in the temporary directory.
    directory = tmp_path / "tmp"
    directory.mkdir()
    monkeypatch.setenv("TMPDIR", str(directory))
    monkeypatch.setattr(tempfile, "tempdir", str(directory))


def _expiring_in(delta: timedelta) -> str:
    return (datetime.now(UTC) + delta).isoformat()


def _write_payload(tmp_path: Path, expires_in: timedelta) -> Path:
    path = tmp_path / "payload.json"
    path.write_text(
        json.dumps(
            {
                "Version": 1,
                "AccessKeyId": "AKIA_DELIVERED",
                "SecretAccessKey": "s",
                "Expiration": _expiring_in(expires_in),
            }
        )
    )
    return path


def test_aws_profile_serves_the_delivered_broker_key_while_it_has_time_left(tmp_path, monkeypatch):
    bundle = {"CW_KEY_ID": "AKIA_DELIVERED", "CW_KEY_SECRET": "s", "CW_KEY_EXPIRATION": _expiring_in(timedelta(hours=2))}
    helper = task_credential_helper()
    for name, content in secret_file_contents(bundle, directory=tmp_path, credential_helper=helper).items():
        (tmp_path / name).write_text(content)
    for name in [name for name in os.environ if name.startswith(("AWS_", "IRIS_"))]:
        monkeypatch.delenv(name)
    for name, value in secret_file_environment(bundle, directory=tmp_path).items():
        monkeypatch.setenv(name, value)

    # Without IRIS_CONTROLLER_ADDRESS and IRIS_TASK_TOKEN, a request for a new key would fail.
    credentials = botocore.session.Session().get_credentials()

    assert credentials.get_frozen_credentials().access_key == "AKIA_DELIVERED"


def test_helper_retries_temporary_failures_after_the_delivered_key_expires(
    tmp_path, monkeypatch, capsys, controller_stub
):
    # 500 is a failed broker mint, and 503 is a controller restart.
    controller_stub.failures = [500, 503]
    monkeypatch.setattr(s3_credential_refresh.time, "sleep", lambda _: None)
    monkeypatch.setenv("IRIS_CONTROLLER_ADDRESS", controller_stub.address)
    monkeypatch.setenv("IRIS_TASK_TOKEN", "task-token")

    assert s3_credential_refresh.main(["helper", str(_write_payload(tmp_path, -timedelta(minutes=5)))]) == 0

    assert json.loads(capsys.readouterr().out) == {
        "Version": 1,
        "AccessKeyId": "AKIA_FRESH",
        "SecretAccessKey": "fresh-secret",
        "Expiration": "2099-01-01T00:00:00Z",
    }
    assert controller_stub.requests == [(s3_credential_refresh.MINT_STORAGE_CREDENTIALS_PATH, "Bearer task-token")] * 3


def test_helper_serves_the_delivered_key_during_an_outage_while_the_key_is_valid(
    tmp_path, monkeypatch, capsys, controller_stub
):
    controller_stub.failures = [500] * 10
    monkeypatch.setenv("IRIS_CONTROLLER_ADDRESS", controller_stub.address)
    monkeypatch.setenv("IRIS_TASK_TOKEN", "task-token")
    payload_path = _write_payload(tmp_path, timedelta(minutes=12))

    # The SDK runs the helper again on later S3 calls near expiry.
    served = []
    for _ in range(3):
        assert s3_credential_refresh.main(["helper", str(payload_path)]) == 0
        served.append(json.loads(capsys.readouterr().out)["AccessKeyId"])

    assert served == ["AKIA_DELIVERED"] * 3
    # The later runs are inside the failure backoff, so they do not ask the controller.
    assert len(controller_stub.requests) == 1


def test_helper_does_not_repeat_a_request_that_the_controller_refused(tmp_path, monkeypatch, controller_stub):
    controller_stub.failures = [403]
    monkeypatch.setenv("IRIS_CONTROLLER_ADDRESS", controller_stub.address)
    monkeypatch.setenv("IRIS_TASK_TOKEN", "finished-attempt-token")

    with pytest.raises(s3_credential_refresh.ControllerRequestError, match="HTTP 403"):
        s3_credential_refresh.main(["helper", str(_write_payload(tmp_path, timedelta(minutes=5)))])

    assert len(controller_stub.requests) == 1
