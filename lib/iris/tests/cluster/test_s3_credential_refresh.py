# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Test key publication across broker failures and expiry."""

import json
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from iris.cluster import s3_credential_refresh
from iris.testing.journeys.world import ManualClock
from rigging.cw_oidc import TemporaryS3Credentials
from rigging.timing import Duration


def test_task_renews_in_the_background_and_keeps_the_last_valid_key(tmp_path, monkeypatch):
    clock = ManualClock()
    launch = tmp_path / "launch"
    current = tmp_path / "current"
    expiration = clock.now().add(Duration.from_hours(12))
    key = TemporaryS3Credentials("launch", "secret", expiration.as_formatted_date())
    launch.write_text(json.dumps(key.to_credential_process_dict()))
    monkeypatch.setenv("IRIS_TASK_TOKEN", "task-token")
    monkeypatch.setattr(s3_credential_refresh.time, "time", lambda: clock.now().epoch_seconds())
    monkeypatch.setattr(s3_credential_refresh.time, "sleep", clock.advance)
    requests = []

    class Broker(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            requests.append((clock.now(), json.loads(current.read_text()), self.headers.get("Authorization")))
            attempt = len(requests)
            if attempt not in (3, 4):
                self.send_error({1: 429, 2: 503}.get(attempt, 403))
                return
            body = json.dumps(
                {
                    "accessKeyId": "fresh",
                    "secretAccessKey": "new-secret",
                    "expiration": clock.now().add(Duration.from_minutes(20)).as_formatted_date(),
                    "sessionToken": "session",
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            # The first HTTP 200 closes the connection before the full key arrives.
            self.wfile.write(body[:10] if attempt == 3 else body)

    with HTTPServer(("127.0.0.1", 0), Broker) as server, ThreadPoolExecutor(max_workers=1) as pool:
        monkeypatch.setenv("IRIS_CONTROLLER_ADDRESS", f"http://127.0.0.1:{server.server_port}")
        pool.submit(server.serve_forever)
        try:
            with pytest.raises(urllib.error.HTTPError) as error:
                s3_credential_refresh.refresh(launch, current)
        finally:
            server.shutdown()
    assert error.value.code == 403
    assert all(auth == "Bearer task-token" for _, _, auth in requests)
    first, busy, truncated, retry, next_renewal = (ts for ts, _, _ in requests)
    assert expiration.add(Duration.from_minutes(-35)) <= first <= expiration.add(Duration.from_minutes(-29))
    assert first < busy < truncated < retry < expiration
    assert all(payload == key.to_credential_process_dict() for _, payload, _ in requests[:4])
    renewed = requests[-1][1]
    assert renewed["AccessKeyId"] == "fresh"
    assert renewed["SessionToken"] == "session"
    assert retry.add(Duration.from_minutes(9)) < next_renewal < retry.add(Duration.from_minutes(11))
    assert json.loads(current.read_text()) == renewed
    assert current.stat().st_mode & 0o777 == 0o440


def test_expired_launch_key_stays_unpublished_when_controller_refuses(tmp_path, monkeypatch):
    launch = tmp_path / "launch"
    current = tmp_path / "current"
    key = TemporaryS3Credentials("expired", "secret", "2001-01-01T00:00:00Z")
    launch.write_text(json.dumps(key.to_credential_process_dict()))
    monkeypatch.setenv("IRIS_CONTROLLER_ADDRESS", "https://controller.test")
    monkeypatch.setenv("IRIS_TASK_TOKEN", "finished-task-token")

    def refuse(req, *, timeout):
        raise urllib.error.HTTPError(req.full_url, 403, "forbidden", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    with pytest.raises(urllib.error.HTTPError) as error:
        s3_credential_refresh.refresh(launch, current)
    assert error.value.code == 403
    assert not current.exists()
