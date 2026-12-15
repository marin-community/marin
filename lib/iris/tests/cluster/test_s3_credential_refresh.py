# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Test key publication across broker failures and expiry."""

import io
import json
import urllib.error
import urllib.request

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
    monkeypatch.setenv("IRIS_CONTROLLER_ADDRESS", "https://controller.test")
    monkeypatch.setenv("IRIS_TASK_TOKEN", "task-token")
    monkeypatch.setattr(s3_credential_refresh.time, "time", lambda: clock.now().epoch_seconds())
    monkeypatch.setattr(s3_credential_refresh.time, "sleep", clock.advance)
    outcomes = iter([429, 503, 200, 403])
    requests = []

    def request(req, *, timeout):
        assert req.get_header("Authorization") == "Bearer task-token"
        requests.append((clock.now(), json.loads(current.read_text())))
        status = next(outcomes)
        if status != 200:
            raise urllib.error.HTTPError(req.full_url, status, "broker error", {}, None)
        return io.BytesIO(
            json.dumps(
                {
                    "accessKeyId": "fresh",
                    "secretAccessKey": "new-secret",
                    "expiration": clock.now().add(Duration.from_minutes(20)).as_formatted_date(),
                    "sessionToken": "session",
                }
            ).encode()
        )

    monkeypatch.setattr(urllib.request, "urlopen", request)
    with pytest.raises(urllib.error.HTTPError) as error:
        s3_credential_refresh.refresh(launch, current)
    assert error.value.code == 403
    (first, original), (busy, throttled), (retry, retained), (next_renewal, renewed) = requests
    assert expiration.add(Duration.from_minutes(-35)) <= first <= expiration.add(Duration.from_minutes(-29))
    assert first < busy < retry < expiration
    assert original == throttled == retained == key.to_credential_process_dict()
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
