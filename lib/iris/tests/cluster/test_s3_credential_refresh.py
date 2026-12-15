# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the task credential process at the Connect HTTP boundary."""

import io
import json
import urllib.error
import urllib.request

import pytest
from iris.cluster import s3_credential_refresh


def test_temporary_broker_failures_retry_with_the_task_token(monkeypatch, capsys):
    attempts = iter([429, 500, 503, 200])

    def request(req, *, timeout):
        assert req.get_header("Authorization") == "Bearer task-token"
        status = next(attempts)
        if status != 200:
            raise urllib.error.HTTPError(req.full_url, status, "busy", {}, None)
        return io.BytesIO(
            json.dumps(
                {
                    "accessKeyId": "fresh",
                    "secretAccessKey": "secret",
                    "expiration": "2099-01-01T00:00:00Z",
                    "sessionToken": "session",
                }
            ).encode()
        )

    monkeypatch.setattr(urllib.request, "urlopen", request)
    monkeypatch.setattr(s3_credential_refresh.time, "sleep", lambda _: None)
    monkeypatch.setenv("IRIS_CONTROLLER_ADDRESS", "https://controller.test")
    monkeypatch.setenv("IRIS_TASK_TOKEN", "task-token")
    s3_credential_refresh.main()
    assert json.loads(capsys.readouterr().out) == {
        "Version": 1,
        "AccessKeyId": "fresh",
        "SecretAccessKey": "secret",
        "Expiration": "2099-01-01T00:00:00Z",
        "SessionToken": "session",
    }


def test_controller_refusal_stops_the_credential_process(monkeypatch):
    responses = iter([403])

    def refuse(req, *, timeout):
        raise urllib.error.HTTPError(req.full_url, next(responses), "forbidden", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", refuse)
    with pytest.raises(urllib.error.HTTPError) as error:
        s3_credential_refresh.mint_from_controller("https://controller.test", "finished-task-token")
    assert error.value.code == 403
