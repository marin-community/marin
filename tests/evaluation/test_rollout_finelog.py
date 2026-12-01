# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
from finelog.client import FlushResult
from marin.rollouts import finelog
from marin.rollouts.finelog import RUN_ATTEMPT_ID_ENV, RUN_ID_ENV, rollout_log, rollout_run_env


class _Table:
    def flush(self, timeout=None) -> FlushResult:
        return FlushResult.SUCCEEDED


class _Client:
    def __init__(self) -> None:
        self.closed = False

    def get_table(self, namespace, schema, **_kwargs):
        return _Table()

    def close(self) -> None:
        self.closed = True


def _iris(monkeypatch) -> _Client:
    """Run as an Iris job whose own run is ``/job`` and whose execution is ``iris-attempt``."""

    def resolve(*, run_id=None, execution_uid=None):
        return SimpleNamespace(
            endpoint="/system/log-server",
            resolver=lambda endpoint: endpoint,
            attributes={"run_id": run_id or "/job", "execution_uid": execution_uid or "iris-attempt"},
        )

    client = _Client()
    monkeypatch.setattr(finelog.runtime_telemetry, "resolve", resolve)
    monkeypatch.setattr(finelog.LogClient, "connect", lambda *_args, **_kwargs: client)
    return client


async def test_a_child_job_writes_rows_under_its_parent_s_run(monkeypatch):
    client = _iris(monkeypatch)
    for name, value in rollout_run_env("eval-1").items():
        monkeypatch.setenv(name, value)

    async with rollout_log(phase="eval", content_fraction=1.0) as log:
        assert log is not None
        assert (log.scope.run_id, log.scope.run_attempt_id, log.scope.phase) == ("eval-1", "iris-attempt", "eval")

    assert client.closed


async def test_a_job_started_without_a_parent_run_uses_its_own(monkeypatch):
    _iris(monkeypatch)
    monkeypatch.delenv(RUN_ID_ENV, raising=False)
    monkeypatch.delenv(RUN_ATTEMPT_ID_ENV, raising=False)

    async with rollout_log(phase="eval", content_fraction=1.0) as log:
        assert log is not None
        assert (log.scope.run_id, log.scope.run_attempt_id) == ("/job", "iris-attempt")


async def test_outside_iris_nothing_is_written(monkeypatch):
    monkeypatch.setattr(finelog.runtime_telemetry, "resolve", lambda **_kwargs: None)

    assert rollout_run_env("eval-1") == {}
    async with rollout_log(phase="eval", content_fraction=1.0) as log:
        assert log is None


async def test_an_unreachable_finelog_writes_nothing(monkeypatch):
    _iris(monkeypatch)

    def refuse(*_args, **_kwargs):
        raise ConnectionError("no log server")

    monkeypatch.setattr(finelog.LogClient, "connect", refuse)
    async with rollout_log(phase="eval", content_fraction=1.0) as log:
        assert log is None


pytestmark = pytest.mark.asyncio
