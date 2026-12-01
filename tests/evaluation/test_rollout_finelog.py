# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
from finelog.client import FlushResult
from iris.runtime import telemetry
from marin.rollouts import finelog
from marin.rollouts.finelog import RUN_ATTEMPT_ID_ENV, RUN_ID_ENV, rollout_log, rollout_run_env
from rolloutengine.models import AttemptStarted, RolloutEvent, TraceMode


class _Table:
    def __init__(self) -> None:
        self.rows = []

    def write(self, rows) -> None:
        self.rows.extend(rows)

    def flush(self, timeout=None) -> FlushResult:
        return FlushResult.SUCCEEDED


class _Client:
    def __init__(self) -> None:
        self.tables: dict[str, _Table] = {}
        self.closed = False

    def get_table(self, namespace, schema, **_kwargs):
        return self.tables.setdefault(namespace, _Table())

    def close(self) -> None:
        self.closed = True


def _iris(monkeypatch, attempt_uid: str) -> _Client:
    """Run as attempt ``attempt_uid`` of the Iris job ``/job``, with Finelog replaced by ``_Client``."""
    job = SimpleNamespace(job_id="/job", task_id="/job/0", attempt_id=0, worker_id=None, attempt_uid=attempt_uid)
    context = SimpleNamespace(client=SimpleNamespace(resolve_endpoint=lambda endpoint: endpoint))
    monkeypatch.setattr(telemetry, "get_job_info", lambda: job)
    monkeypatch.setattr(telemetry, "get_iris_ctx", lambda: context)
    client = _Client()
    monkeypatch.setattr(finelog.LogClient, "connect", lambda *_args, **_kwargs: client)
    return client


async def _write_one_event(log) -> dict:
    observer = log.observer(group_id="dataset/row", repetition_index=2, retry_index=1)
    await observer.on_event(RolloutEvent("rollout", "task", 0, 0.0, AttemptStarted("chat", TraceMode.MESSAGES, "d")))
    (row,) = log.log.events.rows
    return row


async def test_a_child_job_writes_rows_under_its_parent_s_run(monkeypatch):
    _iris(monkeypatch, attempt_uid="orchestrator")
    for name, value in rollout_run_env("eval-1").items():
        monkeypatch.setenv(name, value)
    client = _iris(monkeypatch, attempt_uid="worker")

    async with rollout_log(phase="eval", content_fraction=1.0) as log:
        assert log is not None
        row = await _write_one_event(log)

    assert (row.run_id, row.run_attempt_id, row.phase) == ("eval-1", "iris:orchestrator", "eval")
    assert (row.group_id, row.repetition_index, row.retry_index) == ("dataset/row", 2, 1)
    assert client.closed


async def test_a_job_started_without_a_parent_run_uses_its_own(monkeypatch):
    _iris(monkeypatch, attempt_uid="worker")
    monkeypatch.delenv(RUN_ID_ENV, raising=False)
    monkeypatch.delenv(RUN_ATTEMPT_ID_ENV, raising=False)

    async with rollout_log(phase="eval", content_fraction=1.0) as log:
        assert log is not None
        row = await _write_one_event(log)

    assert (row.run_id, row.run_attempt_id) == ("/job", "iris:worker")


async def test_outside_iris_nothing_is_written(monkeypatch):
    monkeypatch.setattr(telemetry, "get_job_info", lambda: None)

    assert rollout_run_env("eval-1") == {}
    async with rollout_log(phase="eval", content_fraction=1.0) as log:
        assert log is None


async def test_an_unreachable_finelog_writes_nothing(monkeypatch):
    _iris(monkeypatch, attempt_uid="worker")

    def refuse(*_args, **_kwargs):
        raise ConnectionError("no log server")

    monkeypatch.setattr(finelog.LogClient, "connect", refuse)
    async with rollout_log(phase="eval", content_fraction=1.0) as log:
        assert log is None


async def test_a_client_whose_tables_fail_to_open_is_closed(monkeypatch):
    client = _iris(monkeypatch, attempt_uid="worker")

    def refuse(*_args, **_kwargs):
        raise ValueError("schema conflict")

    monkeypatch.setattr(client, "get_table", refuse)
    async with rollout_log(phase="eval", content_fraction=1.0) as log:
        assert log is None
    assert client.closed


pytestmark = pytest.mark.asyncio
