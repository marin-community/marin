# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from collections import Counter
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from threading import Event
from time import time
from types import SimpleNamespace
from typing import ClassVar

import pytest
from fastapi.testclient import TestClient
from finelog.client import LogClient
from finelog.client.log_client import Table
from finelog.embedded import require_embedded_server
from finelog.rpc import logging_pb2
from finelog.rpc.logging_connect import LogServiceClientSync
from finestore.compaction import compact_table
from finestore.reader import ReadView
from finestore.rl.rollouts import (
    ROLLOUT_CONVERSATIONS_TABLE,
    ChatMessage,
    GradeStatus,
    ModelGeneration,
    RolloutAttempt,
    RolloutConversation,
    RolloutFailure,
    RolloutLog,
    RolloutMessage,
    RolloutMetric,
    RolloutOutcome,
    RolloutRecord,
    RolloutToolCall,
)
from finestore.rl.run_records import AttemptRecord, RolloutMetadata, write_attempt
from finestore.testing.simulated_s3 import SimulatedS3, simulated_s3
from iris.cluster.stats.tables import CONTROLLER_TASK_ATTEMPT_NAMESPACE
from marin.rollouts.catalog import ROLLOUT_RUNS_NAMESPACE, RolloutRunKind, RolloutRunRecord, rollout_run_record
from marina.testing import SourceServices
from rigging.filesystem.storage_path import StoragePath
from rigging.task_errors import ErrorCategory, RetryDisposition
from rigging.timing import Duration, ExponentialBackoff
from tokenizers import Tokenizer, models

from infra.marina.apps.hublot.backend import app, output, queries, rollouts

HOUR_MS = 3_600_000
NOW = int(time()) * 1_000
START = NOW - 4 * HOUR_MS
END = START + 60_000
RUN_END = START + 2 * HOUR_MS
RECENT_ACTIVITY_MS = START + 50_000
JOB = "/fixtures/trainer's-run"
ARCHIVE = "s3://hublot-fixture/run-records"


@dataclass
class Telemetry:
    key_column: ClassVar[str] = "timestamp_ms"
    timestamp_ms: int
    name: str
    attributes_json: str
    body_json: str = "{}"
    value: float = 1.0
    cluster: str = "fixture"
    service: str = "marinskyrl"
    execution_uid: str = "iris:fixture"
    run_id: str = "example-run"
    job_id: str = JOB
    node_name: str = "worker"
    region: str = "fixture"
    process_index: int = 0
    resource_attributes_json: str = '{"internal_node_label":"worker-id"}'


@dataclass
class AttemptSnapshot:
    key_column: ClassVar[str] = "task_id"
    task_id: str
    attempt_uid: str
    started_at: datetime
    finished_at: datetime | None
    ts: datetime
    cluster: str = "fixture"
    job_id: str = JOB
    submitted_at_ms: int | None = None


@pytest.fixture
def finelog_url(tmp_path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    server = require_embedded_server()(log_dir=str(tmp_path))
    url = f"http://127.0.0.1:{server.port}"
    try:
        monkeypatch.setenv("HUBLOT_FINELOG_URL", url)
        yield url
    finally:
        server.stop()


@pytest.fixture
def telemetry(finelog_url: str) -> Iterator[Table]:
    with closing(LogClient.connect(finelog_url)) as client:
        table = client.get_table(queries.NAMESPACE, Telemetry, max_buffer_rows=110_000, max_buffer_bytes=64 * 2**20)
        updates = [
            Telemetry(
                START + offset,
                "work_completed",
                json.dumps({"work_kind": "consumed_sample", "step": step}),
            )
            for step, offset in enumerate((5_000, 20_000, 20_000, 20_000, 55_000, RUN_END - START - 5_000), start=1)
        ]
        labels = json.dumps(
            {
                "engine": "fixture-engine",
                "metric_source": "vllm",
                "source_kind": "histogram",
                "source_temporality": "cumulative_snapshot",
            }
        )
        timing = [
            Telemetry(
                START + offset + (sample == "count"), f"request_prefill_time_seconds_{sample}", labels, value=value
            )
            for offset, total, count in ((-5_000, 1.0, 10.0), (5_000, 2.0, 12.0))
            for sample, value in (("sum", total), ("count", count))
        ]
        timing.extend(
            Telemetry(START + offset + (sample == "sum"), f"request_decode_time_seconds_{sample}", labels, value=value)
            for offset, total, count in ((2_000, 0.0, 0.0), (7_000, 5.0, None), (12_000, 9.0, 3.0), (22_000, 17.0, 7.0))
            for sample, value in (("sum", total), ("count", count))
            if value is not None
        )
        generation = [
            Telemetry(START + offset, "generation_tokens_total", labels, value=value)
            for offset, value in (
                (-5_000, 10),
                (5_000, 110),
                (15_000, 210),
                (25_000, 310),
                (35_000, 410),
                (40_000, 5),
                (50_000, 105),
            )
        ]
        wait = Telemetry(
            timestamp_ms=END + 5_000,
            name="async_phase_window",
            attributes_json='{"phase":"rollout_wait","step":5}',
            body_json=json.dumps(
                {
                    "started_unix_ms": END - 2_000,
                    "finished_unix_ms": END + 5_000,
                    "duration_seconds": 7,
                    "unrelated_text": "unneeded field",
                }
            ),
        )
        table.write(
            [
                *updates,
                *timing,
                *generation,
                Telemetry(
                    START + 20_000,
                    "kv_cache_usage_perc",
                    '{"metric_source":"vllm","source_temporality":"current_snapshot","engine":"fixture-engine"}',
                    value=0.2,
                ),
                Telemetry(
                    START,
                    "lifecycle",
                    '{"role":"controller"}',
                    body_json='{"state":"started"}',
                ),
                Telemetry(RUN_END, "terminal", '{"role":"controller"}'),
                Telemetry(START + 80_000, "async_run_configuration", "{}", body_json='{"mini_batch_size":128}'),
                Telemetry(START + 85_000, "rollout_capacity", "{}", value=256),
                Telemetry(
                    START + 90_000,
                    "training_metric_value",
                    '{"metric":"async/performance/configured_inference_gpus"}',
                    value=8,
                ),
                Telemetry(START + 95_000, "training_metric_value", '{"metric":"generate/outcome/graded"}', value=4),
                wait,
                replace(wait, job_id=""),
                replace(updates[0], job_id="", value=99),
                replace(updates[0], timestamp_ms=START - 30_000, value=99),
            ]
        )
        assert table.flush(timeout=10) is not None
        yield table


@pytest.fixture
def api(telemetry: Table, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setattr(queries, "PAGE_ROWS", 2)
    with TestClient(app.create_api(SourceServices(name="hublot", data_url="", database=None))) as test_client:
        yield test_client


def rollout_fixture(
    attempt_id: str, rollout_id: str, *, size: int, task: str, eval_step: int | None = None, retry_index: int = 0
) -> RolloutRecord:
    attempt = RolloutAttempt(
        attempt_id=attempt_id,
        rollout_id=rollout_id,
        task_id=task,
        phase="train" if eval_step is None else "eval",
        evaluation="fixture-check" if eval_step is not None else None,
        policy_step=2 if eval_step is None else None,
        evaluation_step=eval_step,
        native_uid=f"{attempt_id}-{rollout_id}",
        group_id="group",
        repetition_index=0,
        retry_index=retry_index,
        finished_at_ms=START + size,
        harness="test-harness",
        sampling_json="{}",
        stop_reason="stop" if size else "turn_failed",
        outcome=RolloutOutcome(
            status=GradeStatus.GRADED if size else GradeStatus.INFRA_ERROR, reward=0.75 if size else None
        ),
    )
    if not size:
        return RolloutRecord(attempt, ())
    generation = ModelGeneration(
        prompt_token_ids=[4] * 100, response_token_ids=[6] * size, request_options_json="{}", stop_reason="stop"
    )
    messages = [
        RolloutMessage(message=ChatMessage(role="user", content="Inspect this repository")),
        RolloutMessage(
            message=ChatMessage(
                role="assistant",
                content="I'll list the files",
                tool_calls=[
                    RolloutToolCall(
                        id="tool-1",
                        name="list_dir",
                        arguments_json=json.dumps(json.dumps({"path": "src", "pattern": 'grep "TODO"'})),
                    )
                ],
            ),
            generation=generation,
        ),
        RolloutMessage(message=ChatMessage(role="tool", content="Found Straße.py", tool_call_id="tool-1")),
    ]
    conversations = (
        RolloutConversation(
            attempt_id=attempt_id,
            rollout_id=rollout_id,
            conversation_index=4,
            messages=[
                RolloutMessage(
                    message=ChatMessage(role="assistant", content="Follow-up"),
                    generation=generation.model_copy(update={"response_token_ids": [7, 8]}),
                )
            ],
        ),
        RolloutConversation(attempt_id=attempt_id, rollout_id=rollout_id, conversation_index=0, messages=messages),
    )
    return RolloutRecord(attempt, conversations)


@pytest.fixture
def saved_archive(finelog_url: str, archive_storage: SimulatedS3) -> SimulatedS3:
    with closing(LogClient.connect(finelog_url)) as client:
        table = client.get_table(ROLLOUT_RUNS_NAMESPACE, RolloutRunRecord)
        catalog = rollout_run_record(
            run_id="example-run",
            attempt_id="iris:fixture",
            run_kind=RolloutRunKind.REINFORCEMENT_LEARNING,
            producer="skyrl",
            status="succeeded",
            rollout_uri=str(StoragePath(ARCHIVE) / "sampled"),
            storage_format="skyrl_trajectory",
            job_id=JOB,
            attributes={"run_records_uri": ARCHIVE},
        )
        table.write([replace(catalog, timestamp_ms=RUN_END)])
        table.flush(timeout=10)
    return archive_storage


@pytest.fixture
def archive_storage() -> Iterator[SimulatedS3]:
    with simulated_s3(latency=0) as storage:
        with closing(RolloutLog(ARCHIVE)) as archive:
            archive.write(
                [rollout_fixture("train", f"rollout-{i}", size=i, task=f"Task {i:02d}") for i in range(1, 27)]
                + [
                    rollout_fixture("eval", "shared", size=300, task="Eval task", eval_step=50),
                    rollout_fixture("train", "shared", size=0, task="Failed retry", retry_index=1),
                ],
                {},
            )
        yield storage


def rollout_page(api: TestClient, path: str = "/rollouts", **params) -> dict:
    page = None

    def response_arrived() -> bool:
        nonlocal page
        response = api.get(path, params={"run": "iris:fixture", **params})
        assert response.status_code in (200, 202), response.text
        page = response.json()
        return response.status_code == 200

    ExponentialBackoff(initial=0.01, maximum=0.1, jitter=0).wait_until_or_raise(
        response_arrived, Duration.from_seconds(10), "Rollouts response did not settle"
    )
    assert page is not None
    return page


def test_live_window_tracks_inference_until_training_ends(api: TestClient, telemetry: Table) -> None:
    run = "iris:live"

    def window_end_after(offset: int, name: str, attributes: str) -> int:
        row = Telemetry(START + offset, name, attributes, execution_uid=run)
        telemetry.write([row])
        telemetry.flush(timeout=10)
        return api.get("/run", params={"run": run}).json()["window"]["to"]

    first = window_end_after(0, "work_completed", "{}")
    assert window_end_after(30_000, "generation_tokens_total", "{}") > first
    assert window_end_after(45_000, "training_metric_value", "{}") == START + 45_001
    end = window_end_after(60_000, "terminal", '{"role":"controller"}')
    assert window_end_after(70_000, "generation_tokens_total", "{}") == end


def test_live_poll_finds_late_trials_without_advancing_the_clock(api: TestClient, telemetry: Table) -> None:
    uid = "iris:incremental"
    run = f"fixture@{uid}@{JOB}"
    failure = Telemetry(
        END,
        "training_metric_value",
        '{"metric":"generate/outcome/submission_failure","step":"3"}',
        value=2,
        execution_uid=uid,
    )
    telemetry.write(
        [
            Telemetry(START, "lifecycle", '{"role":"controller"}', '{"state":"started"}', execution_uid=uid),
            replace(failure, timestamp_ms=START + 5000),
            failure,
        ]
    )
    telemetry.flush(timeout=10)
    # A live record can follow an archive whose highest Finelog sequence is negative.
    migrated = {"run": run, "overview": True, "after_seq": "-4000000000000000000"}
    opened = api.get("/run", params=migrated).json()
    assert opened["appended"] == opened["observations"] == 3
    assert opened["activity"] is None
    poll = {"run": run, "after_seq": opened["cursor"], "overview": True}
    assert api.get("/run", params=poll).json()["appended"] == 0

    late = replace(
        failure, timestamp_ms=END - 1000, value=8, attributes_json='{"metric":"generate/num_trials","step":"3"}'
    )
    telemetry.write([late, replace(late, job_id="/different-job", timestamp_ms=START)])
    telemetry.flush(timeout=10)
    update = api.get("/run", params=poll).json()
    assert update["latest_ms"] == opened["latest_ms"] == END
    assert update["appended"] == 1 and update["changed_ms"] == late.timestamp_ms
    params = {"run": run, **opened["window"]}
    tail = api.get("/window", params={**params, "since": update["changed_ms"]}).json()["rows"]
    assert [row["value"] for row in tail] == [8, 2]
    assert api.get("/window", params=params).json()["rows"][1:] == tail


def test_latest_worker_snapshot_separates_idle_incomplete_and_unknown(
    api: TestClient, telemetry: Table, finelog_url: str
) -> None:
    uid = "iris:collecting"
    run = {"run": f"fixture@{uid}@{JOB}", "overview": True}
    stamp = int(time() * 1000) - 20_000
    telemetry.write([Telemetry(stamp, "lifecycle", '{"role":"controller"}', '{"state":"started"}', execution_uid=uid)])

    def sample(offset: int, reporting: int, families: str) -> dict | None:
        body = json.dumps({"workers": 2, "reporting": reporting, "families": families, "unrelated": "private"})
        telemetry.write([Telemetry(stamp + offset, "rollout_response_activity", "{}", body, execution_uid=uid)])
        telemetry.flush(timeout=10)
        result = api.get("/run", params=run).json()
        assert result["latest_ms"] == stamp
        return result["activity"]

    active = sample(1, 2, '{"shell":[12,39000]}')
    assert active == {
        "workers": 2,
        "reporting": 2,
        "timestamp_ms": stamp + 1,
        "families": [{"family": "shell", "count": 12, "oldest_ms": 39000}],
    }
    owned = app.RunArchive(queries.Execution("fixture", uid, JOB), StoragePath(ARCHIVE), stamp)
    sidecar = app.hublot_api(lambda _: LogClient.connect(finelog_url), finelog_key=finelog_url, run_archive=owned)
    with TestClient(sidecar) as client:
        opened = client.get("/run", params=run).json()
        assert opened["activity"] == active and opened["appended"] == 1
        poll = client.get("/run", params={**run, "after_seq": opened["cursor"]}).json()
        assert poll["appended"] == 0

    idle = sample(3, 2, "{}")
    assert idle is not None and idle["families"] == []
    assert sample(2, 2, '{"shell":[1,40000]}') == idle
    assert sample(4, 1, "{}") == {"workers": 2, "reporting": 1, "timestamp_ms": stamp + 4}
    assert sample(5, 2, '{"broken":[-1,0]}') is None


def test_live_rollouts_reconcile_corrections_after_compaction(
    api: TestClient, saved_archive: SimulatedS3, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = rollout_page(api, sort="generated_tokens", limit=50)
    assert rollout_page(api, sort="generated_tokens", limit=50) == first
    before = saved_archive.log.snapshot()
    assert rollout_page(api, sort="generated_tokens", limit=50, known_commit=first["commit_id"]) == {
        "state": "unchanged"
    }
    assert rollout_page(api, "/rollout-tasks", known_commit=first["commit_id"]) == {"state": "unchanged"}
    assert saved_archive.log.delta(before).bytes_read < 1024

    with closing(RolloutLog(ARCHIVE)) as archive:
        archive.write([rollout_fixture("train", "late", size=0, task="Failed late")], {})
    assert rollout_page(api, known_commit=first["commit_id"])["total"] == first["total"] + 1
    with closing(RolloutLog(ARCHIVE)) as archive:
        archive.write([rollout_fixture("eval", "shared", size=400, task="Regraded", eval_step=50)], {})
    monkeypatch.setattr(app.archive, "_LARGE_SHARD_BYTES", 0)
    compact_table(ARCHIVE, ROLLOUT_CONVERSATIONS_TABLE)
    latest = rollout_page(api, sort="generated_tokens", limit=50)
    assert latest["rows"][0]["generated_tokens"] == 402
    assert latest["rows"][0]["task_id"] == "Regraded"
    [late] = [row for row in latest["rows"] if row["task_id"] == "Failed late"]
    assert (late["outcome"], late["generated_tokens"]) == ("infra_error", 0)
    monkeypatch.setattr(rollouts, "INDEX_IDLE_TIMEOUT", 0)
    assert rollout_page(api, commit_id=latest["commit_id"], sort="generated_tokens", limit=50) == latest
    assert rollout_page(api, commit_id=first["commit_id"], sort="generated_tokens", limit=50) == first


def test_pinned_table_and_live_refresh_share_the_reader(api: TestClient, saved_archive: SimulatedS3) -> None:
    first = rollout_page(api)
    with closing(RolloutLog(ARCHIVE)) as archive:
        archive.write([rollout_fixture("train", "late", size=3, task="Late")], {})
    current = rollout_page(api)
    assert current["total"] == first["total"] + 1
    assert current["latest_finish_ms"] == max(row["finished_at_ms"] for row in current["rows"])
    assert rollout_page(api, commit_id=first["commit_id"]) == first
    before = saved_archive.log.snapshot()
    assert rollout_page(api) == current
    assert rollout_page(api, commit_id=first["commit_id"], offset=25)["total"] == first["total"]
    assert saved_archive.log.delta(before).bytes_read < 1024


def test_rollouts_page_loads_lazily_and_sorts_all_saved_attempts(api: TestClient, saved_archive: SimulatedS3) -> None:
    requests_before = saved_archive.log.snapshot().requests
    assert api.get("/run", params={"run": "iris:fixture"}).status_code == 200
    assert saved_archive.log.snapshot().requests == requests_before
    top = rollout_page(api, sort="generated_tokens", order="desc", limit=25)
    assert top["total"] == 28
    assert len(top["rows"]) == 25
    first, *rest = top["rows"]
    assert first["task_id"] == "Eval task"
    assert (first["step"], first["generated_tokens"], first["longest_response_tokens"], first["tool_calls"]) == (
        50,
        302,
        300,
        1,
    )
    assert [row["generated_tokens"] for row in rest] == list(range(28, 4, -1))
    tail = rollout_page(api, sort="generated_tokens", order="desc", offset=25)
    assert [row["generated_tokens"] for row in tail["rows"]] == [4, 3, 0]
    failure = tail["rows"][-1]
    assert (failure["outcome"], failure["retry_index"], failure["reward"]) == ("infra_error", 1, None)


def test_task_summary_separates_samples_retries_and_evaluations(api: TestClient, saved_archive: SimulatedS3) -> None:
    task = "shared/task #1"
    first = rollout_fixture("run", "first", task=task, size=0)
    retry = rollout_fixture("run", "retry", task=task, size=80, retry_index=1)
    zero = rollout_fixture("run", "second", task=task, size=15)
    zero.attempt.repetition_index = 1
    zero.attempt.outcome.reward = 0
    timeout = rollout_fixture("run", "third", task=task, size=20)
    timeout.attempt.group_id = "other"
    timeout.attempt.failure = RolloutFailure(
        exception_type="AgentTimeoutError", category=ErrorCategory.AGENT, retry_disposition=RetryDisposition.PERMANENT
    )
    other = rollout_fixture("other", "first", task=task, size=10)
    other.attempt.policy_step = 10
    other.attempt.outcome = RolloutOutcome(status=GradeStatus.SUBMISSION_FAILURE, reward=0)
    evaluation = rollout_fixture("eval", "first", task=task, size=90, eval_step=5)
    evaluation.attempt.outcome = RolloutOutcome(status=GradeStatus.UNAVAILABLE, reward=None)
    with closing(RolloutLog(ARCHIVE)) as archive:
        archive.write([first, retry, zero, timeout, other, evaluation], {})

    tasks = rollout_page(api, "/rollout-tasks", q="shared")
    assert tasks["total"] == 2
    worst, ungraded = tasks["rows"]
    assert (worst["task_id"], worst["phase"], worst["longest_response_tokens"]) == (task, "train", 80)
    assert (worst["failures"], worst["attempts"], worst["retries"], worst["samples"]) == (3, 5, 1, 4)
    assert worst["submission_failures"] == 1
    estimates = rollout_page(api, "/failed-submissions", run=f"fixture@iris:fixture@{JOB}", **{"from": START, "to": END})
    assert estimates == {"count": 1, "tokens": 12, "longest": 12}
    assert ungraded["failures"] == 0
    assert worst["conversation_seconds"] is None
    assert not tasks["has_timing"]
    attempts = rollout_page(api, task=task, phase="train", sort="sample", order="asc")
    assert attempts["total"] == 5
    assert [r["step"] for r in attempts["rows"]] == [2, 2, 2, 2, 10]
    pairs = {(r["attempt_id"], r["rollout_id"]): r for r in attempts["rows"]}
    assert pairs["run", "first"]["sample"] == pairs["run", "retry"]["sample"]
    assert len({r["sample"] for r in attempts["rows"]}) == 4
    assert pairs["run", "third"]["error_type"] == "AgentTimeoutError"
    assert pairs["run", "second"]["reward"] == 0
    [panel] = rollout_page(api, task=task, phase="eval", evaluation="fixture-check")["rows"]
    assert panel["attempt_id"] == "eval"


def test_measured_duration_sort_keeps_zero_and_pages_into_pinned_failures(
    api: TestClient, saved_archive: SimulatedS3, monkeypatch: pytest.MonkeyPatch
) -> None:
    zero = rollout_fixture("train", "zero", task="Timed", size=7)
    zero.attempt.metrics = [RolloutMetric(name="timing/conversation", value=0.0)]
    slow = rollout_fixture("train", "slow", task="Timed", size=1)
    slow.attempt.metrics = [RolloutMetric(name="timing/conversation", value=92.5)]
    failure = rollout_fixture("train", "failed", task="Timed", size=0)
    failure.attempt.metrics = [RolloutMetric(name="timing/grading", value=999.0)]
    failure.attempt.outcome.reason = "Worker lost"
    with closing(RolloutLog(ARCHIVE)) as archive:
        archive.write([slow, zero, failure], {})
    tasks = rollout_page(api, "/rollout-tasks", sort="conversation_seconds", limit=1)
    [timed] = tasks["rows"]
    assert (timed["task_id"], timed["conversation_seconds"], timed["measured"]) == ("Timed", 92.5, 2)
    params = dict(task="Timed", phase="train", commit_id=tasks["commit_id"], sort="conversation_seconds", order="asc")
    page = rollout_page(api, **params, limit=2)
    assert [r["conversation_seconds"] for r in page["rows"]] == [0, 92.5]
    with closing(RolloutLog(ARCHIVE)) as archive:
        archive.write([rollout_fixture("train", "failed", task="Replaced", size=4)], {})
    monkeypatch.setattr(rollouts, "INDEX_IDLE_TIMEOUT", 0)
    tail = rollout_page(api, **params, offset=2)
    assert tail["commit_id"] == tasks["commit_id"]
    [row] = tail["rows"]
    assert row["conversation_seconds"] is None
    response = api.get(
        "/rollout",
        params={
            "run": "iris:fixture",
            "attempt": row["attempt_id"],
            "rollout": row["rollout_id"],
            "commit_id": tail["commit_id"],
        },
    )
    record = response.json()["record"]
    assert record["attempt"]["outcome"]["reason"] == "Worker lost"
    assert record["conversations"] == []


def test_rollouts_without_catalog_or_startup_record_are_unavailable(api: TestClient) -> None:
    assert rollout_page(api)["state"] == "absent"


def test_run_archive_serves_only_its_own_execution_without_finelog(archive_storage: SimulatedS3) -> None:
    other = "iris:other-execution"
    execution = queries.Execution("fixture", "iris:fixture", JOB)
    owned = app.RunArchive(execution, StoragePath(ARCHIVE), RUN_END, attempt_id="train")
    sidecar = app.hublot_api(lambda _: LogClient.connect("http://127.0.0.1:1"), finelog_key="sidecar", run_archive=owned)

    with TestClient(sidecar) as client:
        assert client.get("/run", params={"run": JOB}).json()["run"]["id"] == execution.link_id
        page = rollout_page(client)
        assert page["total"] == 27
        assert client.get("/rollout", params={"run": JOB, "attempt": "eval", "rollout": "shared"}).status_code == 404
        other_attempt = {"run": JOB, "attempt": "eval", "commit_id": page["commit_id"]}
        assert client.post("/decode", params=other_attempt, json=[1]).status_code == 404
        assert client.get("/rollouts", params={"run": other}).status_code == 404
        assert client.get("/rollouts", params={"run": f"fixture@{other}@{JOB}"}).status_code == 404
        assert client.get("/rollouts", params={"run": "other-run"}).status_code == 404
        detail = client.get("/rollout", params={"run": other, "attempt": "train", "rollout": "rollout-1"})
        assert detail.status_code == 404
        foreign = {"run": f"fixture@{other}@{JOB}", "from": str(RUN_END - 10000), "to": str(RUN_END)}
        for route in ("/window", "/samples", "/buffer"):
            assert client.get(route, params=foreign).status_code == 404


def test_rollout_detail_uses_the_snapshot_shown_in_the_table(
    api: TestClient, saved_archive: SimulatedS3, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = rollout_page(api, sort="longest_response_tokens", order="desc")
    first = page["rows"][0]
    assert first["longest_response_tokens"] == 300
    with closing(RolloutLog(ARCHIVE)) as archive:
        archive.write([rollout_fixture("eval", "shared", size=350, task="Revised eval task", eval_step=50)], {})

    monkeypatch.setattr(rollouts, "INDEX_IDLE_TIMEOUT", 0)
    response = api.get(
        "/rollout",
        params={"run": "iris:fixture", "attempt": "eval", "rollout": "shared", "commit_id": page["commit_id"]},
    )
    assert response.status_code == 200
    detail = response.json()
    assert detail["commit_id"] == page["commit_id"]
    assert detail["record"]["attempt"]["task_id"] == first["task_id"]
    assert detail["counts"]["longest_response_tokens"] == first["longest_response_tokens"]


def test_decode_uses_only_the_pinned_attempt_tokenizer(
    api: TestClient, saved_archive: SimulatedS3, monkeypatch: pytest.MonkeyPatch
) -> None:
    params = {"run": "iris:fixture", "attempt": "train"}
    missing = {**params, "commit_id": rollout_page(api)["commit_id"]}
    assert api.post("/decode", params=missing, json=[1]).status_code == 422

    metadata = RolloutMetadata(
        tokenizer_uri=output._REPO,
        tokenizer_revision=output._REVISION,
        tokenizer_fingerprint=output._VOCAB,
        inference_backend="vllm",
    )
    record = AttemptRecord(run_id="example-run", attempt_id="train", rollout_metadata=metadata)
    root = str(StoragePath(ARCHIVE).parent)
    write_attempt(root, record)
    pinned = {**params, "commit_id": rollout_page(api, known_commit=missing["commit_id"])["commit_id"]}
    changed = metadata.model_copy(update={"tokenizer_fingerprint": "other"})
    write_attempt(root, record.model_copy(update={"rollout_metadata": changed}))

    def unavailable(*_args: object, **_kwargs: object) -> str:
        raise RuntimeError("Cannot send a request, as the client has been closed.")

    monkeypatch.setattr(output, "hf_hub_download", unavailable)
    failure = api.post("/decode", params=pinned, json=[1])
    assert failure.status_code == 422
    assert failure.json()["error"]

    tokenizer = Tokenizer(models.WordLevel({"answer": 0}))
    tokenizer.add_special_tokens(["<|start_think|>"])
    monkeypatch.setattr(output, "_tokenizer", lambda: tokenizer)
    current = {**params, "commit_id": rollout_page(api, known_commit=pinned["commit_id"])["commit_id"]}
    rejected = api.post("/decode", params=current, json=[1])
    assert rejected.status_code == 422
    assert rejected.json()["error"]
    assert api.post("/decode", params=pinned, json=[1, 0]).json()["text"] == "<|start_think|> answer"
    assert api.post("/decode", params=pinned, json=[2]).status_code == 422
    assert api.post("/decode", params=pinned, json=[]).status_code == 422


def test_rollout_search_starts_on_demand_and_leaves_the_table_ready(
    api: TestClient, saved_archive: SimulatedS3, monkeypatch: pytest.MonkeyPatch
) -> None:
    started = Event()
    release = Event()
    find_matches = rollouts._find_rollout_matches

    def delayed_search(view: ReadView, term: str, attempt_id: str | None) -> tuple[rollouts.SearchHit, ...]:
        started.set()
        assert release.wait(timeout=10)
        return find_matches(view, term, attempt_id)

    monkeypatch.setattr(rollouts, "_find_rollout_matches", delayed_search)
    assert rollout_page(api)["total"] == 28
    assert not started.is_set()

    monkeypatch.setattr(app, "INDEX_WAIT", 0.1)
    try:
        pending = api.get("/rollouts", params={"run": "iris:fixture", "q": "FOLLOW-UP"})
        assert pending.status_code == 202
        assert pending.json()["stage"] == "search"
        assert started.wait(timeout=5)
        longest = rollout_page(api, sort="generated_tokens", order="desc")["rows"][0]
        assert (longest["attempt_id"], longest["rollout_id"], longest["generated_tokens"]) == ("eval", "shared", 302)
    finally:
        release.set()

    result = rollout_page(api, q="FOLLOW-UP", sort="generated_tokens", order="desc")
    assert result["total"] == 27
    assert result["rows"][0]["match"]["conversation_index"] == 4


def test_rollout_detail_uses_the_selected_execution_startup_log(
    api: TestClient, finelog_url: str, archive_storage: SimulatedS3
) -> None:
    foreign_root = str(StoragePath(ARCHIVE) / "wrong-cluster")
    with closing(RolloutLog(foreign_root)) as foreign:
        foreign.write([rollout_fixture("eval", "shared", size=5, task="Wrong cluster")], {})
    with closing(LogClient.connect(finelog_url)) as client:
        catalog = client.get_table(ROLLOUT_RUNS_NAMESPACE, RolloutRunRecord)
        other_attempt = rollout_run_record(
            run_id="example-run",
            attempt_id="iris:foreign",
            run_kind=RolloutRunKind.REINFORCEMENT_LEARNING,
            producer="skyrl",
            status="succeeded",
            rollout_uri=foreign_root,
            storage_format="finestore",
            job_id=JOB,
        )
        catalog.write([replace(other_attempt, timestamp_ms=RUN_END)])
        assert catalog.flush(timeout=10) is not None
    with closing(LogServiceClientSync(finelog_url)) as logs:
        for job, cluster, epoch_ms, uri in (
            (JOB, "fixture", START + 1000, ARCHIVE),
            (JOB, "other-cluster", START + 1000, foreign_root),
            (JOB + "-other", "fixture", START + 1000, str(StoragePath(ARCHIVE) / "wrong-job")),
            (JOB, "fixture", START - HOUR_MS, str(StoragePath(ARCHIVE) / "old-execution")),
        ):
            logs.push_logs(
                logging_pb2.PushLogsRequest(
                    key=job + "/0:0",
                    cluster=cluster,
                    entries=[
                        logging_pb2.LogEntry(
                            timestamp=logging_pb2.Timestamp(epoch_ms=epoch_ms),
                            source="stdout",
                            data="[rl-iris] Run records: " + uri,
                        )
                    ],
                )
            )
    response = api.get("/rollout", params={"run": "iris:fixture", "attempt": "eval", "rollout": "shared"})
    assert response.status_code == 200, response.text
    assert response.json()["record"]["attempt"]["task_id"] == "Eval task"


@pytest.mark.parametrize("queue_wait", [120_000, 2 * HOUR_MS], ids=["short-queue", "delayed-controller"])
def test_rollout_detail_matches_the_child_launched_by_its_coordinator(
    api: TestClient, telemetry: Table, finelog_url: str, archive_storage: SimulatedS3, queue_wait: int
) -> None:
    coordinator = "/fixtures/coordinator"
    execution = "iris:coordinated"
    job = coordinator + "/control"
    launch_ms = START - queue_wait
    telemetry.write(
        [
            Telemetry(
                START,
                "lifecycle",
                '{"role":"controller"}',
                body_json='{"state":"started"}',
                execution_uid=execution,
                job_id=job,
            ),
            Telemetry(
                RUN_END,
                "terminal",
                '{"role":"controller"}',
                execution_uid=execution,
                job_id=job,
            ),
        ]
    )
    assert telemetry.flush(timeout=10) is not None
    with closing(LogClient.connect(finelog_url)) as client:
        attempts = client.get_table(CONTROLLER_TASK_ATTEMPT_NAMESPACE, AttemptSnapshot)
        start_at = datetime.fromtimestamp(START / 1000, UTC)
        attempts.write(
            [
                AttemptSnapshot(
                    job + "/0",
                    execution.removeprefix("iris:"),
                    start_at,
                    None,
                    start_at,
                    job_id=job,
                    submitted_at_ms=launch_ms + 1000,
                )
            ]
        )
        assert attempts.flush(timeout=10) is not None
    with closing(LogServiceClientSync(finelog_url)) as logs:
        logs.push_logs(
            logging_pb2.PushLogsRequest(
                key=coordinator + "/0:0",
                cluster="fixture",
                entries=[
                    logging_pb2.LogEntry(
                        timestamp=logging_pb2.Timestamp(epoch_ms=launch_ms),
                        source="stderr",
                        data=line,
                    )
                    for line in (
                        "[rl-iris] Job:        /user/sibling",
                        "[rl-iris] Run records: " + str(StoragePath(ARCHIVE) / "sibling"),
                        "[rl-iris] Job:        /user/control",
                        "[rl-iris] Run records: " + ARCHIVE,
                    )
                ],
            )
        )
    response = api.get("/rollout", params={"run": execution, "attempt": "eval", "rollout": "shared"})
    assert response.status_code == 200, response.text
    assert response.json()["record"]["attempt"]["task_id"] == "Eval task"


@pytest.mark.parametrize("term", ["REPOSITORY", "I'LL LIST", "LIST_DIR", "STRASSE.PY", "FOLLOW-UP"])
def test_rollouts_search_finds_text_beyond_the_first_page_and_returns_exact_field(
    api: TestClient,
    saved_archive: SimulatedS3,
    term: str,
) -> None:
    page = rollout_page(api, q=term, sort="generated_tokens", order="asc", offset=25)
    assert page["total"] == 27
    top = page["rows"][-1]
    assert (top["attempt_id"], top["rollout_id"]) == ("eval", "shared")
    response = api.get("/rollout", params={"run": "iris:fixture", "attempt": "eval", "rollout": "shared"})
    assert response.status_code == 200, response.text
    detail = response.json()
    record = detail["record"]
    assert record["attempt"]["evaluation_step"] == 50
    assert detail["counts"] == {"generated_tokens": 302, "longest_response_tokens": 300, "tool_calls": 1}
    assert [chat["conversation_index"] for chat in record["conversations"]] == [0, 4]
    match = top["match"]
    value = next(chat for chat in record["conversations"] if chat["conversation_index"] == match["conversation_index"])
    for key in match["path"]:
        value = value[key]
    assert term.casefold() in value.casefold()
    assert term.casefold() in match["snippet"].casefold()
    wrong_attempt = api.get("/rollout", params={"run": "iris:fixture", "attempt": "unknown", "rollout": "shared"})
    assert wrong_attempt.status_code == 404


@pytest.mark.parametrize("term", ['"PATH"', 'GREP "TODO"'])
def test_rollout_search_matches_json_encoded_provider_arguments(
    api: TestClient, saved_archive: SimulatedS3, term: str
) -> None:
    [row] = rollout_page(api, q=term, limit=1)["rows"]
    assert (match := row["match"])["conversation_index"] == 0
    assert match["path"] == ["messages", 1, "message", "tool_calls", 0, "arguments_json"]
    assert term.casefold() in match["snippet"].casefold()


def test_rollout_search_uses_the_latest_conversation(api: TestClient, saved_archive: SimulatedS3) -> None:
    updated = rollout_fixture("eval", "shared", size=350, task="Revised eval task", eval_step=50)
    followup, initial = updated.conversations
    initial = initial.model_copy(update={"messages": initial.messages[:-1]})
    with closing(RolloutLog(ARCHIVE)) as archive:
        archive.write([replace(updated, conversations=(followup, initial))], {})

        page = rollout_page(api, sort="generated_tokens", order="desc")
        assert page["rows"][0]["generated_tokens"] == 352
        hits = rollout_page(api, q="STRASSE.PY", sort="generated_tokens", order="desc")
    assert hits["total"] == 26
    assert all(row["attempt_id"] != "eval" for row in hits["rows"])


def test_rollout_detail_rejects_a_manifest_outside_the_archive(
    api: TestClient, saved_archive: SimulatedS3, tmp_path: Path
) -> None:
    head = StoragePath(ARCHIVE) / "HEAD"
    pointer = json.loads(head.read_bytes())
    outside = tmp_path / "manifest.json"
    outside.write_bytes(StoragePath(pointer["manifest_path"]).read_bytes())
    pointer["manifest_path"] = outside.as_uri()
    head.write_text(json.dumps(pointer))

    response = api.get("/rollout", params={"run": "iris:fixture", "attempt": "eval", "rollout": "shared"})
    assert response.status_code == 502


@pytest.fixture
def recorded_history(telemetry: Table, finelog_url: str) -> dict[str, tuple[int, int | None]]:
    recent_start = NOW - app.LOOKBACK_DAYS * app.DAY_MS
    historical: dict[str, tuple[int, int | None]] = {
        "iris:older": (recent_start - 6 * app.DAY_MS, recent_start - 5 * app.DAY_MS),
        "iris:crossing": (recent_start - 2 * HOUR_MS, recent_start + HOUR_MS),
        "iris:long-crossing": (recent_start - 9 * app.DAY_MS, recent_start + HOUR_MS),
        "iris:long-finished": (recent_start - 10 * app.DAY_MS, recent_start - app.DAY_MS),
        "iris:long-active": (recent_start - 3 * app.DAY_MS, None),
    }
    with closing(LogClient.connect(finelog_url)) as client:
        attempts = client.get_table(CONTROLLER_TASK_ATTEMPT_NAMESPACE, AttemptSnapshot)
        for uid, (start, end) in historical.items():
            last_event = (
                Telemetry(end, "terminal", '{"role":"controller"}', execution_uid=uid, run_id=uid)
                if end is not None
                else Telemetry(RECENT_ACTIVITY_MS, "rollout_queue_depth", "{}", execution_uid=uid, run_id=uid)
            )
            telemetry.write(
                [
                    Telemetry(
                        start, "lifecycle", '{"role":"controller"}', '{"state":"started"}', execution_uid=uid, run_id=uid
                    ),
                    last_event,
                ]
            )
            # The worker lifetime is wider than SkyRL's recorded lifetime.
            archive_start = datetime.fromtimestamp((start - 40_000) / 1000, UTC)
            archive_end = (
                datetime.fromtimestamp((end + 90_000) / 1000, UTC)
                if end is not None and uid in ("iris:crossing", "iris:long-finished")
                else None
            )
            attempts.write(
                [
                    AttemptSnapshot(
                        JOB + "/0", uid.removeprefix("iris:"), archive_start, archive_end, archive_end or archive_start
                    )
                ]
            )
        assert attempts.flush(timeout=10) is not None
    assert telemetry.flush(timeout=10) is not None
    return historical


def test_performance_evidence(api: TestClient, telemetry: Table, finelog_url: str) -> None:
    t = END - END % 240000 + 240000
    with closing(LogServiceClientSync(finelog_url)) as logs:
        logs.push_logs(
            logging_pb2.PushLogsRequest(
                key=JOB + "/0:0",
                cluster="fixture",
                entries=[
                    logging_pb2.LogEntry(
                        timestamp=logging_pb2.Timestamp(epoch_ms=t),
                        source="stdout",
                        data='trainer | WANDB_MIRROR kind=train step=41 metrics={"policy/loss_tokens": 600, '
                        '"rollout/nonzero_advantage_tokens": 450}',
                    )
                ],
            )
        )
    rows = [
        Telemetry(t, "work_completed", '{"step":"41","work_kind":"consumed_loss_token"}', value=600),
        Telemetry(t, "training_metric_value", '{"step":"41","metric":"async/staleness_tokens_mean"}', value=5),
        Telemetry(
            t,
            "rollout_group_disposition",
            '{"step":"41","disposition":"consumed"}',
            '{"dwell_seconds":200,"response_tokens":900}',
        ),
        Telemetry(t, "rollout_group_disposition", '{"step":"41","disposition":"stale"}', '{"response_tokens":100}'),
        Telemetry(t, "rollout_buffer_snapshot", "{}", '{"stage":"wait","step":41}'),
        Telemetry(t, "rollout_wait_seconds", '{"wait":"env_queue","stat":"sum"}', value=7),
        Telemetry(t, "rollout_waits", '{"wait":"env_await"}', value=20),
    ]
    for engine, hits, requests in [(1, 1, 10), (2, 90, 100), (3, 40, 100)]:
        for i in range(-1, 16):
            for name, value in [
                ("prefix_cache_hits_total", hits * (i + 1) if engine != 3 or i < 14 else 0),
                ("prompt_tokens_total", 400 * (i + 1)),
                ("request_generation_tokens_sum", 100 * (i + 1)),
                ("request_decode_time_seconds_sum", engine * (i + 1)),
                ("prefix_cache_queries_total", requests * (i + 1)),
                ("num_requests_running", engine),
            ]:
                # A missing timing counter in one minute excludes this engine from all four.
                if engine == 1 and i == 7 and name == "request_decode_time_seconds_sum":
                    continue
                rows.append(
                    Telemetry(
                        t + i * 15000, name, '{"metric_source":"vllm","engine":"0"}', process_index=engine, value=value
                    )
                )
    telemetry.write(rows + [replace(row, execution_uid="iris:other") for row in rows])
    telemetry.flush(timeout=10)
    params = {"run": f"fixture@iris:fixture@{JOB}", "from": t - 60000, "to": t + 240000}
    response = api.get("/performance", params=params)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["snapshots"] == [{"stage": "wait", "step": 41}]
    step = next(row for row in data["steps"] if row["step"] == 41)
    assert step["nonzero"] == 450
    assert (step["token_age"], step["dwell"], step["generated"], step["rejected"]) == (5, 200, 1000, 100)
    assert data["waits"][0]["env_queue"] == 7
    assert data["waits"][0]["calls"] == 20
    assert [(m["matched_engines"], m["decode"], m["tokens"]) for m in data["fleet"]] == [(2, 20, 800)] * 4
    minute = data["fleet"][0]
    assert (minute["inputs"], minute["prompt"]) == (2, 3200)
    assert (minute["engines"], minute["running"], minute["pairs"], minute["hits"], minute["queries"]) == (
        3,
        2,
        2,
        364,
        440,
    )


def test_full_window_reads_every_update_for_the_selected_execution(api: TestClient) -> None:
    window = {"from": START, "to": END}
    ambiguous = api.get("/run", params={"run": "example-run"})
    assert ambiguous.status_code == 409
    choices = {choice["job_id"]: choice["id"] for choice in ambiguous.json()["choices"]}

    params = {"run": choices[JOB], **window}
    resolved = api.get("/run", params={"run": choices[JOB]})
    assert resolved.status_code == 200, resolved.json()
    assert resolved.json()["window"] == {"from": START, "to": RUN_END + 1}
    assert "rows" not in resolved.json()

    response = api.get("/window", params=params)
    assert response.status_code == 200, response.json()
    assert response.headers["cache-control"] == "private, no-store"
    payload = response.json()
    updates = [row for row in payload["rows"] if row["name"] == "work_completed"]
    assert [row["attributes_json"]["step"] for row in updates] == [1, 2, 3, 4, 5]
    assert [row["value"] for row in updates] == [1.0] * 5
    assert {row["name"] for row in payload["rows"]} == {"work_completed", "async_phase_window"}
    waits = [row for row in payload["rows"] if row["name"] == "async_phase_window"]
    assert [row["body_json"] for row in waits] == [
        {"duration_seconds": 7, "started_unix_ms": END - 2_000, "finished_unix_ms": END + 5_000}
    ]

    detail = api.get("/window", params={**params, "card": "inferenceTiming"})
    assert detail.status_code == 200, detail.json()
    timing = [row for row in detail.json()["rows"] if row["name"].startswith("request_prefill")]
    assert all(row["name"].startswith("request_prefill_time_seconds_") for row in timing)
    assert [(row["timestamp_ms"], row["value"]) for row in timing] == [
        (START - 5_000, 1.0),
        (START - 4_999, 10.0),
        (START + 5_000, 2.0),
        (START + 5_001, 12.0),
    ]
    assert len({row["engineSeries"] for row in timing}) == 1
    assert "internal_node_label" not in detail.text

    other = api.get("/window", params={"run": choices[""], **window})
    assert other.status_code == 200
    assert [row["value"] for row in other.json()["rows"] if row["name"] == "work_completed"] == [99.0]


def test_long_run_overview_uses_recorded_window(api: TestClient) -> None:
    resolved = api.get("/run", params={"run": "iris:fixture"})
    assert resolved.status_code == 200, resolved.json()
    payload = resolved.json()
    assert payload["window"] == {"from": START, "to": RUN_END + 1}
    params = {"run": payload["run"]["id"], **payload["window"]}

    overview = api.get("/window", params=params)
    assert overview.status_code == 200, overview.json()
    timeline = overview.json()
    steps = [row["attributes_json"]["step"] for row in timeline["rows"] if row["name"] == "work_completed"]
    assert steps == [1, 2, 3, 4, 5, 6]
    assert timeline["configuration"] == {"mini_batch_size": 128}
    assert timeline["runSettings"] == {
        "inferenceGpus": 8,
        "policyGpus": None,
        "bufferCapacity": 256,
        "separateGrading": True,
    }


def test_dense_run_opens_with_phases_and_rollout_buckets(api: TestClient, telemetry: Table) -> None:
    attempt = Telemetry(
        START + 25_000,
        "rollout_call",
        '{"outcome":"success"}',
        json.dumps({"started_unix_ms": START + 5_000, "finished_unix_ms": START + 25_000, "response_tokens": 12}),
    )
    attempt_count = 108_001
    telemetry.write([attempt] * attempt_count + [replace(attempt, execution_uid="iris:other")])
    assert telemetry.flush(timeout=15) is not None
    telemetry.write([Telemetry(START + 20_000, "rollout_capacity", "{}", value=256)] * attempt_count)
    assert telemetry.flush(timeout=15) is not None

    resolved = api.get("/run", params={"run": "iris:fixture"})
    assert resolved.status_code == 200, resolved.json()
    run = resolved.json()
    params = {"run": run["run"]["id"], **run["window"]}
    overview = api.get("/window", params=params)
    assert overview.status_code == 200, overview.json()
    rows = overview.json()["rows"]
    assert not any(row["name"] == "rollout_call" for row in rows)
    assert overview.json()["runSettings"]["bufferCapacity"] == 256
    assert any(
        row["name"] == "async_phase_window" and row["body_json"]["started_unix_ms"] == END - 2_000 for row in rows
    )
    assert run["window"] == {"from": START, "to": RUN_END + 1}

    response = api.get("/window", params={**params, "card": "rolloutMetrics"})
    assert response.status_code == 200, response.json()
    summary = response.json()
    assert 0 < len(summary["buckets"]) < 20
    values = {row["name"]: row["value"] for row in summary["buckets"]}
    assert values["promptItems"] == values["completed"] == values["activeAttempts"] == attempt_count
    assert values["attemptTime"] == 20
    assert values["handoffTokens"] == 12 * attempt_count


def test_dense_timeline_keeps_all_phases_across_cursors(
    api: TestClient, telemetry: Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(queries, "PAGE_ROWS", 24_000)
    phase_count = 108_001
    end = START + 125_000
    phase = Telemetry(
        end,
        "async_phase_window",
        '{"phase":"training","step":"2"}',
        json.dumps({"started_unix_ms": end - 500, "finished_unix_ms": end}),
    )
    telemetry.write([phase] * phase_count)
    assert telemetry.flush(timeout=15) is not None

    params = {"run": f"fixture@iris:fixture@{JOB}", "from": START, "to": RUN_END + 1}
    assert api.get("/window", params=params).status_code == 422
    page_params = {**params, "view": "phases"}
    # Migrated phase pages use the same signed cursor as live polls.
    page_params["phase_cursor"] = f"{params['from']}:-4000000000000000000"
    seen_cursors: set[str] = set()
    seen_phases: set[int] = set()
    while True:
        reply = api.get("/window", params=page_params)
        assert reply.status_code == 200, reply.json()
        page = reply.json()
        seen_phases.update(
            row["seq"]
            for row in page["rows"]
            if row["name"] == "async_phase_window" and row["body_json"]["finished_unix_ms"] == end
        )
        cursor = page["nextPhase"]
        if cursor is None:
            break
        assert cursor not in seen_cursors
        seen_cursors.add(cursor)
        page_params["phase_cursor"] = cursor
    assert len(seen_phases) == phase_count


def test_long_range_inference_summaries_match_their_tab_metrics(api: TestClient) -> None:
    params = {"run": f"fixture@iris:fixture@{JOB}", "from": START, "to": RUN_END + 1}
    summary = api.get("/window", params={**params, "card": "generation"})
    assert summary.status_code == 200, summary.json()
    assert summary.json()["bucketMs"] == 30_000
    assert [row["value"] for row in summary.json()["buckets"]] == pytest.approx([300, 150])
    inference = api.get("/window", params={**params, "card": "inferenceTiming"})
    assert inference.status_code == 200, inference.json()
    timing = {row["name"]: (row["value"], row["requests"]) for row in inference.json()["buckets"]}
    assert timing["request_prefill_time_seconds_sum"] == pytest.approx((0.5, 1))
    assert timing["request_decode_time_seconds_sum"] == pytest.approx((8, 4))
    cache = api.get("/window", params={**params, "card": "inferenceCache"})
    assert cache.status_code == 200, cache.json()
    [bucket] = cache.json()["buckets"]
    assert bucket["name"] == "kv_cache_usage_perc"
    assert (bucket["value"], bucket["engines"]) == pytest.approx((0.2, 1))

    defaults = api.get("/window", params={**params, "card": "inferenceDefaults"})
    other = api.get("/window", params={**params, "card": "inferenceOtherTabs"})
    assert defaults.status_code == other.status_code == 200
    assert defaults.json()["buckets"] == summary.json()["buckets"]
    assert other.json()["buckets"] == sorted(
        inference.json()["buckets"] + cache.json()["buckets"], key=lambda row: (row["bucket_start"], row["name"])
    )
    cursor = defaults.json()["next"]
    assert cursor == START + app.INFERENCE_TAB_FIRST_PAGE_MS
    rest = api.get("/window", params={**params, "card": "inferenceDefaults", "after": cursor})
    assert rest.status_code == 200
    assert rest.json()["next"] is None
    assert rest.json()["buckets"] == []

    fleet = api.get("/window", params={**params, "to": END, "card": "fleet"})
    assert fleet.status_code == 200, fleet.json()
    buckets = fleet.json()["buckets"]
    assert {row["name"] for row in buckets} == {"generation_tokens_total"}
    assert [row["value"] for row in buckets] == pytest.approx([300, 150])


def test_rollout_finishes_credit_earlier_buckets_once(api: TestClient, telemetry: Table) -> None:
    minute = 60_000
    spans = [
        (START + 10 * minute, START + 99 * minute),
        (START + 10 * minute + 1_000, START + 40 * minute),
        (START + 126 * minute, START + 128 * minute),
    ]
    telemetry.write(
        [
            Telemetry(
                finish,
                "rollout_call",
                '{"outcome":"success"}',
                json.dumps({"started_unix_ms": start, "finished_unix_ms": finish}),
            )
            for start, finish in spans
        ]
    )
    assert telemetry.flush(timeout=5) is not None

    end = START + 180 * minute
    params = {"run": f"fixture@iris:fixture@{JOB}", "from": START, "to": end, "card": "rolloutMetrics"}
    counts: Counter[tuple[str, int]] = Counter()
    coverage = []
    for _ in range(3):
        response = api.get("/window", params=params)
        assert response.status_code == 200, response.json()
        payload = response.json()
        bucket_ms = payload["bucketMs"]
        for row in payload["buckets"]:
            if row["name"] == "attemptCoverage":
                coverage.append((row["point_ms"], row["value"]))
            counts[row["name"], row["point_ms"]] += row["value"]
        if payload["next"] is None:
            break
        params["after"] = payload["next"]
    assert payload["next"] is None

    assert {point: count for (name, point), count in counts.items() if name == "dispatched"} == Counter(
        start - (start - START) % bucket_ms for start, _ in spans
    )
    assert {point: count for (name, point), count in counts.items() if name == "attemptEnds"} == Counter(
        finish - (finish - START) % bucket_ms for _, finish in spans
    )
    for point in range(START, end, bucket_ms):
        midpoint = (point + min(point + bucket_ms, end)) // 2
        assert counts["activeAttempts", point] == sum(start <= midpoint < finish for start, finish in spans)
    assert min(start for start, _ in coverage) == spans[0][0]
    assert max(finish for _, finish in coverage) == spans[-1][1]


def test_rollout_pages_keep_admitted_groups_and_tokens_at_the_batch_end(
    api: TestClient, telemetry: Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app, "BACKGROUND_SUMMARY_SCAN_MS", 30_000)
    finish = START + 52_000
    phase = Telemetry(
        finish,
        "async_phase_window",
        '{"phase":"rollout_wait","step":"6","outcome":"success"}',
        json.dumps({"started_unix_ms": START + 5_000, "finished_unix_ms": finish}),
    )
    attributes = '{"step":"6","disposition":"consumed"}'
    groups = Telemetry(START + 15_000, "rollout_groups", attributes, value=4)
    tokens = Telemetry(START + 15_000, "rollout_group_tokens", attributes, value=80)
    telemetry.write(
        [
            groups,
            tokens,
            replace(groups, timestamp_ms=START + 40_000, value=2),
            replace(tokens, timestamp_ms=START + 40_000, value=60),
            replace(groups, timestamp_ms=START + 2_000, value=99),
            replace(groups, node_name="other", value=100),
            phase,
        ]
    )
    assert telemetry.flush(timeout=5) is not None

    params = {
        "run": f"fixture@iris:fixture@{JOB}",
        "from": START,
        "to": RUN_END + 1,
        "card": "rolloutMetrics",
    }
    first = api.get("/window", params=params)
    assert first.status_code == 200, first.json()
    cursor = first.json()["next"]
    assert cursor == START + 30_000
    second = api.get("/window", params={**params, "after": cursor})
    assert second.status_code == 200, second.json()
    for response, expected in ((first, [4, 80]), (second, [2, 60])):
        volumes = [row for row in response.json()["buckets"] if row["name"] in {"batchGroups", "batchTokens"}]
        assert [(row["point_ms"], row["reason"], row["value"]) for row in volumes] == [
            (finish, "6", value) for value in expected
        ]


@pytest.mark.parametrize("card,end", [("rolloutMetrics", END), ("dispatchDetail", RUN_END + 1)])
def test_raw_rollout_metrics_keep_rejected_groups_for_occupancy(
    api: TestClient, telemetry: Table, card: str, end: int
) -> None:
    rejected = Telemetry(START + 20_000, "rollout_groups", '{"step":"6","disposition":"stale"}')
    telemetry.write([rejected, replace(rejected, execution_uid="iris:other")])
    assert telemetry.flush(timeout=5) is not None
    result = api.get(
        "/window",
        params={"run": f"fixture@iris:fixture@{JOB}", "from": START, "to": end, "card": card},
    )
    assert result.status_code == 200, result.json()
    releases = [
        row["attributes_json"]["disposition"] for row in result.json()["rows"] if row["name"] == "rollout_groups"
    ]
    assert releases == ["stale"]


def test_sampled_reads_share_the_background_cooldown(api: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    params = {"run": f"fixture@iris:fixture@{JOB}", "from": START, "to": RUN_END + 1}
    monkeypatch.setattr(app, "BACKGROUND_READ_PAUSE_MS", 60_000)
    sample_params = {**params, "card": "fleet", "until": f"{START + 30_000},{START + 120_000}"}
    samples = api.get("/samples", params=sample_params)
    assert samples.status_code == 200, samples.json()
    assert samples.json()["samples"] == [
        {"from": START, "to": START + 30_000},
        {"from": START + 90_000, "to": START + 120_000},
    ]
    [bucket] = samples.json()["buckets"]
    assert bucket["bucket_start"] == START
    assert bucket["value"] == pytest.approx(300)
    paced = api.get("/samples", params=sample_params)
    assert paced.status_code == 429
    assert int(paced.headers["Retry-After"]) > 0
    paced_detail = api.get("/window", params={**params, "to": END, "card": "generation", "background": True})
    assert paced_detail.status_code == 429

    detail = api.get("/window", params={**params, "to": END, "card": "generation"})
    assert detail.status_code == 200, detail.json()
    assert [row["value"] for row in detail.json()["rows"]] == [10, 110, 210, 310, 410, 5, 105]


def test_dated_name_offers_both_executions_when_only_one_has_lifecycle(api: TestClient, telemetry: Table) -> None:
    day = START // app.DAY_MS * app.DAY_MS - 3 * app.DAY_MS
    start, end = day + 10_000, day + 90_000
    telemetry.write(
        [
            Telemetry(
                start,
                "lifecycle",
                '{"role":"controller"}',
                '{"state":"started"}',
                execution_uid="iris:dated-first",
                run_id="same-name",
            ),
            Telemetry(end, "terminal", '{"role":"controller"}', execution_uid="iris:dated-first", run_id="same-name"),
            Telemetry(end + 1000, "rollout_queue_depth", "{}", execution_uid="iris:dated-next", run_id="same-name"),
        ]
    )
    assert telemetry.flush(timeout=5) is not None

    date = datetime.fromtimestamp(day / 1000, UTC).date().isoformat()
    reply = api.get("/run", params={"run": "same-name", "date": date})
    assert reply.status_code == 409, reply.json()
    assert {choice["execution_uid"] for choice in reply.json()["choices"]} == {"iris:dated-first", "iris:dated-next"}

    exact = api.get("/run", params={"run": "iris:dated-first", "date": date})
    assert exact.status_code == 200, exact.json()
    assert exact.json()["window"] == {"from": start, "to": end + 1}


@pytest.mark.parametrize(
    ("uid", "capped"),
    [
        ("iris:older", False),
        ("iris:crossing", False),
        ("iris:long-crossing", True),
        ("iris:long-finished", True),
        ("iris:long-active", True),
    ],
)
def test_execution_id_recovers_archived_runs_with_recorded_skyrl_bounds(
    api: TestClient, recorded_history: dict[str, tuple[int, int | None]], uid: str, capped: bool
) -> None:
    start, end = recorded_history[uid]
    response = api.get("/run", params={"run": uid})
    assert response.status_code == 200, response.json()
    payload = response.json()
    assert payload["run"]["start_ms"] == start
    assert payload["run"]["end_ms"] == end
    newest = (end if end is not None else RECENT_ACTIVITY_MS) + 1
    expected_start = newest - 7 * 24 * HOUR_MS if capped else start
    assert payload["window"] == {"from": expected_start, "to": newest}


def test_date_hint_can_open_a_run_outside_automatic_history(
    api: TestClient, recorded_history: dict[str, tuple[int, int | None]], monkeypatch: pytest.MonkeyPatch
) -> None:
    uid = "iris:older"
    start, end = recorded_history[uid]
    assert end is not None
    monkeypatch.setattr(app, "ATTEMPT_HISTORY_START_MS", end + app.DAY_MS)
    assert api.get("/run", params={"run": uid}).status_code == 404
    date = datetime.fromtimestamp(start / 1000, UTC).date().isoformat()
    response = api.get("/run", params={"run": uid, "date": date})
    assert response.status_code == 200, response.json()
    assert response.json()["window"] == {"from": start, "to": end + 1}


def test_missing_execution_returns_not_found(
    api: TestClient, recorded_history: dict[str, tuple[int, int | None]]
) -> None:
    response = api.get("/run", params={"run": "iris:absent-uid"})
    assert response.status_code == 404, response.json()


@pytest.mark.parametrize("unavailable_status", [502, 504], ids=["missing-table", "deadline"])
def test_recent_activity_opens_without_the_attempt_archive(
    api: TestClient, telemetry: Table, monkeypatch: pytest.MonkeyPatch, unavailable_status: int
) -> None:
    uid = "iris:activity-only"
    first, last = START + 10_000, RECENT_ACTIVITY_MS
    telemetry.write([Telemetry(t, "rollout_queue_depth", "{}", execution_uid=uid) for t in (first, last)])
    assert telemetry.flush(timeout=5) is not None

    absent_uid = "iris:absent-uid"
    if unavailable_status == 504:
        start_time = time()
        original_query = LogClient.query
        elapsed = 0.0
        monkeypatch.setattr(app, "time", SimpleNamespace(time=lambda: start_time, monotonic=lambda: elapsed))
        search = app._search_window(None)
        lifecycle_queries = {queries.lifecycle_sql(lookup, search) for lookup in (uid, absent_uid)}

        def query_with_slow_archive(client: LogClient, sql: str, *, max_rows: int):
            nonlocal elapsed
            if sql in lifecycle_queries:
                elapsed += 8
            if f'FROM "{CONTROLLER_TASK_ATTEMPT_NAMESPACE}"' in sql:
                # Model an archive RPC consuming the timeout set for its connection.
                elapsed += client._timeout_ms / 1000
                raise TimeoutError("Attempt archive query timed out")
            return original_query(client, sql, max_rows=max_rows)

        monkeypatch.setattr(LogClient, "query", query_with_slow_archive)

    response = api.get("/run", params={"run": uid})
    assert response.status_code == 200, response.json()
    payload = response.json()
    assert payload["run"]["execution_uid"] == uid
    assert payload["run"]["start_ms"] is None
    assert payload["run"]["end_ms"] is None
    assert payload["window"] == {"from": first, "to": last + 1}

    unknown = api.get("/run", params={"run": absent_uid})
    assert unknown.status_code == unavailable_status, unknown.json()


def test_metrics_pages_keep_counter_deltas_at_the_seam(api: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(app, "RAW_METRIC_WINDOW_MS", 30_000)
    monkeypatch.setattr(app, "BACKGROUND_SUMMARY_SCAN_MS", 30_000)
    params = {"run": f"fixture@iris:fixture@{JOB}", "from": START, "to": END, "card": "generation"}
    first = api.get("/window", params={**params, "background": True})
    assert first.status_code == 200, first.json()
    assert first.json()["next"] == START + 30_000
    second = api.get("/window", params={**params, "after": first.json()["next"]})
    assert second.status_code == 200, second.json()
    assert second.json()["next"] is None
    rows = first.json()["buckets"] + second.json()["buckets"]
    assert [row["bucket_start"] for row in rows] == [START, START + 30_000]
    assert [row["value"] for row in rows] == pytest.approx([300, 150])


def test_phase_view_opens_if_step_history_exceeds_the_record_limit(
    api: TestClient, telemetry: Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app, "MAX_WINDOW_ROWS", 6)
    monkeypatch.setattr(queries, "PAGE_ROWS", 6)
    telemetry.write(
        [
            Telemetry(START + 10_000, "training_metric_value", '{"metric":"async/quarantined_prompts"}'),
        ]
    )
    assert telemetry.flush(timeout=5) is not None
    params = {"run": f"fixture@iris:fixture@{JOB}", "from": START, "to": END}
    response = api.get("/window", params=params)
    assert response.status_code == 422

    phases = api.get("/window", params={**params, "view": "phases"})
    assert phases.status_code == 200, phases.json()
    assert len([row for row in phases.json()["rows"] if row["name"] == "work_completed"]) == 5
    [wait] = [row for row in phases.json()["rows"] if row["name"] == "async_phase_window"]
    assert wait["body_json"]["started_unix_ms"] == END - 2_000


def test_buffer_pages_cover_same_millisecond_and_late_readings(
    api: TestClient, telemetry: Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(app, "BUFFER_PAGE_SIZE", 1)
    run = api.get("/run", params={"run": "iris:fixture"}).json()["run"]["id"]
    params = {"run": run, "from": START, "to": RUN_END + 1}
    first = Telemetry(END, "rollout_buffer_snapshot", "{}", '{"ordinal":1}')
    telemetry.write([first, replace(first, job_id="other"), replace(first, body_json='{"ordinal":3}')])
    telemetry.flush(timeout=10)
    pages = []
    while True:
        page = api.get("/buffer", params=params).json()
        pages.append([json.loads(row)["ordinal"] for row in page["rows"]])
        if not page["next"]:
            break
        params["cursor"] = page["next"]
    assert pages == [[1], [3], []]
    assert page["ended"]
    telemetry.write([replace(first, timestamp_ms=END + 2, body_json='{"ordinal":2}')])
    telemetry.flush(timeout=10)
    late = api.get("/buffer", params={"run": run, "from": END + 1, "to": RUN_END}).json()
    assert [json.loads(row)["ordinal"] for row in late["rows"]] == [2]
    assert late["through"] == END + 2
    assert not late["ended"]
