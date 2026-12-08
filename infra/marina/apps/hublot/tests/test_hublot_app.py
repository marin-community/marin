# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from collections import Counter
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from time import time
from types import SimpleNamespace
from typing import ClassVar

import pytest
from fastapi.testclient import TestClient
from finelog.client import LogClient
from finelog.client.log_client import Table
from finelog.embedded import require_embedded_server
from iris.cluster.stats.tables import CONTROLLER_TASK_ATTEMPT_NAMESPACE
from marina.testing import SourceServices
from rigging.token_authority import JwksVerifier, generate_ed25519_keypair

from infra.marina.apps.hublot.backend import app, queries

HOUR_MS = 3_600_000
NOW = int(time()) * 1_000
START = NOW - 4 * HOUR_MS
END = START + 60_000
RUN_END = START + 2 * HOUR_MS
RECENT_ACTIVITY_MS = START + 50_000
JOB = "/fixtures/trainer's-run"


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


def test_hublot_uses_marina_finelog_url_and_ed25519_jwt_without_gce_discovery(
    finelog_url: str, telemetry: Table, monkeypatch: pytest.MonkeyPatch
) -> None:
    keypair = generate_ed25519_keypair()
    monkeypatch.delenv("HUBLOT_FINELOG_URL", raising=False)
    monkeypatch.setenv("MARINA_FINELOG_URL", finelog_url)
    monkeypatch.setenv("FINELOG_SIGNING_KEY", keypair.private_pem)
    monkeypatch.setenv("FINELOG_SIGNING_ISSUER", "marina-hublot")
    monkeypatch.setattr(
        app,
        "resolve_internal_ip",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("GCE discovery must not run when MARINA_FINELOG_URL is set")
        ),
    )

    observed_interceptors: list[tuple] = []
    real_connect = app.LogClient.connect

    def capture_connect(endpoint, *args, **kwargs):
        observed_interceptors.append(tuple(kwargs.get("interceptors", ())))
        return real_connect(endpoint, *args, **kwargs)

    monkeypatch.setattr(app.LogClient, "connect", capture_connect)
    with TestClient(app.create_api(SourceServices(name="hublot", data_url="memory://hublot", database=None))) as client:
        response = client.get("/run", params={"run": f"fixture@iris:fixture@{JOB}"})
        assert response.status_code == 200, response.json()

    assert observed_interceptors
    assert len(observed_interceptors[0]) == 1
    headers: dict[str, str] = {}
    observed_interceptors[0][0].on_start_sync(type("Ctx", (), {"request_headers": lambda self: headers})())
    token = headers["authorization"].removeprefix("Bearer ")
    verifier = JwksVerifier(issuers={"marina-hublot": [keypair.public_pem]}, expected_audiences=frozenset({"finelog"}))
    claims = verifier.verify(token)
    assert claims.iss == "marina-hublot"
    assert claims.aud == "finelog"
