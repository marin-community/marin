# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Zephyr checked-in app against an embedded Finelog server.

The fixture dataclasses carry only the columns the app queries.
"""

import json
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import ClassVar
from urllib.parse import quote

import pytest
import zephyr
from connectrpc.code import Code
from connectrpc.errors import ConnectError
from fastapi.testclient import TestClient
from finelog.client import LogClient, StatsError
from finelog.embedded import require_embedded_server
from marina.db import UrlDatabase
from marina.preview import install_preview_sources
from marina.server import MarinaConfig, create_app
from marina.testing import SourceServices, isolated_database
from rigging.token_authority import JwksVerifier, generate_ed25519_keypair

from infra.marina.apps.zephyr.backend import app as backend

APP = Path(__file__).resolve().parents[1]
EXECUTION = "20260910-195311-32c9cebb"
STAGE = "stage2-Reduce → Write"
T0 = datetime(2026, 9, 10, 19, 53)


@dataclass
class ExecutionRow:
    key_column: ClassVar[str] = "root_job_id"
    execution_id: str
    root_job_id: str
    coordinator_job_id: str
    ts: datetime
    input_shards: int
    stages_json: str


@dataclass
class StageRow:
    key_column: ClassVar[str] = "execution_id"
    execution_id: str
    stage_name: str
    status: str
    ts: datetime
    elapsed: float
    items: int
    total_shards: int
    mem_peak_bytes_max: int


@dataclass
class ShuffleRow:
    key_column: ClassVar[str] = "execution_id"
    execution_id: str
    stage_name: str
    target_shard: int
    num_targets: int
    attempt: int
    input_rows: int | None
    payload_bytes: int | None
    num_sources: int | None
    ts: datetime
    job_id: str


@dataclass
class WorkerRow:
    key_column: ClassVar[str] = "execution_id"
    execution_id: str
    stage_name: str
    shard_idx: int
    attempt_id: str
    status: str
    ts: datetime
    items: int


PLAN = [
    {
        "stage_name": "stage0-Map → Scatter",
        "label": "Map → Scatter",
        "stage_type": "map",
        "has_reduce": False,
        "dependencies": [],
    },
    {
        "stage_name": STAGE,
        "label": "Reduce → Write",
        "stage_type": "reduce",
        "has_reduce": True,
        "dependencies": ["stage0-Map → Scatter"],
    },
]


def _shuffle(target: int, attempt: int, rows: int | None, seconds: float, job: str = "/karan/job/worker") -> ShuffleRow:
    return ShuffleRow(
        execution_id=EXECUTION,
        stage_name=STAGE,
        target_shard=target,
        num_targets=25,
        attempt=attempt,
        input_rows=rows,
        payload_bytes=None if rows is None else rows * 33,
        num_sources=None if rows is None else 1,
        ts=T0 + timedelta(seconds=seconds),
        job_id=job,
    )


@pytest.fixture(scope="module")
def finelog(tmp_path_factory):
    server = require_embedded_server()(log_dir=str(tmp_path_factory.mktemp("finelog")))
    url = f"http://127.0.0.1:{server.port}"
    client = LogClient.connect(url)
    executions = client.get_table("zephyr.execution", ExecutionRow)
    stages = client.get_table("zephyr.stage", StageRow)
    shuffle = client.get_table("zephyr.shuffle", ShuffleRow)
    workers = client.get_table("zephyr.worker", WorkerRow)

    executions.write(
        [
            ExecutionRow(EXECUTION, "/karan/job", "/karan/job/coord", T0, 8, json.dumps(PLAN)),
            ExecutionRow(EXECUTION, "/karan/job", "/karan/job/coord", T0 + timedelta(seconds=1), 8, json.dumps(PLAN)),
            ExecutionRow("older", "/other/job", "/other/job/coord", T0 - timedelta(days=30), 1, "[]"),
            ExecutionRow("broken", "/karan/job", "/karan/job/coord", T0 + timedelta(minutes=1), 1, "{"),
        ]
    )
    stages.write(
        [
            StageRow(EXECUTION, STAGE, "FAILED", T0 + timedelta(seconds=5), 1.0, 1, 25, 100),
            StageRow(EXECUTION, STAGE, "END", T0 + timedelta(seconds=9), 2.5, 128, 25, 299_000_000),
        ]
    )
    # Placeholders for every target, then measurements with the ordering edge cases:
    # target 0 measured twice (attempt 0 then 1); target 1 placeholder only; target 2
    # measured zero; target 3's measurement carries an older ts than its placeholder.
    rows = [_shuffle(target, 0, None, 0.0, "/karan/job/coord") for target in range(25)]
    rows += [_shuffle(0, 0, 10, 2.0), _shuffle(0, 1, 1, 3.0), _shuffle(2, 0, 0, 2.0), _shuffle(3, 0, 5, -1.0)]
    rows += [_shuffle(target, 0, 25 - target, 2.0) for target in range(4, 25)]
    shuffle.write(rows)
    workers.write(
        [
            WorkerRow(EXECUTION, STAGE, 0, "a", "START", T0 + timedelta(seconds=1), 0),
            WorkerRow(EXECUTION, STAGE, 0, "a", "FAILED", T0 + timedelta(seconds=2), 0),
            WorkerRow(EXECUTION, STAGE, 0, "b", "END", T0 + timedelta(seconds=4), 1),
            WorkerRow(EXECUTION, STAGE, 2, "c", "END", T0 + timedelta(seconds=4), 0),
        ]
    )
    for table in (executions, stages, shuffle, workers):
        assert table.flush(timeout=30) is not None
    yield url
    client.close()
    server.stop()


@pytest.fixture()
def api(finelog, monkeypatch):
    monkeypatch.setenv("ZEPHYR_FINELOG_URL", finelog)
    monkeypatch.delenv("ZEPHYR_IAP_CLUSTER", raising=False)
    app = backend.create_api(SourceServices(name="zephyr", data_url="file:///tmp/zephyr", database=None))
    assert Path(zephyr.__file__).resolve() == APP.parents[3] / "lib/zephyr/src/zephyr/__init__.py"
    # Pin "now" one hour after the seeded rows so the listing window is stable.
    executions = next(route for route in app.app.routes if getattr(route, "path", None) == "/executions")
    monkeypatch.setitem(executions.endpoint.__globals__, "_now", lambda: (T0 + timedelta(hours=1)).replace(tzinfo=UTC))
    return TestClient(app.app)


def _stage_url(suffix: str) -> str:
    return f"/executions/{EXECUTION}/stages/{quote(STAGE, safe='')}/{suffix}"


def test_health_reports_source_and_namespaces(api, finelog):
    body = api.get("/health").json()
    assert body["plan_records"] is True
    assert {"zephyr.execution", "zephyr.stage", "zephyr.shuffle", "zephyr.worker"} <= set(body["namespaces"])
    assert body["finelog"].startswith(finelog)


def test_finelog_read_retries_after_log_client_invalidates_its_transport():
    finelog = backend._Finelog(url="http://finelog.invalid", iap_cluster=None)
    attempts = 0

    def read(_client: LogClient) -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            connect_error = ConnectError(Code.UNAVAILABLE, "down")
            raise StatsError("down") from connect_error
        return "available"

    try:
        assert finelog._call(read) == "available"
        assert attempts == 2
    finally:
        finelog._client.close()


def test_marina_mount_serves_zephyr_api(finelog, monkeypatch, tmp_path, database_url):
    monkeypatch.setenv("ZEPHYR_FINELOG_URL", finelog)
    apps_dir = tmp_path / "apps"
    apps_dir.mkdir()
    source = apps_dir / "zephyr"
    shutil.copytree(APP, source, ignore=shutil.ignore_patterns("web", "dist", "tests", "node_modules", "__pycache__"))
    (source / "dist").mkdir()
    (source / "dist/index.html").write_text("<h1>Zephyr</h1>")
    with isolated_database(database_url) as local_url:
        database = UrlDatabase(local_url)
        install_preview_sources(apps_dir, database)
        config = MarinaConfig(data_root=str(tmp_path / "data"), iap_audience=None, database=database)
        with TestClient(create_app(config), client=("127.0.0.1", 40000)) as client:
            assert client.get("/zephyr/api/health").json()["plan_records"] is True
            assert client.get("/api/marina/apps").json()["apps"][0]["path"] == "/zephyr/"


def test_executions_dedupe_by_execution_and_filter_by_root_job(api):
    rows = api.get("/executions?days=14").json()
    ids = [row["execution_id"] for row in rows]
    assert ids == ["broken", EXECUTION], "newest first, one row per execution, 'older' outside the window"
    assert rows[1]["stages"] == PLAN
    assert rows[0]["stages"] == [] and rows[0]["plan_error"].startswith("Cannot read execution plan")
    assert api.get("/executions?days=14&root_job=/other/job").json() == []
    assert [row["execution_id"] for row in api.get("/executions?days=90&root_job=/other/job").json()] == ["older"]


def test_single_execution_lookup_ignores_the_listing_window(api):
    assert api.get("/executions/older").json()["root_job_id"] == "/other/job"
    assert api.get("/executions/missing").status_code == 404


def test_stage_stats_keep_the_latest_report_per_stage(api):
    rows = api.get(f"/executions/{EXECUTION}/stages").json()
    assert rows == [
        {
            "stage_name": STAGE,
            "status": "END",
            "elapsed": 2.5,
            "items": 128,
            "total_shards": 25,
            "mem_peak_bytes_max": 299_000_000,
        }
    ]


def test_reducer_rule_prefers_attempt_then_measurement_then_recency_and_joins_worker_status(api):
    page = api.get(_stage_url("reducers?page=0")).json()
    rows = page + api.get(_stage_url("reducers?page=1")).json()
    by_target = {row["target_shard"]: row for row in rows}
    assert (
        by_target[0]["attempt"] == 1 and by_target[0]["input_rows"] == 1
    ), "highest attempt wins over a bigger older one"
    assert by_target[0]["task_status"] == "END", "latest worker report by ts, not by attempt id"
    assert by_target[3]["input_rows"] == 5, "a measurement beats its placeholder even with an older ts"
    assert by_target[2]["input_rows"] == 0 and by_target[2]["task_status"] == "END", "an observed zero stays zero"
    assert [row["target_shard"] for row in page][:3] == [4, 5, 6], "largest payload first"
    assert len(page) == 20


def test_reducer_paging_puts_placeholders_last(api):
    second = api.get(_stage_url("reducers?page=1")).json()
    assert len(second) == 5
    assert second[-1]["target_shard"] == 1 and second[-1]["input_rows"] is None
    assert second[-1]["task_status"] is None


def test_summary_uses_fractional_medians_and_counts_unreported(api):
    body = api.get(_stage_url("summary")).json()
    assert body["expected_targets"] == 25
    assert body["persisted_targets"] == 25
    assert body["observed_targets"] == 24
    assert body["max_rows"] == 21
    # Observed rows are 0, 1, 1, 2, 3, ..., 21: the median falls between 9 and 10.
    assert body["median_rows"] == pytest.approx(9.5), "integer MEDIAN would truncate to 9"
    assert body["median_bytes"] == pytest.approx(9.5 * 33)


def test_zephyr_uses_marina_finelog_url_and_ed25519_jwt_without_gce_discovery(
    finelog, monkeypatch: pytest.MonkeyPatch
) -> None:
    keypair = generate_ed25519_keypair()
    monkeypatch.delenv("ZEPHYR_FINELOG_URL", raising=False)
    monkeypatch.delenv("ZEPHYR_IAP_CLUSTER", raising=False)
    monkeypatch.setenv("MARINA_FINELOG_URL", finelog)
    monkeypatch.setenv("FINELOG_SIGNING_KEY", keypair.private_pem)
    monkeypatch.setenv("FINELOG_SIGNING_ISSUER", "marina-zephyr")
    monkeypatch.setattr(
        backend,
        "resolve_internal_ip",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            AssertionError("GCE discovery must not run when MARINA_FINELOG_URL is set")
        ),
    )

    observed_interceptors: list[tuple] = []
    real_connect = backend.LogClient.connect

    def capture_connect(endpoint, *args, **kwargs):
        observed_interceptors.append(tuple(kwargs.get("interceptors", ())))
        return real_connect(endpoint, *args, **kwargs)

    monkeypatch.setattr(backend.LogClient, "connect", capture_connect)
    app = backend.create_api(SourceServices(name="zephyr", data_url="memory://zephyr", database=None)).app
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["finelog"] == finelog

    assert len(observed_interceptors) == 1
    assert len(observed_interceptors[0]) == 1
    headers: dict[str, str] = {}
    observed_interceptors[0][0].on_start_sync(type("Ctx", (), {"request_headers": lambda self: headers})())
    token = headers["authorization"].removeprefix("Bearer ")
    verifier = JwksVerifier(issuers={"marina-zephyr": [keypair.public_pem]}, expected_audiences=frozenset({"finelog"}))
    claims = verifier.verify(token)
    assert claims.iss == "marina-zephyr"
    assert claims.aud == "finelog"
