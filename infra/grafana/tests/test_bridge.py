# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tests for the grafana bridge: its HTTP surface over a fake finelog, and the
cache's coalescing and eviction contract."""

import gc
import threading
import weakref
from datetime import UTC, datetime, timedelta

import duckdb
import httpx
import pyarrow as pa
import pytest
from cache import TtlCache
from config import ClusterTarget
from conftest import (
    FINELOG_DEPLOYMENTS_PATH,
    FINELOG_RELAY_ENV,
    absent_namespace_error,
    bridge_config,
    deployment,
    healthy_k8s_routes,
    install_finelog_dialect_macros,
    k8s_api,
    make_k8s_source,
    queried_namespace,
)
from dashboard_dataset import SourceQuery
from errors import FinelogUnavailableError, UpstreamError
from finelog.errors import QueryResultTooLargeError, StatsError
from finelog_health import FinelogHealth, FinelogRole
from github_source import GithubSource
from hero_health import (
    EvalHistory,
    MetricSignal,
    RunSignals,
    WatchedRun,
    eval_history,
    health_alert_rows,
    optimizer_alert_rows,
    signal_query,
    signals_by_run,
    telemetry_alert_rows,
    watched_runs,
)
from hero_runs import HeroRun, active_hero_runs, phase_execution_query, recent_phase_query, task_state_query
from k8s_source import K8sFleet
from loom_alerts import (
    LoomAlertClient,
    LoomAlertDeliveryError,
)
from loss_spikes import loss_spike_alert_rows, loss_window_query
from relay_health import RelayNamespaceStatus, RelaySenderStatus
from rl_producers import RL_PRODUCER_NAMESPACES
from segment_backlog import L0_SEGMENT_BACKLOG_THRESHOLD, LEVEL_COLUMNS, TableStorageStats
from server import _dataset_source, create_app, workload_overview
from starlette.testclient import TestClient
from training_stalls import telemetry_query, training_stall_alert_rows
from wandb_source import LoggedPoint, WandbSource
from zephyr_stalls import zephyr_progress_query, zephyr_stall_alert_rows

# 2026-07-17T03:00:00Z and +1h, as Grafana sends them.
FROM_MS = 1_784_257_200_000
TO_MS = FROM_MS + 3_600_000
MARIN = ClusterTarget(
    name="marin", project="p", zone="z", instance_filter="name = finelog-marin", controller_filter="labels.x=true"
)


def finelog_result(**columns: list) -> pa.Table:
    """An Arrow table shaped like a finelog result; types are inferred from the values."""
    return pa.table(dict(columns))


_ONE_ROW = finelog_result(t=[datetime(2026, 7, 17, 3, 0, tzinfo=UTC)], value=[1.0])


class FakeSource:
    """A MetricSource that records the SQL it is handed and replays a canned table."""

    def __init__(
        self,
        table: pa.Table | None = None,
        raises: Exception | None = None,
        health: FinelogHealth | None = None,
        relay_status: tuple[RelaySenderStatus, ...] = (),
        table_segments: tuple[TableStorageStats, ...] = (),
        table_segments_raises: Exception | None = None,
    ) -> None:
        self._table = table if table is not None else pa.table({})
        self._raises = raises
        self._health = health or FinelogHealth(
            cluster="marin",
            server="finelog-marin",
            role=FinelogRole.HUB,
            responsive=True,
            ready=1,
            desired=1,
            latency_ms=12,
            error_class="",
            error="",
        )
        self._relay_status = relay_status
        self._table_segments = table_segments
        self._table_segments_raises = table_segments_raises
        self.queries: list[str] = []

    @property
    def target(self) -> ClusterTarget:
        return MARIN

    def query(self, sql: str, *, max_rows: int) -> pa.Table:
        self.queries.append(sql)
        if self._raises is not None:
            raise self._raises
        return self._table

    def namespaces(self) -> frozenset[str]:
        return frozenset(RL_PRODUCER_NAMESPACES)

    def health(self) -> FinelogHealth:
        return self._health

    def relay_status(self) -> tuple[RelaySenderStatus, ...]:
        return self._relay_status

    def table_segments(self) -> tuple[TableStorageStats, ...]:
        if self._table_segments_raises is not None:
            raise self._table_segments_raises
        return self._table_segments


def _client(
    source: FakeSource,
    cache_ttl: float = 20.0,
    k8s_fleet: K8sFleet | None = None,
    loom_alerts: LoomAlertClient | None = None,
    raise_server_exceptions: bool = True,
) -> TestClient:
    github = GithubSource(auth=None, timeout=5.0)
    return TestClient(
        create_app(
            bridge_config(cache_ttl),
            {"marin": source},
            {},
            github,
            k8s_fleet or K8sFleet(()),
            WandbSource(timeout=5.0),
            loom_alerts,
        ),
        raise_server_exceptions=raise_server_exceptions,
    )


def _get(client: TestClient, sql: str, **params):
    return client.get("/finelog/marin/query", params={"sql": sql, "from": FROM_MS, "to": TO_MS, **params})


class NamespaceSource(FakeSource):
    """A finelog holding only some namespaces, and failing any query naming another."""

    def __init__(self, present: set[str], rows: pa.Table) -> None:
        super().__init__(rows)
        self._present = frozenset(present)

    def namespaces(self) -> frozenset[str]:
        return self._present

    def query(self, sql: str, *, max_rows: int) -> pa.Table:
        self.queries.append(sql)
        if queried_namespace(sql) not in self._present:
            raise absent_namespace_error(sql)
        return self._table


def _producers(client: TestClient, **params):
    return client.get(
        "/finelog/marin/v1/rl/producers",
        params={"run": "run-1", "clusters": "cw-rno2a", "from": FROM_MS, "to": TO_MS, **params},
    )


_PRODUCER_ROW = finelog_result(
    producer=["marinskyrl"],
    role=["trainer"],
    attempt=["a"],
    metric_source=[""],
    signals=[4],
    records=[540],
    last_record_ms=[1_784_257_200_000],
)


def test_the_producer_census_never_queries_a_namespace_the_deployment_lacks():
    """Naming an absent namespace fails the statement at plan time, so the census leaves it out."""
    source = NamespaceSource({"telemetry_v1.marinskyrl", "telemetry_v1.vllm"}, _PRODUCER_ROW)

    resp = _producers(_client(source))

    assert resp.status_code == 200
    assert len(resp.json()) == 2
    assert not any("telemetry_v1.harbor" in sql for sql in source.queries)


def test_the_producer_census_reports_a_real_query_failure_rather_than_an_empty_table():
    """A deployment that is down must not be indistinguishable from one with no producers.

    The route lets it out, as `/query` does, and Starlette answers 500; what matters is that a
    failure which is not an absent table is never mistaken for "this run has no producers".
    """
    source = FakeSource(
        _ONE_ROW, raises=StatsError("Error during planning: column 'resource_attributes_json' not found")
    )

    with pytest.raises(StatsError):
        _producers(_client(source))


def test_the_producer_census_rejects_a_request_naming_no_cluster():
    resp = _producers(_client(FakeSource(_PRODUCER_ROW)), clusters="")

    assert resp.status_code == 400


def test_query_returns_json_rows_with_millis_timestamps():
    resp = _get(_client(FakeSource(_ONE_ROW)), 'SELECT t, value FROM "iris.task" WHERE ts >= {{from}} AND ts < {{to}}')
    assert resp.status_code == 200
    assert resp.json() == [{"t": 1_784_257_200_000, "value": 1.0}]


def test_query_substitutes_window_macros_before_running():
    source = FakeSource(_ONE_ROW)
    _get(_client(source), "SELECT value FROM t WHERE ts >= {{from}} AND ts < {{to}}")
    assert source.queries == [
        "SELECT value FROM t WHERE ts >= TIMESTAMP '2026-07-17 03:00:00' AND ts < TIMESTAMP '2026-07-17 04:00:00'"
    ]


def test_wandb_routes_reject_an_incomplete_request_without_calling_wandb():
    # The two W&B routes are distinct paths, so a report chart key can never shadow
    # the run-history route. Neither bad request reaches the network.
    client = _client(FakeSource(_ONE_ROW))
    assert client.get("/wandb/history", params={"metric": "train/loss"}).status_code == 400
    assert client.get("/wandb/history", params={"run": "hero-run"}).status_code == 400
    assert client.get("/wandb/report/nope").status_code == 400


def test_missing_sql_is_a_400():
    resp = _client(FakeSource()).get("/finelog/marin/query", params={"from": FROM_MS, "to": TO_MS})
    assert resp.status_code == 400
    assert "sql" in resp.json()["error"]


def test_macro_without_its_bound_is_a_400():
    resp = _client(FakeSource()).get("/finelog/marin/query", params={"sql": "SELECT 1 WHERE ts >= {{from}}"})
    assert resp.status_code == 400
    assert "no matching time bound" in resp.json()["error"]


def test_unknown_cluster_is_a_400_naming_the_valid_ones():
    resp = _client(FakeSource()).get("/finelog/nope/query", params={"sql": "SELECT 1"})
    assert resp.status_code == 400
    error = resp.json()["error"]
    assert "nope" in error and "marin" in error


def test_oversized_result_is_a_400_with_guidance():
    resp = _get(_client(FakeSource(raises=QueryResultTooLargeError("query returned 500000 rows"))), "SELECT 1")
    assert resp.status_code == 400
    assert "narrow the time range" in resp.json()["error"]


def test_alert_endpoints_return_non_firing_results_when_finelog_is_unavailable():
    source = FakeSource(raises=FinelogUnavailableError("unavailable"))
    client = _client(source)

    assert client.get("/finelog/marin/alerts/query", params={"sql": "SELECT 1"}).json() == []
    assert client.get("/finelog/marin/alerts/training_stalls").json() == [
        {"cluster": "fleet", "job": "", "run": "", "phase": "idle", "reason": "healthy", "value": 0}
    ]


@pytest.mark.parametrize(
    "path, params",
    [
        ("/finelog/marin/alerts/query", {"sql": "SELECT 1"}),
        ("/finelog/marin/alerts/training_stalls", {}),
    ],
)
def test_alert_endpoints_surface_invalid_finelog_results(path, params):
    client = _client(FakeSource(raises=pa.ArrowInvalid("invalid result")), raise_server_exceptions=False)

    assert client.get(path, params=params).status_code == 500


def test_repeated_identical_panels_hit_finelog_once():
    source = FakeSource(_ONE_ROW)
    client = _client(source)
    sql = "SELECT value FROM t WHERE ts >= {{from}} AND ts < {{to}}"
    assert _get(client, sql).json() == _get(client, sql).json()
    assert len(source.queries) == 1


def test_relative_window_drifting_within_the_ttl_stays_one_query():
    source = FakeSource(_ONE_ROW)
    client = _client(source, cache_ttl=60.0)
    sql = "SELECT value FROM t WHERE ts >= {{from}} AND ts < {{to}}"
    for drift in (0, 1_000, 2_500):
        _get(client, sql, **{"from": FROM_MS + drift, "to": TO_MS + drift})
    assert len(source.queries) == 1


def test_windows_further_apart_than_the_ttl_are_cached_separately():
    source = FakeSource(_ONE_ROW)
    client = _client(source, cache_ttl=20.0)
    sql = "SELECT value FROM t WHERE ts >= {{from}} AND ts < {{to}}"
    hour = 3_600_000
    _get(client, sql)
    _get(client, sql, **{"from": FROM_MS + hour, "to": TO_MS + hour})
    assert len(source.queries) == 2


def test_json_labels_flatten_into_columns():
    source = FakeSource(finelog_result(value=[3.0], labels=['{"region": "us-east5", "scope": "pool"}']))
    assert _get(_client(source), "SELECT value, labels FROM t").json() == [
        {"value": 3.0, "label_region": "us-east5", "label_scope": "pool"}
    ]


def test_native_map_labels_flatten_into_columns():
    # A native Map<Utf8,Utf8> column arrives as list[(k, v)].
    table = pa.table(
        {"value": [3.0], "labels": [[("region", "us-east5"), ("scope", "pool")]]},
        schema=pa.schema([("value", pa.float64()), ("labels", pa.map_(pa.string(), pa.string()))]),
    )
    source = FakeSource(table)
    assert _get(_client(source), "SELECT value, labels FROM t").json() == [
        {"value": 3.0, "label_region": "us-east5", "label_scope": "pool"}
    ]


def test_unparseable_labels_cell_keeps_the_row():
    # One malformed cell is schema drift; the panel still gets its row.
    source = FakeSource(finelog_result(value=[1.0], labels=["{not json"]))
    assert _get(_client(source), "SELECT value, labels FROM t").json() == [{"value": 1.0, "labels": "{not json"}]


def test_health_lists_configured_clusters():
    assert _client(FakeSource()).get("/health").json() == {"status": "ok", "clusters": ["marin"]}


def test_training_stall_alerts_distinguish_stale_missing_and_healthy_progress():
    now = datetime(2026, 7, 28, 12, 0, tzinfo=UTC)
    task_states = finelog_result(
        cluster=["cw-a", "cw-a", "cw-b", "cw-b", "cw-b"],
        job=[
            "/marin/hero-stale-coord",
            "/marin/hero-initializing-coord",
            "/marin/hero-healthy-coord",
            "/marin/hero-starting-coord",
            "/u/ordinary-coord",
        ],
        state_at=[now] * 5,
        running_since=[
            now - timedelta(hours=1),
            now - timedelta(hours=1),
            now - timedelta(hours=1),
            now - timedelta(minutes=30),
            now - timedelta(hours=1),
        ],
        running=[64] * 5,
    )
    telemetry_metrics = finelog_result(
        cluster=["cw-a", "cw-a", "cw-b", "cw-b", "cw-b"],
        run_id=["hero-stale", "hero-stale", "hero-healthy", "hero-healthy", "hero-starting"],
        telemetry_job=[
            "/marin/hero-stale-coord/train",
            "/marin/hero-stale-coord/train",
            "/marin/hero-healthy-coord/train",
            "/marin/hero-healthy-coord/train",
            "/marin/hero-starting-coord/train",
        ],
        name=["phase", "progress_time_seconds", "phase", "progress_time_seconds", "phase"],
        value=[
            1.0,
            datetime(2026, 7, 28, 11, 30, tzinfo=UTC).timestamp(),
            1.0,
            datetime(2026, 7, 28, 11, 59, tzinfo=UTC).timestamp(),
            0.0,
        ],
        ts=[now] * 5,
        execution_started_at=[now - timedelta(hours=1)] * 5,
    )

    assert training_stall_alert_rows(active_hero_runs(task_states, now), telemetry_metrics, now) == [
        {
            "cluster": "cw-a",
            "job": "/marin/hero-stale-coord",
            "run": "hero-stale",
            "phase": "training",
            "reason": "training_stalled",
            "value": 1,
        },
        {
            "cluster": "cw-a",
            "job": "/marin/hero-initializing-coord",
            "run": "hero-initializing",
            "phase": "initializing",
            "reason": "initializing_stale",
            "value": 1,
        },
        {
            "cluster": "cw-b",
            "job": "/marin/hero-healthy-coord",
            "run": "hero-healthy",
            "phase": "training",
            "reason": "healthy",
            "value": 0,
        },
        {
            "cluster": "cw-b",
            "job": "/marin/hero-starting-coord",
            "run": "hero-starting",
            "phase": "initializing",
            "reason": "initializing",
            "value": 0,
        },
    ]


def test_training_stall_alert_returns_explicit_zero_without_running_jobs():
    assert training_stall_alert_rows((), pa.table({}), datetime(2026, 7, 28, tzinfo=UTC)) == [
        {"cluster": "fleet", "job": "", "run": "", "phase": "idle", "reason": "healthy", "value": 0}
    ]


def test_training_stall_task_state_resets_running_age_after_retry():
    now = datetime(2026, 7, 28, 12, tzinfo=UTC)
    database = duckdb.connect()
    database.execute(
        'CREATE TABLE "iris.task_state"(cluster VARCHAR, root_job_id VARCHAR, ts TIMESTAMP, running BIGINT)'
    )
    database.executemany(
        'INSERT INTO "iris.task_state" VALUES (?, ?, ?, ?)',
        [
            ("cw-a", "/marin/hero-retry-coord", now - timedelta(minutes=50), 1),
            ("cw-a", "/marin/hero-retry-coord", now - timedelta(minutes=10), 0),
            ("cw-a", "/marin/hero-retry-coord", now - timedelta(minutes=5), 1),
            ("cw-a", "/marin/hero-retry-coord", now - timedelta(seconds=30), 64),
        ],
    )

    (row,) = database.execute(task_state_query(now)).fetchall()
    assert row[3] == now.replace(tzinfo=None) - timedelta(minutes=5)


def test_hero_alerts_enroll_marin_retries_and_exclude_other_users():
    now = datetime(2026, 8, 20, 23, 30, tzinfo=UTC)
    database = duckdb.connect()
    database.execute(
        'CREATE TABLE "iris.task_state"(cluster VARCHAR, root_job_id VARCHAR, ts TIMESTAMP, running BIGINT)'
    )
    database.executemany(
        'INSERT INTO "iris.task_state" VALUES (?, ?, ?, ?)',
        [
            ("cw-a", "/marin/hero-12d8b6f0-dee637-coord-slop85", now - timedelta(seconds=30), 64),
            ("cw-a", "/marin/hero-other-coord", now - timedelta(seconds=30), 64),
            ("cw-a", "/dlwh/hero-gb200-main-rack-20261002-02-coord", now - timedelta(seconds=30), 64),
            ("cw-a", "/power/not-hero-coord-slop85", now - timedelta(seconds=30), 64),
        ],
    )

    task_states = database.execute(task_state_query(now)).fetch_arrow_table()
    assert {(run.root_job, run.run_id) for run in active_hero_runs(task_states, now)} == {
        ("/marin/hero-12d8b6f0-dee637-coord-slop85", "hero-12d8b6f0-dee637"),
        ("/marin/hero-other-coord", "hero-other"),
    }


def test_training_stall_alert_selects_named_hero_run_and_resolves_on_progress():
    now = datetime(2026, 7, 28, 12, tzinfo=UTC)
    database = duckdb.connect()
    database.execute(
        """
        CREATE TABLE "iris.task_state"(
            cluster VARCHAR,
            root_job_id VARCHAR,
            ts TIMESTAMP,
            running BIGINT
        )
        """
    )
    database.execute(
        """
        CREATE TABLE telemetry_v1(
            cluster VARCHAR,
            service VARCHAR,
            run_id VARCHAR,
            job_id VARCHAR,
            execution_uid VARCHAR,
            process_index VARCHAR,
            name VARCHAR,
            value DOUBLE,
            timestamp_ms BIGINT,
            seq BIGINT
        )
        """
    )
    database.execute('CREATE VIEW "levanter.metrics" AS SELECT *, 123::BIGINT AS step FROM telemetry_v1')
    database.execute("CREATE MACRO to_timestamp_millis(value) AS to_timestamp(value / 1000.0)")

    stalled_at = now - timedelta(minutes=20)
    # Levanter publishes phase every minute, so a wedged run keeps a fresh
    # heartbeat while its progress timestamp ages.
    phase_at = now - timedelta(seconds=30)
    progressing_at = now - timedelta(seconds=30)
    database.executemany(
        'INSERT INTO "iris.task_state" VALUES (?, ?, ?, ?)',
        [
            ("cw-a", "/marin/hero-20260819-coord", now - timedelta(hours=1), 1),
            ("cw-a", "/marin/hero-20260819-coord", now - timedelta(seconds=30), 177),
            ("cw-a", "/rav/dev-run-coord", now - timedelta(hours=1), 1),
            ("cw-a", "/rav/dev-run-coord", now - timedelta(seconds=30), 1),
        ],
    )
    database.executemany(
        "INSERT INTO telemetry_v1 VALUES (?, 'levanter', ?, ?, ?, '0', ?, ?, ?, ?)",
        [
            (
                "cw-a",
                "hero-20260819",
                "/marin/hero-20260819-coord/grug-train-hero-20260819",
                "attempt-1",
                "phase",
                1.0,
                int(phase_at.timestamp() * 1000),
                1,
            ),
            (
                "cw-a",
                "hero-20260819",
                "/marin/hero-20260819-coord/grug-train-hero-20260819",
                "attempt-1",
                "progress_time_seconds",
                stalled_at.timestamp(),
                int(stalled_at.timestamp() * 1000),
                2,
            ),
            (
                "cw-a",
                "dev-run",
                "/rav/dev-run-coord/grug-train-dev-run",
                "attempt-1",
                "phase",
                1.0,
                int(phase_at.timestamp() * 1000),
                3,
            ),
        ],
    )

    task_states = database.execute(task_state_query(now)).fetch_arrow_table()
    runs = active_hero_runs(task_states, now)
    assert [(run.cluster, run.root_job, run.run_id) for run in runs] == [
        ("cw-a", "/marin/hero-20260819-coord", "hero-20260819")
    ]

    enrolled = database.execute(telemetry_query(now, runs)).fetch_arrow_table()
    firing = training_stall_alert_rows(runs, enrolled, now)
    assert firing == [
        {
            "cluster": "cw-a",
            "job": "/marin/hero-20260819-coord",
            "run": "hero-20260819",
            "phase": "training",
            "reason": "training_stalled",
            "value": 1,
        }
    ]

    database.execute(
        "INSERT INTO telemetry_v1 VALUES (?, 'levanter', ?, ?, ?, '0', ?, ?, ?, ?)",
        (
            "cw-a",
            "hero-20260819",
            "/marin/hero-20260819-coord/grug-train-hero-20260819",
            "attempt-1",
            "progress_time_seconds",
            progressing_at.timestamp(),
            int(progressing_at.timestamp() * 1000),
            4,
        ),
    )
    recovered_metrics = database.execute(telemetry_query(now, runs)).fetch_arrow_table()
    recovered = training_stall_alert_rows(runs, recovered_metrics, now)
    assert recovered == [
        {
            "cluster": "cw-a",
            "job": "/marin/hero-20260819-coord",
            "run": "hero-20260819",
            "phase": "training",
            "reason": "healthy",
            "value": 0,
        }
    ]


def test_training_telemetry_query_keeps_phase_history_and_bounds_progress():
    now = datetime(2026, 7, 28, 12, tzinfo=UTC)
    database = duckdb.connect()
    database.execute(
        """
        CREATE TABLE telemetry_v1(
            cluster VARCHAR,
            run_id VARCHAR,
            job_id VARCHAR,
            execution_uid VARCHAR,
            process_index INTEGER,
            name VARCHAR,
            value DOUBLE,
            step BIGINT,
            timestamp_ms BIGINT,
            seq BIGINT
        )
        """
    )
    database.execute('CREATE VIEW "levanter.metrics" AS SELECT * FROM telemetry_v1')
    database.execute("CREATE MACRO to_timestamp_millis(value) AS to_timestamp(value / 1000.0)")
    run = HeroRun("cw-a", "/hero/job", "hero-a", now - timedelta(hours=3))
    rows = [
        ("phase", 1.0, None, now - timedelta(hours=2), 1),
        ("progress_time_seconds", 10.0, 10, now - timedelta(minutes=45), 2),
        ("progress_time_seconds", 20.0, 20, now - timedelta(minutes=5), 3),
    ]
    database.executemany(
        "INSERT INTO telemetry_v1 VALUES ('cw-a', 'hero-a', '/hero/job/train', " "'execution-a', 0, ?, ?, ?, ?, ?)",
        [(name, value, step, int(at.timestamp() * 1000), seq) for name, value, step, at, seq in rows],
    )

    result = database.execute(telemetry_query(now, (run,))).fetch_arrow_table().to_pylist()
    by_name = {row["name"]: row for row in result}

    assert set(by_name) == {"phase", "progress_time_seconds", "step"}
    assert by_name["progress_time_seconds"]["value"] == 20.0
    assert by_name["step"]["value"] == 20.0


def test_training_stall_alert_gives_a_new_execution_its_own_initialization_window():
    now = datetime(2026, 7, 28, 12, tzinfo=UTC)
    task_states = finelog_result(
        cluster=["cw-a"],
        job=["/marin/hero-retry-coord"],
        state_at=[now],
        running_since=[now - timedelta(hours=1)],
        running=[64],
    )
    telemetry_metrics = finelog_result(
        cluster=["cw-a"],
        run_id=["hero-retry"],
        telemetry_job=["/marin/hero-retry-coord/train"],
        name=["phase"],
        value=[0.0],
        ts=[now - timedelta(minutes=5)],
        execution_started_at=[now - timedelta(minutes=5)],
    )

    assert training_stall_alert_rows(active_hero_runs(task_states, now), telemetry_metrics, now) == [
        {
            "cluster": "cw-a",
            "job": "/marin/hero-retry-coord",
            "run": "hero-retry",
            "phase": "initializing",
            "reason": "initializing",
            "value": 0,
        }
    ]


def _hero_run(run_id: str) -> HeroRun:
    return HeroRun("cw-a", f"/marin/{run_id}-coord", run_id, datetime(2026, 7, 28, 11, tzinfo=UTC))


def test_phase_enrollment_discovers_recent_runs_then_probes_stale_active_runs_exactly():
    now = datetime(2026, 8, 21, 12, tzinfo=UTC)
    database = duckdb.connect()
    database.execute(
        """
        CREATE TABLE "levanter.metrics"(
            cluster VARCHAR,
            run_id VARCHAR,
            job_id VARCHAR,
            execution_uid VARCHAR,
            process_index BIGINT,
            name VARCHAR,
            timestamp_ms BIGINT,
            seq BIGINT
        )
        """
    )
    database.execute("CREATE MACRO to_timestamp_millis(value) AS to_timestamp(value / 1000.0)")
    database.executemany(
        "INSERT INTO \"levanter.metrics\" VALUES (?, ?, ?, ?, 0, 'phase', ?, ?)",
        [
            (
                "cw-a",
                "hero-active",
                "/marin/hero-active-coord/train",
                "attempt-active",
                int((now - timedelta(hours=2)).timestamp() * 1000),
                1,
            ),
            (
                "cw-a",
                "hero-recent",
                "/marin/hero-recent-coord/train",
                "attempt-recent",
                int((now - timedelta(minutes=5)).timestamp() * 1000),
                2,
            ),
            (
                "cw-a",
                "hero-gb200-main-rack-20261002-02",
                "/dlwh/hero-gb200-main-rack-20261002-02-coord/train",
                "attempt-other-user",
                int((now - timedelta(minutes=5)).timestamp() * 1000),
                4,
            ),
            (
                "cw-a",
                "hero-old",
                "/marin/hero-old-coord/train",
                "attempt-old",
                int((now - timedelta(hours=2)).timestamp() * 1000),
                3,
            ),
        ],
    )

    recent_phase = database.execute(recent_phase_query(now)).fetch_arrow_table()

    active = (_hero_run("hero-active"),)
    phase_history = database.execute(phase_execution_query(now, active)).fetch_arrow_table()
    assert phase_history.column("run_id").to_pylist() == ["hero-active"]

    task_states = finelog_result(
        cluster=["cw-a"],
        job=["/marin/hero-active-coord"],
        state_at=[now],
        running_since=[now - timedelta(hours=3)],
        running=[64],
    )
    runs = watched_runs(task_states, pa.concat_tables((recent_phase, phase_history)), now)

    assert {(run.run_id, run.execution_uid) for run in runs} == {
        ("hero-active", "attempt-active"),
        ("hero-recent", "attempt-recent"),
    }


def _loss_windows(now: datetime, runs: tuple[HeroRun, ...], samples: list[tuple[str, datetime, float]]) -> pa.Table:
    """Run the alert's own SQL over (run_id, observed_at, loss) rows."""
    database = duckdb.connect()
    database.execute(
        """
        CREATE TABLE telemetry_v1(
            cluster VARCHAR,
            service VARCHAR,
            run_id VARCHAR,
            name VARCHAR,
            value DOUBLE,
            timestamp_ms BIGINT
        )
        """
    )
    database.execute('CREATE VIEW "levanter.metrics" AS SELECT * FROM telemetry_v1')
    database.executemany(
        "INSERT INTO telemetry_v1 VALUES ('cw-a', 'levanter', ?, 'train_loss', ?, ?)",
        [(run_id, loss, int(at.timestamp() * 1000)) for run_id, at, loss in samples],
    )
    return database.execute(loss_window_query(now, runs)).fetch_arrow_table()


def _steady_baseline(run_id: str, now: datetime) -> list[tuple[str, datetime, float]]:
    """Forty baseline samples alternating one hundredth around a loss of 3.5."""
    return [(run_id, now - timedelta(minutes=50) + timedelta(seconds=30 * i), 3.5 + 0.01 * (-1) ** i) for i in range(40)]


def _recent(run_id: str, now: datetime, losses: list[float]) -> list[tuple[str, datetime, float]]:
    return [(run_id, now - timedelta(minutes=4) + timedelta(seconds=15 * i), loss) for i, loss in enumerate(losses)]


def test_loss_spike_alert_fires_on_a_sustained_rise_and_not_on_a_single_step():
    """A skipped step and a divergence look identical in the mean of the recent
    window; the floor separates them. Here the blip run's recent mean is 3.96 and
    its floor is 3.5, against a band of 3.56."""
    now = datetime(2026, 7, 28, 12, tzinfo=UTC)
    runs = tuple(_hero_run(run_id) for run_id in ("hero-steady", "hero-blip", "hero-diverging"))
    samples = [
        *_steady_baseline("hero-steady", now),
        *_recent("hero-steady", now, [3.49] * 12),
        *_steady_baseline("hero-blip", now),
        *_recent("hero-blip", now, [3.5] * 6 + [9.0] + [3.5] * 5),
        *_steady_baseline("hero-diverging", now),
        *_recent("hero-diverging", now, [4.2] * 12),
    ]

    assert loss_spike_alert_rows(runs, _loss_windows(now, runs, samples)) == [
        {"cluster": "cw-a", "job": "/marin/hero-steady-coord", "run": "hero-steady", "reason": "healthy", "value": 0},
        {"cluster": "cw-a", "job": "/marin/hero-blip-coord", "run": "hero-blip", "reason": "healthy", "value": 0},
        {
            "cluster": "cw-a",
            "job": "/marin/hero-diverging-coord",
            "run": "hero-diverging",
            "reason": "spiking",
            "value": 1,
        },
    ]


def test_loss_spike_alert_fires_on_a_loss_that_stops_being_finite():
    now = datetime(2026, 7, 28, 12, tzinfo=UTC)
    runs = (_hero_run("hero-nan"),)
    samples = [
        *_steady_baseline("hero-nan", now),
        *_recent("hero-nan", now, [3.5] * 6 + [float("nan")] * 6),
    ]

    assert loss_spike_alert_rows(runs, _loss_windows(now, runs, samples)) == [
        {"cluster": "cw-a", "job": "/marin/hero-nan-coord", "run": "hero-nan", "reason": "not_finite", "value": 1}
    ]


def test_loss_spike_alert_waits_for_a_baseline_before_judging_a_rise():
    # A run that just started has no history to be an outlier against, and the
    # first steps after initialization are its loudest.
    now = datetime(2026, 7, 28, 12, tzinfo=UTC)
    runs = (_hero_run("hero-fresh"),)
    samples = [
        ("hero-fresh", now - timedelta(minutes=8), 11.0),
        ("hero-fresh", now - timedelta(minutes=7), 9.0),
        *_recent("hero-fresh", now, [8.0] * 12),
    ]

    assert loss_spike_alert_rows(runs, _loss_windows(now, runs, samples)) == [
        {"cluster": "cw-a", "job": "/marin/hero-fresh-coord", "run": "hero-fresh", "reason": "warming_up", "value": 0}
    ]


def test_loss_spike_alert_returns_explicit_zero_without_active_hero_runs():
    assert loss_spike_alert_rows((), pa.table({})) == [
        {"cluster": "fleet", "job": "", "run": "", "reason": "healthy", "value": 0}
    ]


def test_loss_spike_query_bounds_window_and_run():
    now = datetime(2026, 7, 28, 12, tzinfo=UTC)
    windows = _loss_windows(
        now,
        (_hero_run("hero-prod"),),
        [
            ("hero-prod", now - timedelta(minutes=61), 100.0),
            ("hero-prod", now - timedelta(minutes=60), 1.0),
            ("hero-other", now - timedelta(minutes=30), 100.0),
            ("hero-prod", now - timedelta(minutes=5), 2.0),
            ("hero-prod", now, 100.0),
        ],
    ).to_pylist()

    assert len(windows) == 1
    assert windows[0]["run_id"] == "hero-prod"
    assert windows[0]["baseline_samples"] == 1
    assert windows[0]["baseline_loss"] == pytest.approx(1.0)
    assert windows[0]["recent_samples"] == 1
    assert windows[0]["recent_loss"] == pytest.approx(2.0)


def _watched(
    run_id: str = "hero-a",
    *,
    iris_running: bool = True,
    iris_state_age: timedelta | None = timedelta(seconds=30),
    execution_uid: str | None = "attempt-1",
) -> WatchedRun:
    return WatchedRun(
        cluster="cw-a",
        root_job=f"/marin/{run_id}-coord",
        run_id=run_id,
        iris_running=iris_running,
        iris_state_age=iris_state_age,
        execution_uid=execution_uid,
    )


def _signals(now: datetime, metrics: dict[str, dict], run_id: str = "hero-a") -> dict:
    """Build the signal map the bridge folds out of one telemetry scan.

    Every run carries a fresh training phase unless a test overrides it, since
    the health checks describe a run that is training right now.
    """
    metrics = {"phase": {"latest": 1.0}} | metrics
    rows = {
        name: MetricSignal(
            latest=values["latest"],
            observed_at=values.get("observed_at", now - timedelta(seconds=30)),
            recent_samples=values.get("recent_samples", 0),
            recent_total=values.get("recent_total", 0.0),
            recent_below_floor=values.get("recent_below_floor", 0),
        )
        for name, values in metrics.items()
    }
    return {("cw-a", run_id): RunSignals(execution_uid="attempt-1", metrics=rows)}


def _reasons(rows: list[dict]) -> set[str]:
    return {row["reason"] for row in rows if row["value"] == 1}


def test_run_health_watches_a_run_whose_iris_state_row_went_stale():
    # The stall and loss rules enroll from iris.task_state alone, so a break in
    # that path silently stops watching a run that is still training.
    now = datetime(2026, 8, 21, 12, tzinfo=UTC)
    task_states = finelog_result(
        cluster=["cw-a"],
        job=["/marin/hero-a-coord"],
        state_at=[now - timedelta(minutes=20)],
        running_since=[now - timedelta(hours=3)],
        running=[64],
    )
    phase_runs = finelog_result(
        cluster=["cw-a"],
        run_id=["hero-a"],
        telemetry_job=["/marin/hero-a-coord/train"],
        execution_uid=["attempt-1"],
        phase_at=[now - timedelta(seconds=30)],
    )

    assert active_hero_runs(task_states, now) == ()
    runs = watched_runs(task_states, phase_runs, now)
    assert [(run.run_id, run.iris_running) for run in runs] == [("hero-a", False)]

    signals = _signals(now, {"phase": {"latest": 1.0}})
    assert "iris_state_stale" in _reasons(health_alert_rows(runs, signals, pa.table({}), {}, now))


def test_watched_run_keeps_an_old_phase_execution_without_phase_only_enrollment():
    now = datetime(2026, 8, 21, 12, tzinfo=UTC)
    task_states = finelog_result(
        cluster=["cw-a"],
        job=["/marin/hero-a-coord"],
        state_at=[now],
        running_since=[now - timedelta(hours=3)],
        running=[64],
    )
    old_phase = finelog_result(
        cluster=["cw-a", "cw-b"],
        run_id=["hero-a", "hero-old"],
        telemetry_job=["/marin/hero-a-coord/train", "/marin/hero-old-coord/train"],
        execution_uid=["attempt-1", "attempt-old"],
        phase_at=[now - timedelta(hours=2), now - timedelta(hours=2)],
    )

    runs = watched_runs(task_states, old_phase, now)

    assert [(run.run_id, run.execution_uid) for run in runs] == [("hero-a", "attempt-1")]


def test_silent_telemetry_pages_whether_or_not_iris_still_runs_the_tasks():
    # A crashed run stops publishing and stops being counted, which is the most
    # severe case, so the Iris state picks the reason rather than the firing.
    now = datetime(2026, 8, 21, 12, tzinfo=UTC)
    silent = _signals(now, {"phase": {"latest": 1.0, "observed_at": now - timedelta(minutes=20)}})

    assert _reasons(telemetry_alert_rows((_watched(),), silent, now)) == {"telemetry_gone"}
    assert _reasons(telemetry_alert_rows((_watched(iris_running=False),), silent, now)) == {"run_down"}


def test_a_finished_run_going_quiet_is_not_a_page():
    now = datetime(2026, 8, 21, 12, tzinfo=UTC)
    done = _signals(now, {"phase": {"latest": 2.0, "observed_at": now - timedelta(minutes=20)}})

    assert _reasons(telemetry_alert_rows((_watched(iris_running=False),), done, now)) == set()


def test_telemetry_alert_leaves_a_run_that_has_published_nothing_to_the_stall_rule():
    # Before Levanter's first sample there is no lost path to report, and
    # TrainingProgressStalled allows the full initialization budget.
    now = datetime(2026, 8, 21, 12, tzinfo=UTC)
    rows = telemetry_alert_rows((_watched(),), {}, now)

    assert rows == [{"cluster": "cw-a", "job": "/marin/hero-a-coord", "run": "hero-a", "reason": "healthy", "value": 0}]


def test_training_stall_alert_defers_a_silent_run_to_the_telemetry_rule():
    # One outage, one page: the stall rule reports the silence without firing.
    now = datetime(2026, 8, 21, 12, tzinfo=UTC)
    task_states = finelog_result(
        cluster=["cw-a"],
        job=["/marin/hero-a-coord"],
        state_at=[now],
        running_since=[now - timedelta(hours=3)],
        running=[64],
    )
    telemetry_metrics = finelog_result(
        cluster=["cw-a"] * 2,
        run_id=["hero-a"] * 2,
        telemetry_job=["/marin/hero-a-coord/train"] * 2,
        name=["phase", "progress_time_seconds"],
        value=[1.0, (now - timedelta(minutes=25)).timestamp()],
        ts=[now - timedelta(minutes=25)] * 2,
        execution_started_at=[now - timedelta(hours=3)] * 2,
    )

    (row,) = training_stall_alert_rows(active_hero_runs(task_states, now), telemetry_metrics, now)
    assert (row["reason"], row["value"]) == ("telemetry_gone", 0)


class DatabaseSource(FakeSource):
    """A finelog that answers every query from one DuckDB database."""

    def __init__(self, database: duckdb.DuckDBPyConnection) -> None:
        super().__init__()
        self._database = database

    def query(self, sql: str, *, max_rows: int) -> pa.Table:
        return self._database.execute(sql).fetch_arrow_table()


@pytest.mark.parametrize("silence", [timedelta(minutes=50), timedelta(hours=23)], ids=["recent", "day-old"])
def test_hero_alerts_page_a_root_silent_after_initializing_or_training_exactly_once(silence):
    # Each root has one running task and a 55-minute running interval. The
    # telemetry rule pages silence after training, so the stall rule keeps
    # silence after initialization under its 45-minute startup budget.
    now = datetime.now(UTC)
    database = duckdb.connect()
    install_finelog_dialect_macros(database)
    database.execute(
        'CREATE TABLE "iris.task_state"(cluster VARCHAR, root_job_id VARCHAR, ts TIMESTAMP, running BIGINT)'
    )
    database.execute(
        'CREATE TABLE "levanter.metrics"(cluster VARCHAR, run_id VARCHAR, job_id VARCHAR, execution_uid VARCHAR, '
        "process_index BIGINT, name VARCHAR, value DOUBLE, step BIGINT, timestamp_ms BIGINT, seq BIGINT)"
    )
    last_phases = {"hero-initializing": 0.0, "hero-training": 1.0, "hero-finished": 2.0}
    database.executemany(
        'INSERT INTO "iris.task_state" VALUES (?, ?, ?, ?)',
        [
            ("cw-a", f"/marin/{run_id}-coord", state_at, 1)
            for run_id in last_phases
            for state_at in (now - timedelta(minutes=55), now - timedelta(seconds=30))
        ],
    )
    database.executemany(
        "INSERT INTO \"levanter.metrics\" VALUES ('cw-a', ?, ?, 'attempt-1', 0, 'phase', ?, NULL, ?, 1)",
        [
            (run_id, f"/marin/{run_id}-coord/train", phase, int((now - silence).timestamp() * 1000))
            for run_id, phase in last_phases.items()
        ],
    )
    client = _client(DatabaseSource(database))

    pages = sorted(
        (alert, row["run"], row["reason"])
        for alert, route in (
            ("TrainingProgressStalled", "training_stalls"),
            ("TrainingTelemetryGone", "training_telemetry"),
        )
        for row in client.get(f"/finelog/marin/alerts/{route}").json()
        if row["value"] == 1
    )
    assert pages == [
        ("TrainingProgressStalled", "hero-initializing", "initializing_stale"),
        ("TrainingTelemetryGone", "hero-training", "telemetry_gone"),
    ]


def _loss_window_row(*, stddev: float) -> pa.Table:
    """A run whose loss floor climbed 1.2 between its trailing and recent windows."""
    return finelog_result(
        cluster=["cw-a"],
        run_id=["hero-a"],
        baseline_samples=[240],
        baseline_loss=[2.4],
        baseline_stddev=[stddev],
        baseline_floor=[2.1],
        recent_samples=[20],
        recent_loss=[3.4],
        recent_floor=[3.3],
        recent_peak=[3.5],
    )


def test_optimizer_alert_reads_the_loss_jump_gradient_norm_and_skipped_steps():
    now = datetime(2026, 8, 21, 12, tzinfo=UTC)
    runs = (_watched(),)
    signals = _signals(
        now,
        {
            "grad_norm_total": {"latest": 2.4},
            "optim_skipped_step": {"latest": 1.0, "recent_samples": 4, "recent_total": 4.0},
        },
    )

    # A trailing spread of 0.3 puts the six-sigma band at 4.2, above the new
    # floor, so this is the level shift TrainingLossSpike cannot see.
    assert _reasons(optimizer_alert_rows(runs, signals, _loss_window_row(stddev=0.3), now)) == {
        "loss_jump",
        "grad_norm_high",
        "steps_skipped",
    }


def test_loss_jump_reads_one_attempt_so_a_restore_is_not_a_rise():
    # A restore rewinds to a checkpoint, so the new attempt's loss sits above
    # where the old one left off. Windows spanning both would read that as a jump.
    now = datetime(2026, 8, 21, 12, tzinfo=UTC)
    database = duckdb.connect()
    database.execute(
        """
        CREATE TABLE telemetry_v1(
            cluster VARCHAR, service VARCHAR, run_id VARCHAR,
            execution_uid VARCHAR, name VARCHAR, value DOUBLE, timestamp_ms BIGINT
        )
        """
    )
    database.execute('CREATE VIEW "levanter.metrics" AS SELECT * FROM telemetry_v1')

    def at(minutes: float) -> int:
        return int((now - timedelta(minutes=minutes)).timestamp() * 1000)

    database.executemany(
        "INSERT INTO telemetry_v1 VALUES ('cw-a', 'levanter', 'hero-a', ?, 'train_loss', ?, ?)",
        [
            # The retry sits inside the hour, so both attempts land in the baseline.
            *(("attempt-1", 2.1, at(50 - i * 0.5)) for i in range(30)),
            *(("attempt-2", 3.4, at(20 - i * 0.5)) for i in range(30)),
            *(("attempt-2", 3.4, at(4 - i * 0.15)) for i in range(25)),
        ],
    )
    runs = (_watched(),)

    mixed = database.execute(loss_window_query(now, runs)).fetch_arrow_table()
    scoped = database.execute(loss_window_query(now, runs, ("attempt-2",))).fetch_arrow_table()
    signals = _signals(now, {})

    assert _reasons(optimizer_alert_rows(runs, signals, mixed, now)) == {"loss_jump"}
    assert _reasons(optimizer_alert_rows(runs, signals, scoped, now)) == set()


def test_loss_jump_defers_to_the_spike_rule_on_the_same_rise():
    # A tight trailing spread puts the same rise outside the band, so
    # TrainingLossSpike pages for it and this rule stays quiet.
    now = datetime(2026, 8, 21, 12, tzinfo=UTC)
    windows = _loss_window_row(stddev=0.02)

    assert _reasons(optimizer_alert_rows((_watched(),), {}, windows, now)) == set()
    assert _reasons(loss_spike_alert_rows((_hero_run("hero-a"),), windows)) == {"spiking"}


def test_optimizer_alert_ignores_a_gradient_norm_the_previous_attempt_left_behind():
    # A restarted run inherits its predecessor's last sample.
    now = datetime(2026, 8, 21, 12, tzinfo=UTC)
    stale = _signals(now, {"grad_norm_total": {"latest": 9.0, "observed_at": now - timedelta(minutes=40)}})

    assert _reasons(optimizer_alert_rows((_watched(),), stale, pa.table({}), now)) == set()


def test_health_alert_reads_routing_throughput_and_evaluation():
    now = datetime(2026, 8, 21, 12, tzinfo=UTC)
    signals = _signals(
        now,
        {
            "moe_drop_fraction": {"latest": 0.09},
            "train_router_routing_entropy_mean": {"latest": 5.4},
            "train_router_bias_min": {"latest": -460.0},
            "train_router_bias_max": {"latest": 120.0},
            "throughput_tokens_per_second": {"latest": 1.4e6, "recent_samples": 100, "recent_below_floor": 62},
            "throughput_mfu": {"latest": 31.0, "recent_samples": 100, "recent_below_floor": 4},
        },
    )
    evaluations = {"hero-a": EvalHistory(losses=(2.17, 2.31), latest_at=now - timedelta(minutes=10))}

    assert _reasons(health_alert_rows((_watched(),), signals, pa.table({}), evaluations, now)) == {
        "token_drops",
        "router_entropy",
        "router_bias",
        "throughput_low",
        "eval_regressed",
    }


@pytest.mark.parametrize("failure", ["timeout", "run-error"])
def test_health_endpoint_limits_wandb_failures_to_eligible_runs(monkeypatch, failure):
    now = datetime.now(UTC)
    phases = {
        "hero-a-initializing": (0.0, now),
        "hero-b-silent": (1.0, now - timedelta(minutes=20)),
        "hero-c-training": (1.0, now),
        "hero-d-training": (1.0, now),
    }

    class HealthSource(FakeSource):
        def query(self, sql: str, *, max_rows: int) -> pa.Table:
            if '"iris.task_state"' in sql or '"iris.task_event"' in sql:
                return pa.table({})
            run_fields = dict(cluster="cw-a", execution_uid="attempt-1")
            if "newest.latest_value" in sql:
                return pa.Table.from_pylist(
                    [
                        dict(
                            run_fields,
                            run_id=run_id,
                            name=metric,
                            latest_value=value,
                            observed_at=stamp,
                            recent_samples=1,
                            recent_total=value,
                            recent_below_floor=0,
                        )
                        for run_id, (phase, stamp) in phases.items()
                        for metric, value in [("phase", phase), ("train_router_routing_entropy_mean", 0.0)]
                    ]
                )
            return pa.Table.from_pylist(
                [
                    dict(run_fields, run_id=run_id, telemetry_job=f"/marin/{run_id}-coord/train", phase_at=stamp)
                    for run_id, (_, stamp) in phases.items()
                ]
            )

    requested_runs = []

    def post(client, url, *, json):
        requested_runs.append(json["variables"]["run"])
        if failure == "timeout":
            raise httpx.ReadTimeout("W&B timed out")
        return httpx.Response(200, json={"errors": [{"message": "run inaccessible"}]})

    monkeypatch.setattr(httpx.Client, "post", post)
    response = _client(HealthSource()).get("/finelog/marin/alerts/training_health")

    assert response.status_code == 200
    assert {(row["run"], row["reason"]) for row in response.json() if row["value"]} == {
        ("hero-c-training", "router_entropy"),
        ("hero-d-training", "router_entropy"),
    }
    assert requested_runs == (["hero-c-training", "hero-d-training"] if failure == "run-error" else ["hero-c-training"])


@pytest.mark.parametrize(
    ("latest", "previous", "two_samples_ago", "should_alert"),
    [
        pytest.param(2.01, 2.00, 1.99, True, id="higher-than-two-evals-ago"),
        pytest.param(2.05, 2.00, 2.10, True, id="one-step-rise-over-two-percent"),
        pytest.param(2.01, 2.00, 2.02, False, id="small-one-step-rise"),
        pytest.param(2.04, 2.00, 2.05, False, id="exactly-two-percent-one-step-rise"),
    ],
)
def test_eval_regression_uses_two_eval_history_and_two_percent_jump(
    latest: float, previous: float, two_samples_ago: float, should_alert: bool
):
    now = datetime(2026, 8, 21, 12, tzinfo=UTC)
    evaluations = {
        "hero-a": EvalHistory(losses=(two_samples_ago, previous, latest), latest_at=now - timedelta(minutes=10))
    }

    reasons = _reasons(health_alert_rows((_watched(),), _signals(now, {}), pa.table({}), evaluations, now))
    assert ("eval_regressed" in reasons) is should_alert


def test_eval_regression_compares_a_forks_first_evaluation_with_its_parents():
    # W&B gives a forked run its parent's evaluations up to the branch, so the first
    # evaluation after a hero relaunch has a history to regress against.
    now = datetime(2026, 8, 21, 12, tzinfo=UTC)
    stamp = (now - timedelta(minutes=10)).timestamp()
    parent_then_fork = [
        LoggedPoint(step=140_999, value=2.19, timestamp=stamp - 90_000),
        LoggedPoint(step=143_999, value=2.19, timestamp=stamp - 45_000),
        LoggedPoint(step=146_999, value=2.26, timestamp=stamp),
    ]
    evaluations = {"hero-a": eval_history(parent_then_fork)}

    reasons = _reasons(health_alert_rows((_watched(),), _signals(now, {}), pa.table({}), evaluations, now))
    assert "eval_regressed" in reasons

    # An evaluation older than the freshness window no longer describes the run.
    stale = {"hero-a": EvalHistory(losses=(2.19, 2.19, 2.26), latest_at=now - timedelta(hours=1))}
    assert "eval_regressed" not in _reasons(
        health_alert_rows((_watched(),), _signals(now, {}), pa.table({}), stale, now)
    )


def test_throughput_floor_needs_most_of_the_window_below_it():
    # One restart step at zero is not a slow run, and a window too short to have
    # a median says nothing.
    now = datetime(2026, 8, 21, 12, tzinfo=UTC)
    one_slow_step = {"latest": 2.4e6, "recent_samples": 100, "recent_below_floor": 1}
    barely_sampled = {"latest": 1.0e6, "recent_samples": 8, "recent_below_floor": 8}

    for tokens_per_second in (one_slow_step, barely_sampled):
        signals = _signals(now, {"throughput_tokens_per_second": tokens_per_second})
        assert _reasons(health_alert_rows((_watched(),), signals, pa.table({}), {}, now)) == set()


def test_health_alert_announces_a_controller_retry_on_the_run_that_owns_the_task():
    now = datetime(2026, 8, 21, 12, tzinfo=UTC)
    retries = finelog_result(
        cluster=["cw-a", "cw-a"],
        task_id=["/marin/hero-a-coord/train/17", "/u/other-coord/train/0"],
    )
    signals = _signals(now, {"phase": {"latest": 1.0}})

    assert _reasons(health_alert_rows((_watched(),), signals, retries, {}, now)) == {"task_retried"}


def test_run_health_alerts_stay_quiet_for_a_run_that_is_not_training():
    # A finished run leaves its last samples behind, an initializing attempt has
    # published none, and a silent one belongs to TrainingTelemetryGone.
    now = datetime(2026, 8, 21, 12, tzinfo=UTC)
    drops = {"moe_drop_fraction": {"latest": 0.4}}
    phases = (
        {"phase": {"latest": 2.0}},
        {"phase": {"latest": 0.0}},
        {"phase": {"latest": 1.0, "observed_at": now - timedelta(minutes=20)}},
    )

    for phase in phases:
        signals = _signals(now, {**phase, **drops})
        assert _reasons(health_alert_rows((_watched(),), signals, pa.table({}), {}, now)) == set()


def test_iris_state_stale_needs_a_state_row_that_went_stale():
    # The GCE clusters publish no task-state rollup at all, which is not a
    # rollup that broke.
    now = datetime(2026, 8, 21, 12, tzinfo=UTC)
    signals = _signals(now, {})

    never_published = _watched(iris_running=False, iris_state_age=None)
    assert _reasons(health_alert_rows((never_published,), signals, pa.table({}), {}, now)) == set()


def test_run_health_alerts_return_an_explicit_zero_without_a_watched_run():
    # noDataState is reserved for a monitoring-path failure.
    now = datetime(2026, 8, 21, 12, tzinfo=UTC)
    fleet = {"cluster": "fleet", "job": "", "run": "", "reason": "healthy", "value": 0}

    assert telemetry_alert_rows((), {}, now) == [fleet]
    assert optimizer_alert_rows((), {}, pa.table({}), now) == [fleet]
    assert health_alert_rows((), {}, pa.table({}), {}, now) == [fleet]


def _signal_database(samples: list[tuple[str, str, float, datetime, int]]) -> duckdb.DuckDBPyConnection:
    """A telemetry table of (execution_uid, name, value, observed_at, seq) rows for hero-a."""
    database = duckdb.connect()
    database.execute(
        """
        CREATE TABLE telemetry_v1(
            cluster VARCHAR,
            service VARCHAR,
            run_id VARCHAR,
            execution_uid VARCHAR,
            process_index VARCHAR,
            name VARCHAR,
            value DOUBLE,
            timestamp_ms BIGINT,
            seq BIGINT
        )
        """
    )
    database.execute('CREATE VIEW "levanter.metrics" AS SELECT * FROM telemetry_v1')
    database.execute("CREATE MACRO to_timestamp_millis(value) AS to_timestamp(value / 1000.0)")
    database.executemany(
        "INSERT INTO telemetry_v1 VALUES ('cw-a', 'levanter', 'hero-a', ?, '0', ?, ?, ?, ?)",
        [(execution, name, value, int(at.timestamp() * 1000), seq) for execution, name, value, at, seq in samples],
    )
    return database


def test_signal_query_reduces_the_newest_sample_and_the_health_window():
    now = datetime(2026, 8, 21, 12, tzinfo=UTC)
    database = _signal_database(
        [
            ("attempt-1", "phase", 1.0, now - timedelta(seconds=30), 8),
            ("attempt-1", "throughput_tokens_per_second", 1.0e6, now - timedelta(minutes=10), 1),
            ("attempt-1", "throughput_tokens_per_second", 1.2e6, now - timedelta(minutes=5), 2),
            ("attempt-1", "throughput_tokens_per_second", 2.6e6, now - timedelta(minutes=1), 3),
            # Outside the fifteen-minute health window, so the reductions ignore it.
            ("attempt-1", "throughput_tokens_per_second", 0.1e6, now - timedelta(minutes=40), 0),
            ("attempt-1", "optim_skipped_step", 1.0, now - timedelta(minutes=9), 4),
            ("attempt-1", "optim_skipped_step", 1.0, now - timedelta(minutes=2), 5),
        ]
    )

    query = signal_query(now, (_watched(),))
    run = signals_by_run(database.execute(query).fetch_arrow_table())["cw-a", "hero-a"]
    signals = run.metrics

    throughput = signals["throughput_tokens_per_second"]
    assert (throughput.latest, throughput.recent_samples, throughput.recent_below_floor) == (2.6e6, 3, 2)
    assert signals["optim_skipped_step"].recent_total == 2.0


def test_signal_query_reduces_one_task_attempt_at_a_time():
    # A retry keeps the run ID and takes a new execution_uid. Summing across both
    # would charge the new attempt with the steps the old one skipped.
    now = datetime(2026, 8, 21, 12, tzinfo=UTC)
    database = _signal_database(
        [
            ("attempt-1", "phase", 1.0, now - timedelta(minutes=9), 1),
            ("attempt-1", "optim_skipped_step", 1.0, now - timedelta(minutes=10), 2),
            ("attempt-1", "optim_skipped_step", 1.0, now - timedelta(minutes=9), 3),
            ("attempt-1", "grad_norm_total", 9.0, now - timedelta(minutes=9), 4),
            ("attempt-2", "phase", 1.0, now - timedelta(seconds=30), 5),
            ("attempt-2", "optim_skipped_step", 1.0, now - timedelta(seconds=40), 6),
        ]
    )

    run = signals_by_run(
        database.execute(signal_query(now, (_watched(execution_uid="attempt-2"),))).fetch_arrow_table()
    )["cw-a", "hero-a"]

    assert run.execution_uid == "attempt-2"
    assert run.metrics["optim_skipped_step"].recent_total == 1.0
    assert "grad_norm_total" not in run.metrics
    assert _reasons(optimizer_alert_rows((_watched(),), {("cw-a", "hero-a"): run}, pa.table({}), now)) == set()


def test_zephyr_stall_alert_distinguishes_stale_healthy_and_expired_producers():
    now = datetime(2026, 7, 28, 12, tzinfo=UTC)
    progress = finelog_result(
        cluster=["cw-a", "cw-a", "cw-a"],
        job=["/user/stale", "/user/healthy", "/user/expired"],
        execution=["run-stale", "run-healthy", "run-expired"],
        progress_time=[
            now.timestamp() - 46 * 60,
            now.timestamp() - 44 * 60,
            now.timestamp() - 60 * 60,
        ],
        producer_at=[
            now - timedelta(seconds=20),
            now - timedelta(seconds=20),
            now - timedelta(minutes=2),
        ],
    )

    assert zephyr_stall_alert_rows(progress, now) == [
        {
            "cluster": "cw-a",
            "job": "/user/stale",
            "execution": "run-stale",
            "reason": "shard_progress_stale",
            "value": 1,
        },
        {
            "cluster": "cw-a",
            "job": "/user/healthy",
            "execution": "run-healthy",
            "reason": "healthy",
            "value": 0,
        },
    ]


def test_zephyr_stall_alert_returns_explicit_zero_without_active_pipelines():
    assert zephyr_stall_alert_rows(pa.table({}), datetime(2026, 7, 28, tzinfo=UTC)) == [
        {"cluster": "fleet", "job": "", "execution": "", "reason": "healthy", "value": 0}
    ]


def test_alert_queries_use_int64_epoch_boundaries_and_project_timestamps():
    now = datetime(2026, 7, 28, 12, tzinfo=UTC)
    run = HeroRun("cw-a", "/marin/hero-prod-coord", "hero-prod", now - timedelta(hours=1))
    training_sql = telemetry_query(now, (run,))
    zephyr_sql = zephyr_progress_query(now)

    for sql in (training_sql, zephyr_sql):
        assert "timestamp_ms >= CAST(EXTRACT(EPOCH FROM TIMESTAMP '" in sql
        assert "timestamp_ms < CAST(EXTRACT(EPOCH FROM TIMESTAMP '" in sql
        assert "* 1000 AS BIGINT)" in sql
        assert "to_timestamp_millis(timestamp_ms)" in sql
        assert "AS origin_cluster" in sql
        assert "json_get_string" not in sql
        assert "timestamp_ms >= TIMESTAMP" not in sql


def test_zephyr_alert_query_keeps_job_identity_across_the_schema_transition():
    now = datetime(2026, 7, 28, 12, tzinfo=UTC)
    database = duckdb.connect()
    database.execute("CREATE MACRO to_timestamp_millis(value) AS make_timestamp_ms(value)")
    database.execute("CREATE MACRO json_get(value, key) AS json_extract_string(value, key)")
    database.execute(
        """
        CREATE TABLE telemetry_v1(
            cluster VARCHAR,
            service VARCHAR,
            job_id VARCHAR,
            name VARCHAR,
            value DOUBLE,
            timestamp_ms BIGINT,
            seq BIGINT,
            resource_attributes_json VARCHAR,
            attributes_json VARCHAR
        )
        """
    )
    database.execute('CREATE VIEW "telemetry_v1.zephyr" AS SELECT * FROM telemetry_v1')
    database.executemany(
        "INSERT INTO telemetry_v1 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (
                "marin",
                "zephyr",
                None,
                "progress_time_seconds",
                1_785_239_940.0,
                1_785_239_940_002,
                1,
                '{"job_id":"old-zephyr-job"}',
                '{"run":"old-execution"}',
            ),
            (
                "marin",
                "zephyr",
                "new-zephyr-job",
                "progress_time_seconds",
                1_785_239_940.0,
                1_785_239_940_003,
                2,
                "{}",
                '{"run":"new-execution"}',
            ),
        ],
    )

    zephyr_jobs = {row[0] for row in database.execute(f"SELECT job FROM ({zephyr_progress_query(now)})").fetchall()}
    assert zephyr_jobs == {"old-zephyr-job", "new-zephyr-job"}


class FakeLoomAlerts(LoomAlertClient):
    def __init__(self, result: dict | None = None, error: LoomAlertDeliveryError | None = None) -> None:
        self.result = result
        self.error = error

    async def submit(self, payload: object) -> dict | None:
        if self.error is not None:
            raise self.error
        return self.result


def test_loom_alert_route_returns_an_accepted_run():
    resp = _client(FakeSource(), loom_alerts=FakeLoomAlerts({"id": "run-1"})).post(
        "/alerts/loom", json={"alerts": [{"status": "firing"}]}
    )
    assert resp.status_code == 202
    assert resp.json() == {"accepted": True, "run": {"id": "run-1"}}


def test_loom_alert_route_returns_retryable_failure_for_delivery_errors():
    resp = _client(
        FakeSource(),
        loom_alerts=FakeLoomAlerts(error=LoomAlertDeliveryError("loom.example returned HTTP 503")),
    ).post("/alerts/loom", json={"alerts": [{"status": "firing"}]})
    assert resp.status_code == 502
    assert resp.json() == {"error": "loom.example returned HTTP 503"}


def test_finelog_fleet_health_combines_the_main_hub_and_k8s_mirrors():
    fleet = K8sFleet([make_k8s_source(k8s_api(healthy_k8s_routes()))])

    rows = _client(FakeSource(), k8s_fleet=fleet).get("/finelog/marin/fleet_health").json()

    assert [(row["cluster"], row["server"], row["role"], row["responsive"]) for row in rows] == [
        ("marin", "finelog-marin", "hub", True),
        ("cw-a", "finelog-cw-a", "mirror", True),
    ]


def test_finelog_fleet_alert_marks_slow_and_unresponsive_servers():
    slow_hub = FakeSource(
        health=FinelogHealth(
            cluster="marin",
            server="finelog-marin",
            role=FinelogRole.HUB,
            responsive=True,
            ready=1,
            desired=1,
            latency_ms=5000,
            error_class="",
            error="",
        )
    )
    routes = healthy_k8s_routes()
    routes[FINELOG_DEPLOYMENTS_PATH] = [
        deployment("iris", "finelog-cw-a", ready=0, containers=("finelog",), env=FINELOG_RELAY_ENV)
    ]
    fleet = K8sFleet([make_k8s_source(k8s_api(routes))])

    assert _client(slow_hub, k8s_fleet=fleet).get("/finelog/marin/alerts/fleet_health").json() == [
        {
            "cluster": "marin",
            "server": "finelog-marin",
            "role": "hub",
            "state": "slow",
            "error_class": "",
            "value": 1,
        },
        {
            "cluster": "cw-a",
            "server": "finelog-cw-a",
            "role": "mirror",
            "state": "unresponsive",
            "error_class": "readiness",
            "value": 1,
        },
    ]


def test_table_segment_routes_expose_level_counts_and_flag_only_the_l0_backlog():
    backlog = L0_SEGMENT_BACKLOG_THRESHOLD
    tables = (
        TableStorageStats("log", backlog + 40, (backlog, 30, 10), row_count=9, byte_size=4096),
        # Far more segments in total than the threshold, but merged ones: not a backlog.
        TableStorageStats("iris.task", backlog * 6, (12, 30, 8, backlog * 6 - 50), row_count=7, byte_size=2048),
        # The server's list stops at the highest level that holds a segment.
        TableStorageStats("flushed", backlog, (backlog,), row_count=5, byte_size=1024),
        TableStorageStats("merged", 3, (0, 0, 3), row_count=5, byte_size=1024),
        TableStorageStats("empty", 0, (), row_count=0, byte_size=0),
    )
    client = _client(FakeSource(table_segments=tables))

    rows = {row["namespace"]: row for row in client.get("/finelog/marin/table_segments").json()}
    assert [rows["flushed"][column] for column in LEVEL_COLUMNS] == [backlog, 0, 0, 0]
    assert [rows["merged"][column] for column in LEVEL_COLUMNS] == [0, 0, 3, 0]
    assert rows["log"] == {
        "namespace": "log",
        "segment_count": backlog + 40,
        "l0_segment_count": backlog,
        "l1_segment_count": 30,
        "l2_segment_count": 10,
        "l3_segment_count": 0,
        "row_count": 9,
        "byte_size": 4096,
    }
    assert rows["empty"]["l0_segment_count"] == 0
    assert client.get("/finelog/marin/alerts/table_segments").json() == [
        {"cluster": "marin", "namespace": "empty", "state": "healthy", "value": 0},
        {"cluster": "marin", "namespace": "flushed", "state": "backlogged", "value": 1},
        {"cluster": "marin", "namespace": "iris.task", "state": "healthy", "value": 0},
        {"cluster": "marin", "namespace": "log", "state": "backlogged", "value": 1},
        {"cluster": "marin", "namespace": "merged", "state": "healthy", "value": 0},
    ]


def test_table_segment_alert_fires_once_for_a_hub_without_level_counts():
    tables = (
        TableStorageStats("log", 2_780, (), row_count=9, byte_size=4096),
        TableStorageStats("iris.task", 328, (), row_count=7, byte_size=2048),
    )
    client = _client(FakeSource(table_segments=tables))

    assert client.get("/finelog/marin/alerts/table_segments").json() == [
        {"cluster": "marin", "namespace": "", "state": "no_level_counts", "value": 1},
    ]
    assert client.get("/finelog/marin/table_segments").json()[0]["l0_segment_count"] is None


def test_table_segment_alert_does_not_fire_while_the_hub_is_unavailable():
    client = _client(FakeSource(table_segments_raises=FinelogUnavailableError("unavailable")))

    assert client.get("/finelog/marin/alerts/table_segments").json() == [
        {"cluster": "marin", "namespace": "", "state": "unavailable", "value": 0},
    ]


def test_relay_status_routes_expose_the_snapshot_and_an_explicit_healthy_value():
    now_ms = round(datetime.now(UTC).timestamp() * 1000)
    relay = RelaySenderStatus(
        cluster="cw-a",
        boot_id="boot",
        report_sequence=2,
        target="https://hub",
        received_at_ms=now_ms,
        namespaces=(
            RelayNamespaceStatus(
                namespace="telemetry_v1.node_agent",
                visible_high_water=12,
                published_high_water=11,
                settled_cursor=10,
                publication_progress_at_ms=now_ms,
                cursor_progress_at_ms=now_ms,
            ),
        ),
    )
    client = _client(FakeSource(relay_status=(relay,)))

    assert client.get("/finelog/marin/relay_status").json()[0]["cluster"] == "cw-a"
    row = next(row for row in client.get("/finelog/marin/alerts/relay_status").json() if row["cluster"] == "cw-a")
    assert row == {
        "cluster": "cw-a",
        "namespace": "telemetry_v1.node_agent",
        "state": "healthy",
        "value": 0,
    }


def test_workload_overview_counts_issue_rows_and_keeps_explicit_zeros():
    assert workload_overview([], []) == [{"pending_pods": 0, "crashlooping_containers": 0}]
    assert workload_overview(
        [{"pod": "queued"}, {"error_class": "network"}],
        [{"container": "trainer"}, {"container": "logger"}],
    ) == [{"pending_pods": 1, "crashlooping_containers": 2}]


def test_cache_coalesces_concurrent_misses_on_one_key():
    # N callers racing a cold key compute once. Pin the order: the first caller is
    # inside compute, holding the key lock, before the rest start.
    cache: TtlCache[int] = TtlCache(ttl=60.0)
    computing = threading.Event()
    release = threading.Event()
    calls: list[int] = []
    results: list[int] = []

    def compute():
        calls.append(1)
        computing.set()
        release.wait(timeout=5)
        return 7

    def worker():
        results.append(cache.get_or_compute("k", compute))

    first = threading.Thread(target=worker)
    first.start()
    assert computing.wait(timeout=5), "first caller never entered compute"
    others = [threading.Thread(target=worker) for _ in range(3)]
    for t in others:
        t.start()
    release.set()
    for t in [first, *others]:
        t.join(timeout=10)

    assert len(calls) == 1
    assert results == [7, 7, 7, 7]


def test_cache_reuses_compute_failures_until_the_ttl_expires():
    cache: TtlCache[int] = TtlCache(ttl=60.0)
    calls: list[int] = []

    def compute() -> int:
        calls.append(1)
        raise ValueError("upstream timed out")

    for _ in range(3):
        with pytest.raises(ValueError, match="upstream timed out"):
            cache.get_or_compute("k", compute)

    assert calls == [1]


def test_cache_prunes_expired_entries_on_write():
    # Keys embed a rotating time bucket, so an insert-only cache grows without bound
    # on a long-lived process. At ttl=0 every entry is stale on arrival.
    cache: TtlCache[int] = TtlCache(ttl=0.0)
    for i in range(50):
        cache.get_or_compute(f"bucket-{i}", lambda i=i: i)
    assert len(cache) == 0


def test_the_producer_census_refuses_a_window_wider_than_it_will_scan():
    # max_rows bounds the answer, not the scan, so an unbounded window is a request to read the
    # whole retained table.
    resp = _producers(
        _client(FakeSource(_PRODUCER_ROW)),
        **{"from": str(int(FROM_MS) - 30 * 24 * 60 * 60 * 1000), "to": TO_MS},
    )

    assert resp.status_code == 400
    assert "maximum" in resp.json()["error"]


def test_cache_evicts_oldest_values_to_bound_retained_bytes():
    cache = TtlCache(60, max_size=5, get_size=len)
    assert cache.get_or_compute("a", lambda: b"aaa") == b"aaa"
    assert cache.get_or_compute("b", lambda: b"bbb") == b"bbb"
    assert cache.get_or_compute("b", lambda: b"wrong") == b"bbb"
    assert cache.get_or_compute("a", lambda: b"new") == b"new"
    assert cache.get_or_compute("large", lambda: b"too large") == b"too large"
    assert cache.get_or_compute("large", lambda: b"fresh") == b"fresh"


@pytest.mark.parametrize("error_type", [ValueError, QueryResultTooLargeError])
def test_cached_failure_releases_query_locals_and_cause(error_type):
    cache = TtlCache(60)
    tables = []
    calls = []

    def compute():
        calls.append(1)
        table = pa.table({"value": [1, 2]})
        tables.append(weakref.ref(table))
        try:
            raise RuntimeError("transport failed")
        except RuntimeError as cause:
            raise error_type("query failed") from cause

    for _ in range(3):
        with pytest.raises(error_type, match="query failed"):
            cache.get_or_compute("query", compute)
        gc.collect()
        assert all(table() is None for table in tables)
    assert calls == [1]


def test_cached_upstream_error_preserves_http_status_without_response_locals():
    cache = TtlCache(60)
    calls = []

    def compute():
        calls.append(1)
        raise UpstreamError("github", "not found", status_code=404)

    for _ in range(2):
        with pytest.raises(UpstreamError) as caught:
            cache.get_or_compute("query", compute)
        assert caught.value.source == "github"
        assert caught.value.status_code == 404
    assert calls == [1]


def test_rejected_arrow_samples_are_not_retained_by_failure_cache():
    tables = []
    calls = []

    class Source:
        def query(self, sql, *, max_rows):
            calls.append(sql)
            table = pa.table({"points": [[1.0, 2.0]]})
            tables.append(weakref.ref(table))
            return table

    cache = TtlCache(60, max_size=1024, get_size=lambda table: table.nbytes)
    query = SourceQuery("samples", "SELECT points", max_rows=1, max_samples=1)
    for _ in range(2):
        with pytest.raises(QueryResultTooLargeError, match="sample budget"):
            _dataset_source(Source(), "marin", query, 1, cache)
        gc.collect()
        assert all(table() is None for table in tables)
    assert calls == [query.sql]
