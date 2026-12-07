# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as Record

import duckdb
import pytest
from accelerator_observability import accelerator_overview_dataset
from config import ClusterTarget
from conftest import bridge_config, install_finelog_dialect_macros
from dashboard_dataset import DashboardDataset
from dashboard_stitch import stitch_all
from jobs_observability import jobs_overview_dataset
from node_observability import node_overview_dataset
from rl_execution_observability import rl_execution_dataset
from rl_observability import RL_RECENT_RUN_LINK_WINDOW_MS, recent_rl_runs_dataset, rl_gpu_dataset, rl_overview_dataset
from runs_observability import runs_overview_dataset
from server import create_app
from serving_observability import SERVING_MAX_JOBS, serving_overview_dataset
from starlette.testclient import TestClient
from training_observability import training_overview_dataset
from zephyr_observability import zephyr_overview_dataset

ROOT = Path(__file__).resolve().parent.parent


def _source_and_queries(database: duckdb.DuckDBPyConnection):
    queries: list[str] = []
    query_limits: list[int] = []

    def query(sql: str, *, max_rows: int):
        queries.append(sql)
        query_limits.append(max_rows)
        # DuckDB calls DataFusion's ordered FIRST_VALUE aggregate FIRST.
        table = database.execute(sql.replace("FIRST_VALUE(", "FIRST(")).fetch_arrow_table()
        if table.num_rows > max_rows:
            raise AssertionError(f"query returned {table.num_rows} rows with a {max_rows}-row cap")
        return table

    return (
        Record(
            target=ClusterTarget("marin", "project", "zone", "fleet", "cluster"),
            query=query,
        ),
        queries,
        query_limits,
    )


def _app(source, *, max_rows: int = 1000):
    return create_app(replace(bridge_config(), max_rows=max_rows), {"marin": source}, {}, None, None, None)


def _materialize_sources(database: duckdb.DuckDBPyConnection, dataset: DashboardDataset, *names: str) -> None:
    selected = set(names)
    for source in dataset.sources:
        if source.name in selected:
            database.execute(f'CREATE TEMP TABLE "{source.name}" AS {source.sql}')


def _result_rows(database: duckdb.DuckDBPyConnection, sql: str) -> list[dict[str, object]]:
    result = database.execute(sql)
    columns = [description[0] for description in result.description]
    return [dict(zip(columns, row, strict=True)) for row in result.fetchall()]


def test_node_overview_serves_every_panel_from_one_source_query() -> None:
    database = duckdb.connect()
    database.execute(
        """CREATE TABLE "telemetry_v1.node_agent"(
               cluster VARCHAR, node_name VARCHAR, service VARCHAR, name VARCHAR,
               attributes_json VARCHAR, timestamp_ms BIGINT, seq BIGINT, value DOUBLE)"""
    )
    database.execute(
        """CREATE MACRO named_struct(k1, v1, k2, v2, k3, v3)
                   AS struct_pack(timestamp_ms := v1, seq := v2, value := v3)"""
    )
    gpu = json.dumps(
        {
            "gpu_index": "0",
            "gpu_uuid": "GPU-0",
            "pci_bus_id": "0000:01:00.0",
            "gpu_model": "H100",
            "driver_version": "1",
            "device_kind": "gpu",
            "source_replica_uid": "node-a",
        }
    )
    rows: list[tuple[int, str, float]] = []
    for timestamp in (0, 15_000, 30_000):
        rows.extend(
            (timestamp, name, value)
            for name, value in [
                ("gpu_power_watts", 400),
                ("gpu_utilization_percent", 80),
                ("gpu_sm_active_ratio", 0.5),
                ("gpu_tensor_active_ratio", 0.25),
                ("gpu_temperature_celsius", 70),
                ("gpu_memory_temperature_celsius", 75),
                ("gpu_memory_used_bytes", 40),
                ("gpu_memory_total_bytes", 80),
                ("node_cpu_utilization_percent", 60),
                ("node_memory_used_bytes", 30),
                ("node_memory_total_bytes", 60),
                ("node_disk_used_bytes", 20),
                ("node_disk_total_bytes", 80),
                ("node_network_receive_bytes", timestamp * 10),
                ("node_network_transmit_bytes", timestamp * 20),
                ("hardware_inventory", 1),
            ]
        )
    database.executemany(
        "INSERT INTO \"telemetry_v1.node_agent\" VALUES ('cw-a', 'node-a', 'iris-node-agent', ?, ?, ?, ?, ?)",
        [(name, gpu, timestamp, seq, value) for seq, (timestamp, name, value) in enumerate(rows)],
    )
    database.executemany(
        "INSERT INTO \"telemetry_v1.node_agent\" VALUES ('cw-a', 'node-a', 'iris-node-agent', ?, ?, 30000, ?, ?)",
        [
            ("gpu_nvlink_receive_bytes_per_second", gpu, 10_001, 10),
            ("gpu_nvlink_transmit_bytes_per_second", gpu, 10_002, 20),
            ("gpu_pcie_receive_bytes_per_second", gpu, 10_003, 30),
            ("gpu_pcie_transmit_bytes_per_second", gpu, 10_004, 40),
            ("gpu_xid_error_code", gpu, 10_005, 0),
            ("gpu_row_remap_failures", gpu, 10_006, 0),
            ("gpu_pcie_replay_errors", gpu, 10_007, 0),
        ],
    )
    source, queries, _ = _source_and_queries(database)
    params = {
        "clusters": "cw-a",
        "nodes": "node-a",
        "from": 0,
        "to": 45_000,
        "bucket_ms": 15_000,
    }
    sections = node_overview_dataset(("cw-a",), ("node-a",), 0, 45_000, 15_000).views

    with TestClient(_app(source)) as client:
        results = {
            view: client.get("/finelog/marin/v1/node/overview", params={**params, "view": view}) for view in sections
        }

    assert len(queries) == 1
    assert all(response.status_code == 200 for response in results.values())
    assert {row["value"] for row in results["power"].json()} == {400}
    assert {row["value"] for row in results["memory"].json()} == {50}
    assert results["inventory"].json() == [
        {
            "section": "inventory",
            "gpu": "0",
            "uuid": "GPU-0",
            "pci_bus": "0000:01:00.0",
            "model": "H100",
            "driver": "1",
            "lag": 15.0,
        }
    ]
    assert results["faults"].json() == []


def test_zephyr_overview_serves_every_panel_from_one_ranked_snapshot() -> None:
    database = duckdb.connect()
    database.execute(
        """CREATE TABLE "zephyr.shuffle"(
               execution_id VARCHAR, stage_name VARCHAR, target_shard BIGINT, num_targets BIGINT,
               input_rows BIGINT, payload_bytes BIGINT, num_sources BIGINT, attempt BIGINT,
               ts TIMESTAMP, seq BIGINT)"""
    )
    database.execute(
        "CREATE MACRO to_timestamp_millis(ms) AS TIMESTAMP '1970-01-01 00:00:00' + ms * INTERVAL 1 MILLISECOND"
    )
    database.execute(
        """INSERT INTO "zephyr.shuffle" VALUES
           ('execution', 'reduce', 0, 2, NULL, NULL, NULL, 0, TIMESTAMP '1970-01-01 00:00:01', 1),
           ('execution', 'reduce', 0, 2, 10, 100, 3, 1, TIMESTAMP '1970-01-01 00:00:02', 2),
           ('execution', 'reduce', 1, 2, NULL, NULL, NULL, 0, TIMESTAMP '1970-01-01 00:00:01', 3)"""
    )
    source, queries, query_limits = _source_and_queries(database)
    params = {"execution_id": "execution", "stage_name": "reduce", "from": 0, "to": 10_000}
    sections = zephyr_overview_dataset("execution", "reduce", 0, 10_000).views

    with TestClient(_app(source)) as client:
        results = {
            view: client.get("/finelog/marin/v1/zephyr/overview", params={**params, "view": view}) for view in sections
        }

    assert len(queries) == 1
    assert all(response.status_code == 200 for response in results.values())
    assert results["rows"].json() == [{"section": "rows", "target_reducer": "0", "input_rows": 10}]
    assert results["coverage"].json() == [
        {
            "section": "coverage",
            "observed_targets": 1,
            "expected_targets": 2,
            "unreported_targets": 1,
            "reported_empty_targets": 0,
            "observed_input_rows": 10,
        }
    ]
    assert [row["status"] for row in results["reducers"].json()] == ["REPORTED", "UNREPORTED"]

    with TestClient(_app(source, max_rows=3)) as client:
        capped = client.get("/finelog/marin/v1/zephyr/overview", params={**params, "view": "coverage"})

    assert capped.status_code == 400
    assert query_limits[-1] == 3


def test_priority_dashboards_use_only_bounded_panel_endpoints() -> None:
    dashboards = stitch_all(ROOT / "dashboards", ROOT / "dashboards" / "panels")
    start_ms, end_ms = 0, 60_000
    sections = {
        "node": frozenset(node_overview_dataset(("cw-a",), ("node-a",), start_ms, end_ms, 15_000).views),
        "zephyr": frozenset(zephyr_overview_dataset("execution", "stage", start_ms, end_ms).views),
        "serving": frozenset(serving_overview_dataset(("job",), start_ms, end_ms, 60_000).views),
        "training": frozenset(training_overview_dataset("run", start_ms, end_ms, 15_000).views),
        "runs": frozenset(runs_overview_dataset(("cw-a",), ("run",), start_ms, end_ms, 15_000).views),
        "rl": frozenset(rl_overview_dataset(("cw-a",), "run", start_ms, end_ms, 15_000).views),
        "rl_gpu": frozenset(rl_gpu_dataset(("cw-a",), "run", start_ms, end_ms, 15_000).views),
        "accelerator": frozenset(accelerator_overview_dataset(("cw-a",), start_ms, end_ms, 15_000).views),
        "jobs": frozenset(jobs_overview_dataset(("cw-a",), ("job",), start_ms, end_ms, 15_000).views),
        "recent_rl": frozenset(recent_rl_runs_dataset(start_ms, end_ms).views),
        "rl_execution": frozenset(
            rl_execution_dataset(("cw-a",), "run", "job", ("execution",), start_ms, end_ms, 15_000).views
        ),
    }
    expected = {
        "nodes.json": {"/v1/node/overview": (9, sections["node"])},
        "zephyr.json": {"/v1/zephyr/overview": (4, sections["zephyr"])},
        "serving.json": {"/v1/serving/overview": (8, sections["serving"])},
        "training.json": {"/v1/training/overview": (16, sections["training"])},
        "runs.json": {"/v1/runs/overview": (8, sections["runs"])},
        "rl_runs.json": {
            "/v1/rl/overview": (10, sections["rl"]),
            "/v1/rl/gpu": (5, sections["rl_gpu"]),
            "/v1/rl/execution": (58, sections["rl_execution"]),
        },
        "jobs.json": {"/v1/jobs/overview": (17, sections["jobs"])},
        "accelerators.json": {"/v1/accelerator/overview": (18, sections["accelerator"])},
        "home.json": {
            "/v1/accelerator/overview": (4, sections["accelerator"]),
            "/v1/jobs/overview": (4, sections["jobs"]),
            "/v1/rl/recent": (1, sections["recent_rl"]),
        },
    }

    for filename, endpoints in expected.items():
        targets = [
            target
            for panel in dashboards[filename]["panels"]
            for nested in (panel, *panel.get("panels", []))
            for target in nested.get("targets", [])
        ]
        assert all(target.get("url") != "/query" for target in targets), filename
        for endpoint, (count, sections) in endpoints.items():
            endpoint_targets = [target for target in targets if target.get("url") == endpoint]
            assert len(endpoint_targets) == count, filename
            dataset_keys = {
                tuple(
                    (param["key"], param["value"]) for param in target["url_options"]["params"] if param["key"] != "view"
                )
                for target in endpoint_targets
            }
            assert len(dataset_keys) == 1, filename
            if any(param["key"] == "bucket_ms" for param in endpoint_targets[0]["url_options"]["params"]):
                point_limits = {
                    nested.get("maxDataPoints")
                    for panel in dashboards[filename]["panels"]
                    for nested in (panel, *panel.get("panels", []))
                    if any(target.get("url") == endpoint for target in nested.get("targets", []))
                }
                assert len(point_limits) == 1 and None not in point_limits, filename
            views = {
                param["value"]
                for target in endpoint_targets
                for param in target["url_options"]["params"]
                if param["key"] == "view"
            }
            assert views <= sections, filename


def test_domain_source_counts_stay_within_the_declared_budget() -> None:
    start_ms, end_ms = 0, 60_000
    datasets = {
        "node": node_overview_dataset(("cw-a",), ("node-a",), start_ms, end_ms, 15_000),
        "zephyr": zephyr_overview_dataset("execution", "stage", start_ms, end_ms),
        "serving": serving_overview_dataset(("job",), start_ms, end_ms, 60_000),
        "training": training_overview_dataset("run", start_ms, end_ms, 15_000),
        "runs": runs_overview_dataset(("cw-a",), ("run",), start_ms, end_ms, 15_000),
        "rl": rl_overview_dataset(("cw-a",), "run", start_ms, end_ms, 15_000),
        "rl_gpu": rl_gpu_dataset(("cw-a",), "run", start_ms, end_ms, 15_000),
        "accelerator": accelerator_overview_dataset(("cw-a",), start_ms, end_ms, 15_000),
        "jobs": jobs_overview_dataset(("cw-a",), ("job",), start_ms, end_ms, 15_000),
        "recent_rl": recent_rl_runs_dataset(start_ms, end_ms),
        "rl_execution": rl_execution_dataset(("cw-a",), "run", "job", ("execution",), start_ms, end_ms, 15_000),
    }
    assert {name: len(dataset.sources) for name, dataset in datasets.items()} == {
        "node": 1,
        "zephyr": 1,
        "serving": 2,
        "training": 4,
        "runs": 2,
        "rl": 2,
        "rl_gpu": 1,
        "accelerator": 3,
        "jobs": 5,
        "recent_rl": 1,
        "rl_execution": 10,
    }


def test_accelerator_sources_preserve_stale_devices_and_aggregate_each_gpu_once() -> None:
    database = duckdb.connect()
    database.execute(
        """CREATE TABLE "telemetry_v1.node_agent"(
               cluster VARCHAR, node_name VARCHAR, service VARCHAR, name VARCHAR,
               attributes_json VARCHAR, timestamp_ms BIGINT, value DOUBLE)"""
    )
    database.execute(
        """CREATE TABLE "levanter.metrics"(
               cluster VARCHAR, node_name VARCHAR, run_id VARCHAR, step BIGINT, timestamp_ms BIGINT)"""
    )
    database.execute("CREATE MACRO json_get(document, key) AS json_extract_string(document, '$.' || key)")
    rows = []
    for gpu, watts in (("GPU-0", 100.0), ("GPU-1", 200.0)):
        attributes = json.dumps({"gpu_uuid": gpu, "gpu_index": gpu[-1], "gpu_model": "H100"})
        rows.extend(
            [
                ("cw-a", "node-a", "iris-node-agent", "gpu_power_watts", attributes, 0, watts),
                ("cw-a", "node-a", "iris-node-agent", "gpu_power_watts", attributes, 1_000, watts),
                ("cw-a", "node-a", "iris-node-agent", "hardware_inventory", attributes, 900_000, 1.0),
            ]
        )
    database.executemany('INSERT INTO "telemetry_v1.node_agent" VALUES (?, ?, ?, ?, ?, ?, ?)', rows)
    database.execute("INSERT INTO \"levanter.metrics\" VALUES ('cw-a', 'node-a', 'run-a', 1, 0)")
    dataset = accelerator_overview_dataset(("cw-a",), 0, 1_200_000, 30_000)
    _materialize_sources(database, dataset, "devices", "attribution")

    freshness = _result_rows(database, dataset.views["freshness"])
    model_power = _result_rows(database, dataset.views["model_power"])
    run_power = _result_rows(database, dataset.views["run_power"])

    assert freshness == [{"cluster": "cw-a", "gpus": 2, "nodes": 1, "lag_seconds": 1199.0}]
    assert model_power[0]["value"] == pytest.approx(0.3)
    assert run_power[0]["value"] == pytest.approx(0.3)


def test_jobs_views_keep_selected_jobs_and_independent_top_twenty_rankings() -> None:
    database = duckdb.connect()
    database.execute(
        """CREATE TABLE "iris.task_state"(
               ts TIMESTAMP, cluster VARCHAR, root_job_id VARCHAR,
               pending BIGINT, assigned BIGINT, building BIGINT, running BIGINT,
               oldest_pending_age_ms BIGINT, oldest_building_age_ms BIGINT)"""
    )
    database.execute(
        """CREATE TABLE "iris.task"(
               ts TIMESTAMP, cluster VARCHAR, task_id VARCHAR,
               memory_mb DOUBLE, cpu_millicores DOUBLE)"""
    )
    database.execute(
        """CREATE TABLE "iris.worker"(
               ts TIMESTAMP, cluster VARCHAR, worker_id VARCHAR, cpu_pct DOUBLE, mem_bytes DOUBLE)"""
    )
    database.execute(
        "CREATE MACRO to_timestamp_millis(ms) AS TIMESTAMP '1970-01-01 00:00:00' + ms * INTERVAL 1 MILLISECOND"
    )
    database.execute("CREATE MACRO date_bin(width, moment) AS time_bucket(width, moment)")
    database.executemany(
        'INSERT INTO "iris.task_state" VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
        [
            ("1970-01-01 00:00:01", "cw-a", "selected", 1, 0, 0, 1, 0, 0),
            ("1970-01-01 00:00:01", "cw-a", "unrelated-stuck", 1, 0, 0, 0, 1_000_000, 0),
        ],
    )
    database.executemany(
        'INSERT INTO "iris.task" VALUES (?, ?, ?, ?, ?)',
        [("1970-01-01 00:00:01", "cw-a", f"task-{index:02}", 21 - index, index) for index in range(21)]
        + [("1970-01-01 00:00:01", "cw-b", "task-other-cluster", 1_000, 1_000)],
    )
    database.executemany(
        'INSERT INTO "iris.worker" VALUES (?, ?, ?, ?, ?)',
        [("1970-01-01 00:00:01", "cw-a", f"worker-{index:02}", index, 21 - index) for index in range(21)]
        + [("1970-01-01 00:00:01", "cw-b", "worker-other-cluster", 1_000, 1_000)],
    )
    dataset = jobs_overview_dataset(("cw-a",), ("selected",), 0, 60_000, 15_000)
    _materialize_sources(database, dataset, "task_state", "tasks", "workers")

    assert [row["job"] for row in _result_rows(database, dataset.views["active_jobs"])] == ["selected"]
    assert _result_rows(database, dataset.views["stuck_jobs"]) == [{"stuck": 1}]
    assert {row["series"] for row in _result_rows(database, dataset.views["task_memory"])} == {
        f"task-{index:02}" for index in range(20)
    }
    assert {row["series"] for row in _result_rows(database, dataset.views["task_cpu"])} == {
        f"task-{index:02}" for index in range(1, 21)
    }
    assert {row["series"] for row in _result_rows(database, dataset.views["worker_cpu"])} == {
        f"worker-{index:02}" for index in range(1, 21)
    }
    assert {row["series"] for row in _result_rows(database, dataset.views["worker_memory"])} == {
        f"worker-{index:02}" for index in range(20)
    }


def test_runs_views_use_run_wide_cardinality_training_freshness_and_global_node_ownership() -> None:
    database = duckdb.connect()
    database.execute(
        """CREATE TABLE "levanter.metrics"(
               cluster VARCHAR, node_name VARCHAR, run_id VARCHAR, step BIGINT,
               process_index VARCHAR, name VARCHAR, value DOUBLE, timestamp_ms BIGINT)"""
    )
    database.execute(
        """CREATE TABLE "telemetry_v1.node_agent"(
               cluster VARCHAR, node_name VARCHAR, service VARCHAR, name VARCHAR,
               attributes_json VARCHAR, value DOUBLE, timestamp_ms BIGINT)"""
    )
    database.execute("CREATE MACRO json_get(document, key) AS json_extract_string(document, '$.' || key)")
    database.executemany(
        'INSERT INTO "levanter.metrics" VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
        [
            ("cw-a", "node-a", "selected", 1, "0", "train_loss", 3.0, 0),
            ("cw-a", "node-b", "selected", 2, "1", "train_loss", 2.0, 20_000),
            ("cw-a", "node-c", "selected", 2, "2", "eval_loss", 1.0, 90_000),
            ("cw-a", "node-a", "other", 1, "0", "train_loss", 4.0, 1_000),
            ("cw-a", "node-a", "other", 1, "1", "throughput_mfu", 0.5, 2_000),
            ("cw-a", "node-a", "other", 1, "2", "throughput_tokens_per_second", 10.0, 3_000),
        ],
    )
    database.executemany(
        'INSERT INTO "telemetry_v1.node_agent" VALUES (?, ?, ?, ?, ?, ?, ?)',
        [
            ("cw-a", "node-a", "iris-node-agent", "gpu_power_watts", json.dumps({"gpu_uuid": "GPU-0"}), 100, 0),
            ("cw-a", "node-a", "iris-node-agent", "gpu_power_watts", json.dumps({"gpu_uuid": "GPU-1"}), 200, 0),
        ],
    )
    dataset = runs_overview_dataset(("cw-a",), ("selected",), 0, 120_000, 15_000)
    _materialize_sources(database, dataset, "metrics", "power")

    active = _result_rows(database, dataset.views["active"])

    assert active[0]["nodes"] == 2
    assert active[0]["processes"] == 2
    assert active[0]["sample_age_seconds"] == 100.0
    assert _result_rows(database, dataset.views["power"]) == []


@pytest.fixture
def training_database():
    with duckdb.connect() as database:
        database.execute(
            """CREATE TABLE "levanter.metrics" (
                run_id VARCHAR, cluster VARCHAR, execution_uid VARCHAR, job_id VARCHAR,
                process_index BIGINT, name VARCHAR, value DOUBLE, step BIGINT,
                timestamp_ms BIGINT, seq BIGINT)"""
        )
        database.execute(
            """INSERT INTO "levanter.metrics" VALUES
                ('hero', 'cw-a', 'old', '/old/train', 0, 'phase', 1, 1, 10000, 1),
                ('hero', 'cw-a', 'new', '/new/train', 0, 'phase', 1, 2, 31000, 2),
                ('hero', 'cw-a', 'new', '/new/train', 0, 'phase', 0, 2, 31000, 3),
                ('hero', 'cw-a', 'new', '/new/train', 0, 'train_loss', 2, 2, 40000, 4),
                ('hero', 'cw-a', 'new', '/new/train', 1, 'train_loss', 4, 2, 40000, 5),
                ('other', 'cw-a', 'foreign', '/foreign/train', 0, 'train_loss', 100, 2, 40000, 6)"""
        )
        yield database


def test_training_charts_load_without_execution_sources(training_database):
    source, queries, _ = _source_and_queries(training_database)
    params = {"run": "hero", "from": 30000, "to": 60000, "bucket_ms": 15000}
    with TestClient(_app(source)) as client:
        loss = client.get("/finelog/marin/v1/training/overview", params={**params, "view": "loss"})
        status = client.get("/finelog/marin/v1/training/overview", params={**params, "view": "status"})
    assert loss.status_code == status.status_code == 200
    assert loss.json() == [{"section": "loss", "t": 30000, "series": "new", "train_loss": 3.0}]
    assert status.json()[0]["train_loss"] == 3.0
    # This store has no Iris tables; chart loading must not depend on them.
    assert len(queries) == 1


def test_training_attempt_history_shares_queries_across_panel_ranges(training_database):
    source, queries, _ = _source_and_queries(training_database)
    params = {"run": "hero", "from": 30000, "to": 60000, "bucket_ms": 15000}
    with TestClient(_app(source)) as client:
        attempt = client.get(
            "/finelog/marin/v1/training/overview",
            params={**params, "view": "execution_attempt"},
        )
        history = client.get(
            "/finelog/marin/v1/training/overview",
            params={**params, "from": 45000, "bucket_ms": 30000, "view": "attempts"},
        )
    assert attempt.json() == [
        {
            "section": "execution_attempt",
            "attempt_age_seconds": 29.0,
            "initialization_age_seconds": 29.0,
        }
    ]
    assert [row["job"] for row in history.json()] == ["/new/train", "/old/train"]
    assert len(queries) == 1


def test_training_source_cache_reuses_data_across_combined_and_panel_requests(training_database):
    training_database.execute("CREATE MACRO to_timestamp_millis(x) AS to_timestamp(x / 1000.0)")
    training_database.execute(
        """CREATE TABLE "iris.task_state" (cluster VARCHAR, root_job_id VARCHAR, ts TIMESTAMP,
            pending BIGINT, assigned BIGINT, building BIGINT, running BIGINT)"""
    )
    training_database.execute(
        """CREATE TABLE "iris.task_event" (cluster VARCHAR, task_id VARCHAR, reason VARCHAR, ts TIMESTAMP)"""
    )
    source, queries, _ = _source_and_queries(training_database)
    params = {"run": "hero", "from": 30000, "to": 60000, "bucket_ms": 15000}
    with TestClient(_app(source)) as client:
        combined = client.get("/finelog/marin/v1/training/overview", params=params)
        panel = client.get("/finelog/marin/v1/training/overview", params={**params, "view": "loss"})
    assert combined.status_code == panel.status_code == 200
    assert panel.json() == [row for row in combined.json() if row["section"] == "loss"]
    assert len(queries) == 4


def test_accelerator_home_views_share_live_windows_and_preserve_aggregations(monkeypatch) -> None:
    database = duckdb.connect()
    database.execute(
        """CREATE TABLE "telemetry_v1.node_agent"(
            cluster VARCHAR, node_name VARCHAR, service VARCHAR, name VARCHAR,
            attributes_json VARCHAR, timestamp_ms BIGINT, value DOUBLE)"""
    )
    database.execute("CREATE MACRO json_get(document, key) AS json_extract_string(document, '$.' || key)")
    database.executemany(
        'INSERT INTO "telemetry_v1.node_agent" VALUES (?, ?, ?, ?, ?, ?, ?)',
        [
            ("cw-a", "node-a", "iris-node-agent", metric, json.dumps({"gpu_uuid": gpu}), timestamp, value)
            for metric, gpu, timestamp, value in [
                ("gpu_power_watts", "GPU-0", 1_050_000, 100.0),
                ("gpu_power_watts", "GPU-0", 1_051_000, 300.0),
                ("gpu_power_watts", "GPU-1", 1_050_000, 400.0),
                ("gpu_utilization_percent", "GPU-0", 1_050_000, 20.0),
                ("gpu_utilization_percent", "GPU-0", 1_051_000, 40.0),
                ("gpu_utilization_percent", "GPU-1", 1_050_000, 90.0),
            ]
        ],
    )
    source, queries, _ = _source_and_queries(database)
    monkeypatch.setattr("server.time.time", lambda: 1200.1)
    with TestClient(_app(source)) as client:
        results = {}
        for index, view in enumerate(("power", "gpus", "power_series", "utilization_series")):
            response = client.get(
                "/finelog/marin/v1/accelerator/overview",
                params={
                    "clusters": "cw-a",
                    "from": 600_001 + index,
                    "to": 1_200_001 + index,
                    "bucket_ms": 30_000,
                    "view": view,
                },
            )
            assert response.status_code == 200, response.text
            results[view] = response.json()
    assert len(queries) == 2
    assert results["power"] == [{"section": "power", "value": 0.7}]
    assert results["gpus"] == [{"section": "gpus", "value": 2}]
    assert results["power_series"] == [{"section": "power_series", "t": 1_050_000, "series": "cw-a", "value": 0.6}]
    assert results["utilization_series"][0]["value"] == pytest.approx(50.0)

    # Historical boundaries remain exact, including a sample at the right edge.
    with TestClient(_app(source)) as client:
        for end, expected in ((1_051_000, 0.5), (1_051_001, 0.7)):
            response = client.get(
                "/finelog/marin/v1/accelerator/overview",
                params={"clusters": "cw-a", "from": 600_001, "to": end, "bucket_ms": 30_000, "view": "power"},
            )
            assert response.status_code == 200, response.text
            assert response.json() == [{"section": "power", "value": expected}]
    assert len(queries) == 4


def test_jobs_home_views_query_only_state_and_events() -> None:
    database = duckdb.connect()
    database.execute(
        """CREATE TABLE "iris.task_state"(
            ts TIMESTAMP, cluster VARCHAR, root_job_id VARCHAR,
            pending BIGINT, assigned BIGINT, building BIGINT, running BIGINT,
            oldest_pending_age_ms BIGINT, oldest_building_age_ms BIGINT)"""
    )
    database.execute(
        """CREATE TABLE "iris.task_event"(
            ts TIMESTAMP, cluster VARCHAR, task_id VARCHAR, attempt_id BIGINT,
            reason VARCHAR, source VARCHAR, message VARCHAR, count BIGINT, type VARCHAR)"""
    )
    database.execute("CREATE MACRO to_timestamp_millis(ms) AS TIMESTAMP '1970-01-01' + ms * INTERVAL 1 MILLISECOND")
    database.execute("CREATE MACRO date_bin(width, moment) AS time_bucket(width, moment)")
    database.execute(
        """INSERT INTO "iris.task_state" VALUES
        ('1970-01-01 00:00:01', 'cw-a', '', 2, 0, 1, 3, 0, 0),
        ('1970-01-01 00:00:01', 'cw-a', 'stuck-job', 1, 0, 0, 0, 1000000, 0)"""
    )
    database.execute(
        """INSERT INTO "iris.task_event" VALUES
        ('1970-01-01 00:00:01', 'cw-a', 'task', 0, 'Failed', 'worker', 'failure', 2, 'Warning')"""
    )
    source, queries, _ = _source_and_queries(database)
    params = {"clusters": "cw-a", "jobs": "__none__", "from": 0, "to": 60_000, "bucket_ms": 30_000}
    with TestClient(_app(source)) as client:
        results = {}
        for view in ("fleet_tasks", "stuck_jobs", "queue_depth", "warning_reasons"):
            response = client.get("/finelog/marin/v1/jobs/overview", params={**params, "view": view})
            assert response.status_code == 200, response.text
            results[view] = response.json()
    assert len(queries) == 2
    assert results["fleet_tasks"] == [{"section": "fleet_tasks", "running": 3, "building": 1, "pending": 2}]
    assert results["stuck_jobs"] == [{"section": "stuck_jobs", "stuck": 1}]
    assert results["queue_depth"][0]["value"] == 2
    assert results["warning_reasons"][0]["value"] == 2


def _create_iris_mirror(database: duckdb.DuckDBPyConnection) -> None:
    """The finelog SQL macros, and the controller mirror tables and usage samples the serving route reads."""
    install_finelog_dialect_macros(database)
    key = "cluster VARCHAR, job_id VARCHAR, submitted_at_ms BIGINT"
    database.execute(
        f"""CREATE TABLE "iris.controller_db__job_config"({key}, accelerator_type VARCHAR,
               accelerators_per_task BIGINT, ts TIMESTAMP, seq BIGINT)"""
    )
    database.execute(f'CREATE TABLE "iris.controller_db__jobs"({key}, num_tasks BIGINT, ts TIMESTAMP, seq BIGINT)')
    database.execute(
        f"""CREATE TABLE "iris.controller_db__task_attempts"({key}, task_id VARCHAR, attempt_id BIGINT,
               state VARCHAR, started_at TIMESTAMP, finished_at TIMESTAMP, ts TIMESTAMP, seq BIGINT)"""
    )
    database.execute('CREATE TABLE "iris.task"(cluster VARCHAR, task_id VARCHAR, attempt_id BIGINT, ts TIMESTAMP)')


def test_serving_overview_compares_serves_from_two_finelog_queries() -> None:
    database = duckdb.connect()
    database.execute(
        """CREATE TABLE "telemetry_v1.vllm"(
               service VARCHAR, job_id VARCHAR, execution_uid VARCHAR, name VARCHAR,
               attributes_json VARCHAR, timestamp_ms BIGINT, value DOUBLE)"""
    )
    _create_iris_mirror(database)
    minute = 60_000
    rows = []

    def sample(job, name, minute_index, value, **labels):
        rows.append(("vllm", job, "exec", name, json.dumps({"engine": "0", **labels}), minute_index * minute, value))

    # The busy serve restarts at minute 4: its counter falls from 300 to 50.
    for index, generated in enumerate((0, 100, 200, 300, 50, 150)):
        sample("/u/busy", "generation_tokens_total", index, float(generated))
        sample("/u/busy", "num_requests_running", index, 2.0 if index % 2 else 0.0)
        sample("/u/busy", "kv_cache_usage_perc", index, 0.5)
        sample("/u/idle", "generation_tokens_total", index, 7.0)
        sample("/u/idle", "num_requests_running", index, 0.0)
    for index, (stopped, aborted) in enumerate(((0, 0), (1, 0), (3, 1), (3, 1), (0, 0), (2, 0))):
        sample("/u/busy", "request_success_total", index, float(stopped), finished_reason="stop")
        sample("/u/busy", "request_success_total", index, float(aborted), finished_reason="abort")
    database.executemany('INSERT INTO "telemetry_v1.vllm" VALUES (?, ?, ?, ?, ?, ?, ?)', rows)

    def at(minute_index):
        return f"TIMESTAMP '1970-01-01 00:00:00' + INTERVAL ({minute_index * 60}) SECOND"

    # /u/busy reuses its job id: an earlier v4-64 submission (8 tasks x 4 chips) ran until
    # minute 2, then the current v4-32 one (4 tasks x 4 chips) started at minute 3.
    # The mirror wrote the current submission's config row twice; it must count once.
    # /u/idle has an earlier submission whose attempt a dead worker left running: it never
    # finished and writes no usage samples, so it holds nothing.
    database.execute(
        f"""INSERT INTO "iris.controller_db__job_config" VALUES
           ('marin', '/u/busy', 0, 'v4-64', 4, {at(0)}, 1),
           ('marin', '/u/busy', 150000, 'v4-32', 4, {at(0)}, 1),
           ('marin', '/u/busy', 150000, 'v4-32', 4, {at(1)}, 2),
           ('marin', '/u/idle', -60000, 'v4-32', 4, {at(-1)}, 1),
           ('marin', '/u/idle', 0, 'v4-32', 4, {at(0)}, 1)"""
    )
    database.execute(
        f"""INSERT INTO "iris.controller_db__jobs" VALUES
           ('marin', '/u/busy', 0, 8, {at(0)}, 1), ('marin', '/u/busy', 150000, 4, {at(0)}, 1),
           ('marin', '/u/busy', 150000, 4, {at(1)}, 2), ('marin', '/u/idle', -60000, 1, {at(-1)}, 1),
           ('marin', '/u/idle', 0, 4, {at(0)}, 1)"""
    )

    def attempt(job, submitted, task, state, started, finished, ts, seq=1):
        finished_sql = "NULL" if finished is None else at(finished)
        return (
            f"('marin', '{job}', {submitted}, '{job}/{task}', 0, '{state}', {at(started)}, {finished_sql}, "
            f"{at(ts)}, {seq})"
        )

    attempts = [attempt("/u/busy", 0, task, "TASK_STATE_SUCCEEDED", 0, 2, 2) for task in range(8)]
    attempts += [attempt("/u/busy", 150000, task, "TASK_STATE_RUNNING", 3, None, 3, 2) for task in range(4)]
    # A superseded state row for the same attempt must not count.
    attempts += [attempt("/u/busy", 150000, 0, "TASK_STATE_SUCCEEDED", 3, 4, 1)]
    attempts += [attempt("/u/idle", 0, task, "TASK_STATE_RUNNING", 0, None, 0) for task in range(4)]
    attempts += [attempt("/u/idle", -60000, 9, "TASK_STATE_RUNNING", -1, None, -1)]
    database.execute(f'INSERT INTO "iris.controller_db__task_attempts" VALUES {", ".join(attempts)}')
    # The running attempts still sample; the hub's own cluster writes an empty cluster.
    samples = [f"('', '/u/busy/{task}', 0, {at(5)})" for task in range(4)]
    samples += [f"('', '/u/idle/{task}', 0, {at(5)})" for task in range(4)]
    database.execute(f'INSERT INTO "iris.task" VALUES {", ".join(samples)}')
    source, queries, _ = _source_and_queries(database)
    # The first minute is lookback: it diffs the second sample but is not counted itself.
    params = {"jobs": "/u/busy,/u/idle", "from": minute, "to": 6 * minute, "bucket_ms": minute}
    views = serving_overview_dataset(("/u/busy", "/u/idle"), minute, 6 * minute, minute).views

    with TestClient(_app(source)) as client:
        results = {
            view: client.get("/finelog/marin/v1/serving/overview", params={**params, "view": view}).json()
            for view in views
        }

    assert len(queries) == 2
    busy, idle = results["summary"]
    assert busy["job"] == "/u/busy" and idle["job"] == "/u/idle"
    assert busy["accelerator_type"] == "v4-32" and busy["accelerators"] == 16
    # Held: 8 tasks x 4 chips for minutes 1-2, then 4 tasks x 4 chips for minutes 3-6.
    held_chip_hours = (32 * 1 + 16 * 3) / 60
    assert busy["held_hours"] == pytest.approx(held_chip_hours / 16)
    assert busy["observed_hours"] == pytest.approx(5 / 60)
    # 100 + 100 + 100 + 50 after the restart + 100.
    assert busy["generation_tokens"] == 450
    assert busy["generation_tokens_per_chip_hour"] == pytest.approx(450 / held_chip_hours)
    assert busy["finished_requests"] == 3 + 1 + 0 + 2
    assert busy["failed_requests"] == 1
    assert busy["busy_percent"] == pytest.approx(60.0)
    assert busy["kv_cache_peak_percent"] == pytest.approx(50.0)
    assert idle["generation_tokens"] == 0 and idle["busy_percent"] == 0
    # The orphaned attempt adds nothing: 4 tasks x 4 chips for minutes 1-6 over 16 chips.
    assert idle["held_hours"] == pytest.approx(5 / 60)
    generated = [row for row in results["generation_tokens_per_second"] if row["series"] == "/u/busy"]
    assert [row["value"] for row in generated] == pytest.approx([100 / 60, 100 / 60, 100 / 60, 50 / 60, 100 / 60])


def test_serving_coverage_counts_sequential_attempts_and_concurrent_engines_once_per_minute() -> None:
    database = duckdb.connect()
    database.execute(
        """CREATE TABLE "telemetry_v1.vllm"(
               service VARCHAR, job_id VARCHAR, execution_uid VARCHAR, name VARCHAR,
               attributes_json VARCHAR, timestamp_ms BIGINT, value DOUBLE)"""
    )
    _create_iris_mirror(database)
    minute = 60_000
    rows = []
    # One ten-minute bucket: attempt a scrapes minutes 0-4 with two concurrent
    # engines, then attempt b scrapes minutes 5-9 with one engine, a few seconds late.
    for index in range(10):
        execution, engines, offset = ("a", ("0", "1"), 0) if index < 5 else ("b", ("0",), 7_000)
        for engine in engines:
            rows.append(
                (
                    "vllm",
                    "/u/serve",
                    execution,
                    "num_requests_running",
                    json.dumps({"engine": engine}),
                    index * minute + offset,
                    0.0,
                )
            )
    database.executemany('INSERT INTO "telemetry_v1.vllm" VALUES (?, ?, ?, ?, ?, ?, ?)', rows)
    source, _, _ = _source_and_queries(database)
    params = {"jobs": "/u/serve", "from": 0, "to": 10 * minute, "bucket_ms": 10 * minute, "view": "summary"}

    with TestClient(_app(source)) as client:
        (summary,) = client.get("/finelog/marin/v1/serving/overview", params=params).json()

    assert summary["observed_hours"] == pytest.approx(10 / 60)


def test_serving_reads_a_standing_serve_submitted_weeks_before_the_range() -> None:
    database = duckdb.connect()
    database.execute(
        """CREATE TABLE "telemetry_v1.vllm"(
               service VARCHAR, job_id VARCHAR, execution_uid VARCHAR, name VARCHAR,
               attributes_json VARCHAR, timestamp_ms BIGINT, value DOUBLE)"""
    )
    _create_iris_mirror(database)
    minute = 60_000
    day = 24 * 60 * minute
    start, end = 30 * day, 30 * day + 10 * minute

    def at(ms):
        return f"TIMESTAMP '1970-01-01 00:00:00' + INTERVAL ({ms // 1000}) SECOND"

    # Submitted, and its only attempt row written, 20 days before the range; it still samples.
    submitted = start - 20 * day
    database.execute(
        f"""INSERT INTO "iris.controller_db__job_config" VALUES
            ('marin', '/u/old', {submitted}, 'v4-32', 4, {at(submitted)}, 1)"""
    )
    database.execute(
        f"""INSERT INTO "iris.controller_db__jobs" VALUES ('marin', '/u/old', {submitted}, 4, {at(submitted)}, 1)"""
    )
    attempts = [
        f"('marin', '/u/old', {submitted}, '/u/old/{task}', 0, 'TASK_STATE_RUNNING', {at(submitted)}, NULL, "
        f"{at(submitted)}, 1)"
        for task in range(4)
    ]
    database.execute(f'INSERT INTO "iris.controller_db__task_attempts" VALUES {", ".join(attempts)}')
    samples = [f"('', '/u/old/{task}', 0, {at(end - minute)})" for task in range(4)]
    database.execute(f'INSERT INTO "iris.task" VALUES {", ".join(samples)}')
    rows = [
        ("vllm", "/u/old", "exec", "num_requests_running", json.dumps({"engine": "0"}), start + i * minute, 0.0)
        for i in range(10)
    ]
    database.executemany('INSERT INTO "telemetry_v1.vllm" VALUES (?, ?, ?, ?, ?, ?, ?)', rows)
    source, _, _ = _source_and_queries(database)
    params = {"jobs": "/u/old", "from": start, "to": end, "bucket_ms": 10 * minute, "view": "summary"}

    with TestClient(_app(source)) as client:
        (summary,) = client.get("/finelog/marin/v1/serving/overview", params=params).json()

    assert summary["accelerators"] == 16
    assert summary["held_hours"] == pytest.approx(10 / 60)


def test_serving_job_picker_offers_no_more_jobs_than_the_endpoint_accepts() -> None:
    dashboard = stitch_all(ROOT / "dashboards", ROOT / "dashboards" / "panels")["serving.json"]
    (picker,) = [variable for variable in dashboard["templating"]["list"] if variable["name"] == "job"]
    (sql,) = [
        param["value"] for param in picker["query"]["infinityQuery"]["url_options"]["params"] if param["key"] == "sql"
    ]
    assert sql.endswith(f"LIMIT {SERVING_MAX_JOBS}")


def test_rl_runs_default_range_matches_the_recent_run_link_window():
    # Every entry path must use the window where large-run engine queries load.
    dashboard = json.loads((Path(__file__).resolve().parent.parent / "dashboards" / "rl_runs.json").read_text())
    assert dashboard["time"]["from"] == f"now-{RL_RECENT_RUN_LINK_WINDOW_MS // 3_600_000}h"
    dashboards_dir = Path(__file__).resolve().parent.parent / "dashboards"
    dashboards = stitch_all(dashboards_dir, dashboards_dir / "panels")
    for source in ("home.json", "runs.json"):
        (link,) = [link for link in dashboards[source]["links"] if link["url"] == "/d/marin-rl-runs"]
        assert not link["keepTime"]
