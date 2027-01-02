# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import duckdb
import pytest
from config import ClusterTarget
from conftest import bridge_config, dashboard_panels, install_finelog_dialect_macros, queried_namespace
from dashboard_stitch import stitch_all
from rl_observability import rl_gpu_dataset, rl_overview_dataset
from rl_producers import RL_PRODUCER_NAMESPACES, collect_producers, producers_query
from server import create_app
from starlette.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
DASHBOARDS = ROOT / "dashboards"

NOW = datetime(2026, 8, 20, 12, tzinfo=UTC)
WINDOW_START = NOW - timedelta(hours=1)
CLUSTER = "cw-rno2a"
RUN_ID = "snowball-e6-muonh-0"
ASYNC_RUN_ID = "snowball-e6-muonh-0-async"
UNSTAMPED_RUN_ID = "snowball-e5-unstamped-0"
_NOW_MS = round(NOW.timestamp() * 1000)
_WINDOW_START_MS = round(WINDOW_START.timestamp() * 1000)
JOB_ID = "/atqamar/snowball-e6-muonh-0-attempt-0"
NODES = ("gb200-node-0", "gb200-node-1")

_COLUMNS = (
    "cluster",
    "service",
    "run_id",
    "job_id",
    "execution_uid",
    "node_name",
    "process_index",
    "name",
    "value",
    "timestamp_ms",
    "seq",
    "resource_attributes_json",
    "attributes_json",
)


def _millis(moment: datetime) -> int:
    return int(moment.timestamp() * 1000)


def _row(
    *,
    service: str,
    name: str,
    value: float,
    moment: datetime,
    seq: int,
    run_id: str | None = None,
    job_id: str | None = None,
    node_name: str | None = None,
    execution_uid: str = "iris:/atqamar/snowball-e6-muonh-0-attempt-0/0:attempt:0",
    role: str = "",
    training_type: str | None = "sync",
    attributes: dict[str, str] | None = None,
) -> tuple:
    resource = {"role": role} if role else {}
    if training_type is not None:
        resource["training_type"] = training_type
    return (
        CLUSTER,
        service,
        run_id,
        job_id,
        execution_uid,
        node_name,
        # Production stamps no process_index: it is NULL on every row of a real capture, so the
        # counter windows have to separate replicas without it.
        None,
        name,
        value,
        _millis(moment),
        seq,
        json.dumps(resource),
        json.dumps(attributes or {}),
    )


def _run_rows() -> list[tuple]:
    """One RL run as the three producers actually record it."""
    rows = []
    for bucket in range(6):
        moment = WINDOW_START + timedelta(minutes=5 * bucket)
        # The trainer: run_id, job_id and the node it occupies.
        for node in NODES:
            rows.append(
                _row(
                    service="marinskyrl",
                    name="policy_step",
                    value=float(bucket),
                    moment=moment,
                    seq=bucket,
                    run_id=RUN_ID,
                    job_id=JOB_ID,
                    node_name=node,
                    role="trainer",
                )
            )
        for phase, seconds, outcome in (
            ("rollout_or_inference_wait", 44.0, "success"),
            ("train_step", 6.0, "success"),
            # A step that raised partway through. Its duration is a different quantity.
            ("train_step", 0.5, "failure"),
        ):
            rows.append(
                _row(
                    service="marinskyrl",
                    name="phase_duration_seconds",
                    value=seconds,
                    moment=moment,
                    seq=bucket,
                    run_id=RUN_ID,
                    job_id=JOB_ID,
                    node_name=NODES[0],
                    role="trainer",
                    attributes={"phase": phase, "clock_domain": "critical_path", "outcome": outcome},
                )
            )
        for work_kind, count in (("rollout", 64.0), ("sample", 512.0), ("generated_token", 131072.0)):
            rows.append(
                _row(
                    service="marinskyrl",
                    name="work_completed",
                    value=count,
                    moment=moment,
                    seq=bucket,
                    run_id=RUN_ID,
                    job_id=JOB_ID,
                    node_name=NODES[0],
                    role="trainer",
                    attributes={"work_kind": work_kind},
                )
            )
        # The Ray controller, forwarded under a different role. Forwarded snapshots always arrive
        # with kind "gauge"; source_temporality carries the real semantics.
        for node in NODES:
            for name, value in (
                ("ray_object_store_used_memory", 3.0e9),
                ("ray_object_store_available_memory", 1.0e9),
            ):
                rows.append(
                    _row(
                        service="marinskyrl",
                        name=name,
                        value=value,
                        moment=moment,
                        seq=bucket,
                        run_id=RUN_ID,
                        job_id=JOB_ID,
                        node_name=node,
                        role="controller",
                        attributes={"metric_source": "ray", "source_temporality": "current_snapshot"},
                    )
                )
            for state, value in (("Spilled", 2.0e9), ("Restored", 5.0e8)):
                rows.append(
                    _row(
                        service="marinskyrl",
                        name="ray_spill_manager_objects_bytes",
                        value=value,
                        moment=moment,
                        seq=bucket,
                        run_id=RUN_ID,
                        job_id=JOB_ID,
                        node_name=node,
                        role="controller",
                        attributes={
                            "metric_source": "ray",
                            "source_temporality": "current_snapshot",
                            "state": state,
                        },
                    )
                )
        # A cumulative counter from the same allowlist, which must never be averaged in.
        rows.append(
            _row(
                service="marinskyrl",
                name="ray_spill_manager_objects_bytes",
                value=9.9e12,
                moment=moment,
                seq=bucket,
                run_id=RUN_ID,
                job_id=JOB_ID,
                node_name=NODES[0],
                role="controller",
                attributes={
                    "metric_source": "ray",
                    "source_temporality": "cumulative_snapshot",
                    "state": "Spilled",
                },
            )
        )
        for node in NODES:
            for gpu in range(2):
                gauges = {
                    "gpu_utilization_percent": 71.0 + bucket,
                    "gpu_sm_active_ratio": 0.5 + gpu * 0.2,
                    "gpu_tensor_active_ratio": 0.2 + gpu * 0.2,
                    "gpu_memory_used_bytes": 40e9 + gpu * 20e9,
                    "gpu_nvlink_receive_bytes_per_second": 100,
                    "gpu_pcie_receive_bytes_per_second": 10,
                    "gpu_power_watts": 620 + gpu * 10,
                    "gpu_pcie_replay_errors": (10, 13, 1, 1, 2, 2)[bucket] if (node, gpu) == (NODES[0], 0) else 4,
                }
                for name, value in gauges.items():
                    rows.append(
                        _row(
                            service="iris-node-agent",
                            name=name,
                            value=value,
                            moment=moment,
                            seq=bucket,
                            node_name=node,
                            attributes={"gpu_uuid": f"GPU-{node}-{gpu}"},
                        )
                    )
        # Each engine actor publishes its own vLLM registry under `service='vllm'`, carrying the
        # run id it inherited from the task environment. The forwarder strips the `vllm:` prefix
        # and prometheus counters keep `_total`, so these are the names that land. The counters are
        # cumulative and the panels difference consecutive samples.
        for engine in ("0", "1"):
            for name, value in (
                ("generation_tokens_total", 1024.0 * (bucket + 1)),
                ("prompt_tokens_total", 256.0 * (bucket + 1)),
                ("num_requests_running", 48.0),
                ("num_requests_waiting", 12.0),
                ("kv_cache_usage_perc", 0.71),
                ("prefix_cache_hits_total", 42.0 * (bucket + 1)),
                ("prefix_cache_queries_total", 100.0 * (bucket + 1)),
                ("num_preemptions_total", 2.0 * (bucket + 1)),
            ):
                rows.append(
                    _row(
                        service="vllm",
                        name=name,
                        value=value,
                        moment=moment,
                        seq=bucket,
                        run_id=RUN_ID,
                        job_id=JOB_ID,
                        node_name=NODES[1],
                        role="inference",
                        attributes={"metric_source": "vllm", "engine": engine},
                    )
                )
            for stage in (
                "request_queue_time_seconds_sum",
                "request_queue_time_seconds_count",
                "request_decode_time_seconds_sum",
                "request_decode_time_seconds_count",
            ):
                rows.append(
                    _row(
                        service="vllm",
                        name=stage,
                        value=(3.5 if stage.endswith("_sum") else 1.0) * (bucket + 1),
                        moment=moment,
                        seq=bucket,
                        run_id=RUN_ID,
                        job_id=JOB_ID,
                        node_name=NODES[1],
                        role="inference",
                        attributes={"metric_source": "vllm", "engine": engine},
                    )
                )
            for reason, value in (
                ("length", 8.0 * (bucket + 1)),
                ("stop", 40.0 * (bucket + 1)),
                ("abort", 1.0 * (bucket + 1)),
            ):
                rows.append(
                    _row(
                        service="vllm",
                        name="request_success_total",
                        value=value,
                        moment=moment,
                        seq=bucket,
                        run_id=RUN_ID,
                        job_id=JOB_ID,
                        node_name=NODES[1],
                        role="inference",
                        attributes={"metric_source": "vllm", "engine": engine, "finished_reason": reason},
                    )
                )
    return rows


# `vllm` and `iris-node-agent` are declared routing rules; `marinskyrl` and `harbor` have none
# and fall through to `telemetry_v1.<service>`, so the trainer and engine panels read different
# tables.
_SEMANTIC_STREAM = {
    "vllm": "telemetry_v1.vllm",
    "iris-node-agent": "telemetry_v1.node_agent",
    "marinskyrl": "telemetry_v1.marinskyrl",
    "harbor": "telemetry_v1.harbor",
}

_SCHEMA = """(
    cluster VARCHAR,
    service VARCHAR,
    run_id VARCHAR,
    job_id VARCHAR,
    execution_uid VARCHAR,
    node_name VARCHAR,
    process_index VARCHAR,
    name VARCHAR,
    value DOUBLE,
    timestamp_ms BIGINT,
    seq BIGINT,
    resource_attributes_json VARCHAR,
    attributes_json VARCHAR
)"""


@pytest.fixture
def store() -> duckdb.DuckDBPyConnection:
    database = duckdb.connect()
    # One table per semantic stream, seeded by routing each row on its service as the server does.
    for stream in sorted(set(_SEMANTIC_STREAM.values())):
        database.execute(f'CREATE TABLE "{stream}"{_SCHEMA}')
    install_finelog_dialect_macros(database)
    placeholders = ", ".join("?" for _ in _COLUMNS)
    service_index = _COLUMNS.index("service")
    routed: dict[str, list] = {}
    for row in _run_rows():
        stream = _SEMANTIC_STREAM.get(row[service_index])
        assert stream is not None, f"no semantic stream for service {row[service_index]!r}"
        routed.setdefault(stream, []).append(row)
    for stream, stream_rows in routed.items():
        database.executemany(f'INSERT INTO "{stream}" VALUES ({placeholders})', stream_rows)
    return database


def _view_sql(view: str, endpoint: str) -> str:
    build = {"/v1/rl/overview": rl_overview_dataset, "/v1/rl/gpu": rl_gpu_dataset}[endpoint]
    dataset = build((CLUSTER,), RUN_ID, _WINDOW_START_MS, _NOW_MS, 5 * 60 * 1000)
    sources = ",\n".join(f"{source.name} AS ({source.sql})" for source in dataset.sources)
    return f"WITH {sources}\n{dataset.views[view]}"


@pytest.mark.parametrize("build", [rl_overview_dataset, rl_gpu_dataset])
def test_selected_rl_views_preserve_combined_results_with_uneven_device_samples(store, build):
    extra_samples = [
        _row(
            service="iris-node-agent",
            name="gpu_utilization_percent",
            value=0,
            moment=WINDOW_START + timedelta(seconds=sequence),
            seq=sequence,
            node_name=NODES[0],
            attributes={"gpu_uuid": f"GPU-{NODES[0]}-0"},
        )
        for sequence in (1, 2, 3)
    ]
    store.executemany(
        f'INSERT INTO "telemetry_v1.node_agent" VALUES ({", ".join("?" for _ in _COLUMNS)})', extra_samples
    )
    combined = build((CLUSTER,), RUN_ID, _WINDOW_START_MS, _NOW_MS, 300_000)
    for view in combined.views:
        selected = build((CLUSTER,), RUN_ID, _WINDOW_START_MS, _NOW_MS, 300_000, view)
        results = []
        for dataset in (combined, selected):
            sources = ",\n".join(f"{source.name} AS ({source.sql})" for source in dataset.sources)
            rows = store.execute(f"WITH {sources}\n{dataset.views[view]}").fetchall()
            results.append(sorted(rows, key=lambda row: tuple(str(value) for value in row[:2])))
        assert len(results[0]) == len(results[1]), view
        for expected, actual in zip(results[0], results[1], strict=True):
            assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12), view
        if view == "gpu_utilization":
            assert results[1][0] == (_WINDOW_START_MS, RUN_ID, 57.6875)


@pytest.mark.parametrize("view", ["critical_path", "straggler"])
def test_critical_path_sources_exclude_other_clocks_and_phases(store, view):
    irrelevant = [
        _row(
            service="marinskyrl",
            name="phase_duration_seconds",
            value=1000,
            moment=WINDOW_START,
            seq=100,
            run_id=RUN_ID,
            attributes={"phase": phase, "clock_domain": clock, "outcome": "success"},
        )
        for phase, clock in (("train_step", "inclusive_wall"), ("rollout_call", "critical_path"))
    ]
    store.executemany(f'INSERT INTO "telemetry_v1.marinskyrl" VALUES ({", ".join("?" for _ in _COLUMNS)})', irrelevant)
    selected = rl_overview_dataset((CLUSTER,), RUN_ID, _WINDOW_START_MS, _NOW_MS, 300_000, view)
    source_rows = store.execute(selected.sources[0].sql).fetch_arrow_table().to_pylist()
    assert {(row["clock_domain"], row["phase"]) for row in source_rows} == {
        ("critical_path", "rollout_or_inference_wait"),
        ("critical_path", "train_step"),
    }
    combined = rl_overview_dataset((CLUSTER,), RUN_ID, _WINDOW_START_MS, _NOW_MS, 300_000)
    results = []
    for dataset in (combined, selected):
        sources = ",\n".join(f"{source.name} AS ({source.sql})" for source in dataset.sources)
        rows = store.execute(f"WITH {sources}\n{dataset.views[view]}").fetchall()
        results.append(sorted(rows, key=lambda row: tuple(str(value) for value in row[:2])))
    assert results[0] == results[1]


def _panel_sql(title: str) -> str:
    (panel,) = [panel for panel in dashboard_panels(_dashboard()["panels"]) if panel.get("title") == title]
    (target,) = [target for target in panel["targets"] if target.get("url") in ("/v1/rl/overview", "/v1/rl/gpu")]
    (view,) = [param["value"] for param in target["url_options"]["params"] if param["key"] == "view"]
    return _view_sql(view, target["url"])


def _request_rows(store, path, params):
    def query_source(sql, *, max_rows):
        return store.execute(sql).fetch_arrow_table()

    source = SimpleNamespace(target=ClusterTarget("marin", "project", "zone", "fleet", "cluster"), query=query_source)
    app = create_app(bridge_config(), {"marin": source}, {}, None, None, None)
    with TestClient(app) as client:
        response = client.get(f"/finelog/marin{path}", params=params)
        assert response.status_code == 200, response.text
        return response.json()


def _picker_params(query: dict, values: dict[str, str]) -> dict[str, str]:
    """Substitute the dashboard's Grafana variable tokens in a picker's infinity query."""
    params = {param["key"]: param["value"] for param in query["url_options"]["params"]}
    for key, value in params.items():
        for token, replacement in values.items():
            value = value.replace(token, replacement)
        params[key] = value
    return params


def _overview_rows(store, view, endpoint="/v1/rl/overview"):
    return _request_rows(
        store,
        endpoint,
        {
            "clusters": CLUSTER,
            "run": RUN_ID,
            "from": _WINDOW_START_MS,
            "to": _NOW_MS,
            "bucket_ms": 300000,
            "view": view,
        },
    )


def test_the_trainer_panels_render_for_that_run(store) -> None:
    # A failed step ran 0.5s before raising; a successful one takes 6s. Blending them would
    # report 3.25s, which describes neither.
    phases = store.execute(_panel_sql("Rollout wait vs train step (critical path)")).fetchall()
    by_series = {row[1]: row[2] for row in phases}
    assert by_series["rollout_or_inference_wait · success"] == pytest.approx(44.0)
    assert by_series["train_step · success"] == pytest.approx(6.0)
    assert by_series["train_step · failure"] == pytest.approx(0.5)

    # Occupancy is a ratio, so two nodes reporting 3 GB used of 4 GB still reads 0.75 rather
    # than doubling. 6e9 used over 8e9 total.
    occupancy = store.execute(_panel_sql("Ray object store occupancy")).fetchall()
    assert [row[1] for row in occupancy] == [pytest.approx(0.75)] * 6


def test_ray_scrape_coverage_includes_unreachable_sources(store) -> None:
    rows = [
        _row(
            service="marinskyrl",
            name="prometheus_source_available",
            value=value,
            moment=WINDOW_START + timedelta(minutes=minute),
            seq=i,
            run_id=RUN_ID,
            job_id=JOB_ID,
            execution_uid=f"collector-{i}",
            attributes={"metric_source": source, "source_temporality": "current_snapshot"},
        )
        for i, (source, value, minute) in enumerate([("ray", 1, 0), ("ray", 0, 0), ("other", 1, 0), ("ray", 0, 35)])
    ]
    store.executemany(f'INSERT INTO "telemetry_v1.marinskyrl" VALUES ({", ".join("?" for _ in _COLUMNS)})', rows)
    points = _overview_rows(store, "ray_object_store")
    assert points[0]["object_store_used_fraction"] == pytest.approx(0.75)
    assert points[0]["ray_scrape_success_fraction"] == pytest.approx(0.5)
    assert points[1]["ray_scrape_success_fraction"] is None
    assert points[-1]["ray_scrape_success_fraction"] == 0
    assert points[-1]["object_store_used_fraction"] is None


def test_percentile_panels_compute_over_all_executions_in_each_bucket(store) -> None:
    store.execute(
        "DELETE FROM \"telemetry_v1.marinskyrl\" WHERE name='phase_duration_seconds' "
        "AND json_get(attributes_json, 'phase')='rollout_or_inference_wait'"
    )
    rows = []
    for seq, (minutes, execution, value) in enumerate(
        [
            (0, "attempt-a", 0),
            (5, "attempt-a", 100),
            (10, "attempt-b", 10),
            (15, "attempt-b", 10),
            (20, "attempt-b", 10),
            (25, "attempt-b", 10),
            (29, "attempt-b", 10),
            (35, "attempt-a", 20),
            (40, "attempt-b", 40),
        ]
    ):
        rows.append(
            _row(
                service="marinskyrl",
                name="phase_duration_seconds",
                value=value,
                moment=WINDOW_START + timedelta(minutes=minutes),
                seq=seq,
                run_id=RUN_ID,
                execution_uid=execution,
                attributes={"phase": "rollout_or_inference_wait", "clock_domain": "critical_path", "outcome": "success"},
            )
        )
    store.executemany(f'INSERT INTO "telemetry_v1.marinskyrl" VALUES ({", ".join("?" for _ in _COLUMNS)})', rows)
    assert _overview_rows(store, "straggler") == [
        {"section": "straggler", "t": _WINDOW_START_MS, "series": "p99 / p50", "value": pytest.approx(94.6 / 10)},
        {
            "section": "straggler",
            "t": _WINDOW_START_MS + 1800000,
            "series": "p99 / p50",
            "value": pytest.approx(39.8 / 30),
        },
    ]


@pytest.mark.parametrize("contended", [False, True])
def test_the_node_agent_joins_through_node_name_without_a_run_id(store, contended) -> None:
    distractors = [
        _row(
            service="iris-node-agent",
            name=name,
            value=value,
            moment=moment,
            seq=0,
            node_name=node,
            attributes={"gpu_uuid": gpu},
        )
        for node, gpu, moment, name, value in [
            (NODES[0], f"GPU-{NODES[0]}-0", WINDOW_START - timedelta(seconds=1), "gpu_pcie_replay_errors", 10000),
            ("other-node", "other-gpu", WINDOW_START, "gpu_sm_active_ratio", 1000),
            ("other-node", "other-gpu", WINDOW_START, "gpu_pcie_replay_errors", 1000),
        ]
    ]
    store.executemany(f'INSERT INTO "telemetry_v1.node_agent" VALUES ({", ".join("?" for _ in _COLUMNS)})', distractors)
    if contended:
        competing = [
            _row(
                service="marinskyrl",
                name="process_cpu_percent",
                value=1,
                moment=WINDOW_START + timedelta(minutes=5 * bucket),
                seq=seq,
                run_id="another-run",
                node_name=NODES[0],
            )
            for bucket in (1, 2)
            for seq in range(100)
        ]
        store.executemany(
            f'INSERT INTO "telemetry_v1.marinskyrl" VALUES ({", ".join("?" for _ in _COLUMNS)})', competing
        )
    times = [_WINDOW_START_MS + bucket * 300000 for bucket in range(6)]
    expected = {
        "gpu_utilization": [{"t": t, "series": RUN_ID, "value": 71 + bucket} for bucket, t in enumerate(times)],
        "sm_activity": [
            {"t": t, "series": series, "value": pytest.approx(value)}
            for t in times
            for series, value in (("SM active", 60), ("tensor pipe active", 30))
        ],
        "gpu_memory": [{"t": t, "mean_used_bytes": 50e9, "peak_used_bytes": 60e9} for t in times],
        "fabric_receive": [
            {"t": t, "series": series, "value": value}
            for bucket, t in enumerate(times)
            for series, value in (
                ("NVLink receive", 200 if contended and bucket in (1, 2) else 400),
                ("PCIe receive", 20 if contended and bucket in (1, 2) else 40),
            )
        ],
        "pcie_faults": [
            {
                "node": NODES[0],
                "gpu": f"GPU-{NODES[0]}-0",
                "peak_power_watts": 620,
                "pcie_replay_increase": 1 if contended else 5,
            }
        ],
    }
    params = {"clusters": CLUSTER, "run": RUN_ID, "from": _WINDOW_START_MS, "to": _NOW_MS, "bucket_ms": 300000}
    panels = [
        panel
        for panel in dashboard_panels(_dashboard()["panels"])
        if any(target["url"] == "/v1/rl/gpu" for target in panel.get("targets", []))
    ]
    for view, wanted in expected.items():
        for row in wanted:
            row["section"] = view

    def query(sql, *, max_rows):
        return store.execute(sql).fetch_arrow_table()

    source = SimpleNamespace(target=ClusterTarget("marin", "project", "zone", "fleet", "cluster"), query=query)
    app = create_app(bridge_config(), {"marin": source}, {}, None, None, None)
    with TestClient(app) as client:
        for end in (_NOW_MS, _WINDOW_START_MS + 7 * 60 * 60 * 1000):
            for panel in panels:
                (target,) = panel["targets"]
                target_params = {
                    param["key"]: str(params[param["key"]]) if param["key"] in params else param["value"]
                    for param in target["url_options"]["params"]
                }
                target_params["to"] = str(end)
                response = client.get(f"/finelog/marin{target['url']}", params=target_params)
                assert response.status_code == 200, response.text
                wanted = expected[target_params["view"]]
                assert sorted(response.json(), key=lambda row: (row.get("t", 0), row.get("series", ""))) == sorted(
                    wanted, key=lambda row: (row.get("t", 0), row.get("series", ""))
                )

    overview = _request_rows(store, "/v1/rl/overview", params)
    assert overview
    store.execute('UPDATE "telemetry_v1.marinskyrl" SET node_name = NULL')
    for view in expected:
        assert _overview_rows(store, view, "/v1/rl/gpu") == []
    store.execute('DROP TABLE "telemetry_v1.node_agent"')
    app = create_app(bridge_config(), {"marin": source}, {}, None, None, None)
    message = "Zoom to 7h or less for GPU detail."
    capped = {
        view: {
            "section": view,
            "status": "range_limit",
            "message": message,
            **(
                {"t": _WINDOW_START_MS, "mean_used_bytes": None, "peak_used_bytes": None}
                if view == "gpu_memory"
                else (
                    {"node": message, "gpu": None, "peak_power_watts": None, "pcie_replay_increase": None}
                    if view == "pcie_faults"
                    else {"t": _WINDOW_START_MS, "series": message, "value": None}
                )
            ),
        }
        for view in expected
    }
    with TestClient(app, raise_server_exceptions=False) as client:
        failed = client.get("/finelog/marin/v1/rl/gpu", params=params)
        assert failed.status_code == 500
        healthy = client.get("/finelog/marin/v1/rl/overview", params=params)
        assert healthy.status_code == 200, healthy.text
        assert sorted(healthy.json(), key=lambda row: json.dumps(row, sort_keys=True)) == sorted(
            overview, key=lambda row: json.dumps(row, sort_keys=True)
        )
        for end in (_WINDOW_START_MS + 7 * 60 * 60 * 1000 + 1, _WINDOW_START_MS + 7 * 24 * 60 * 60 * 1000):
            for panel in panels:
                (target,) = panel["targets"]
                view = next(param["value"] for param in target["url_options"]["params"] if param["key"] == "view")
                response = client.get(f"/finelog/marin{target['url']}", params={**params, "to": end, "view": view})
                assert response.status_code == 200, response.text
                assert response.json() == [capped[view]]


def test_the_engine_panels_select_by_metric_name_alone(store) -> None:
    # No other MarinSkyRL producer emits these names, so the name identifies the engine path.
    throughput = store.execute(_panel_sql("vLLM token throughput")).fetchall()
    # A rate over a CUMULATIVE counter: the panel takes the delta between consecutive samples,
    # so a fixture growing by 1024 per bucket per engine yields a constant rate -- and the first
    # bucket has no predecessor to difference against, so it drops out.
    rates = [round(row[1], 4) for row in throughput]
    assert rates == [round(2 * 1024.0 / 300.0, 4)] * len(rates)
    assert len(rates) == 5

    queue = store.execute(_panel_sql("vLLM queue and KV-cache usage")).fetchall()
    assert [(row[1], row[2]) for row in queue] == [(48.0, 12.0)] * 6

    latency = store.execute(_panel_sql("vLLM request latency (mean by stage)")).fetchall()
    # Prometheus histograms arrive as `_sum` and `_count`, so the panel reports a mean per stage.
    # A p90 would need bucket interpolation.
    assert {row[1] for row in latency} == {
        "request_queue_time_seconds",
        "request_decode_time_seconds",
    }


def _census(database, present: frozenset[str]) -> list[dict[str, object]]:
    """Run the census the way the route does: one query per namespace the deployment holds."""

    def query(sql: str) -> list[dict[str, object]]:
        assert queried_namespace(sql) in present, f"queried {queried_namespace(sql)}, which is absent"
        columns = [description[0] for description in database.execute(sql).description]
        return [dict(zip(columns, row, strict=True)) for row in database.execute(sql).fetchall()]

    return collect_producers(query, present, RUN_ID, (CLUSTER,), _WINDOW_START_MS, _NOW_MS)


def test_the_producer_census_separates_the_engine_series_from_the_trainer(store) -> None:
    # Each engine actor publishes its own registry under `service='vllm'`, so the census spans
    # both streams.
    rows = _census(store, frozenset(RL_PRODUCER_NAMESPACES))

    assert {(row["producer"], row["role"]) for row in rows} >= {("marinskyrl", "trainer"), ("vllm", "inference")}


def test_the_census_still_answers_on_a_deployment_that_has_no_harbor_namespace(store) -> None:
    """A deployment without every RL namespace is the normal case, so the census leaves it out."""
    rows = _census(store, frozenset({"telemetry_v1.marinskyrl", "telemetry_v1.vllm"}))

    assert {row["producer"] for row in rows} == {"marinskyrl", "vllm"}


def test_the_census_is_empty_rather_than_broken_on_a_deployment_holding_none_of_them() -> None:
    assert _census(duckdb.connect(), frozenset()) == []


def test_the_census_quotes_a_run_id_carrying_an_apostrophe() -> None:
    database = duckdb.connect()
    database.execute(f'CREATE TABLE "telemetry_v1.marinskyrl"{_SCHEMA}')
    database.execute("CREATE MACRO json_get(document, key) AS json_extract_string(document, '$.' || key)")
    run_index, service_index = _COLUMNS.index("run_id"), _COLUMNS.index("service")
    row = next(row for row in _run_rows() if row[service_index] == "marinskyrl")
    placeholders = ", ".join("?" for _ in _COLUMNS)
    database.execute(
        f'INSERT INTO "telemetry_v1.marinskyrl" VALUES ({placeholders})',
        (*row[:run_index], "run's-id", *row[run_index + 1 :]),
    )

    sql = producers_query("telemetry_v1.marinskyrl", "run's-id", (CLUSTER,), _WINDOW_START_MS, _NOW_MS)

    assert len(database.execute(sql).fetchall()) == 1


def test_every_timeseries_panel_declares_the_columns_its_projection_returns(store) -> None:
    """A panel is read through its declared columns, so executing its SQL cannot see a mistake there."""
    dashboard = stitch_all(DASHBOARDS, DASHBOARDS / "panels")["rl_runs.json"]

    for panel in dashboard_panels(dashboard["panels"]):
        if panel.get("type") != "timeseries":
            continue
        for target in panel["targets"]:
            if target["url"] not in ("/v1/rl/overview", "/v1/rl/gpu"):
                continue
            declared = {column["selector"]: column["type"] for column in target["columns"]}
            store.execute(_panel_sql(panel["title"]))
            selected = {column[0] for column in store.description}

            assert (
                set(declared) == selected
            ), f"{panel['title']}: declares {sorted(declared)}, SQL returns {sorted(selected)}"
            assert "number" in declared.values(), f"{panel['title']}: no numeric column to plot"


def test_every_panel_has_a_distinct_title_id_and_slot() -> None:
    # A duplicated panel renders twice and shares an id, and a test that looks panels up by
    # title cannot see it: the lookup keeps one and the dashboard keeps both.
    dashboard = stitch_all(DASHBOARDS, DASHBOARDS / "panels")["rl_runs.json"]
    panels = list(dashboard_panels(dashboard["panels"]))

    titles = [panel["title"] for panel in panels]
    assert len(titles) == len(set(titles)), titles
    ids = [panel["id"] for panel in panels]
    assert len(ids) == len(set(ids)), ids
    for group in (dashboard["panels"], *(panel["panels"] for panel in panels if panel.get("panels"))):
        slots = [(panel["gridPos"]["x"], panel["gridPos"]["y"]) for panel in group]
        assert len(slots) == len(set(slots)), slots


def test_ray_panels_exclude_cumulative_snapshots_and_never_mix_states(store) -> None:
    # A forwarded snapshot's `kind` column is always "gauge"; source_temporality carries the real
    # semantics. The Ray allowlist includes cumulative counters, and averaging one in is silently
    # wrong. The spill states are distinct quantities and stay distinct series.
    rows = store.execute(_panel_sql("Ray spill bytes")).fetchall()

    by_state = {row[1]: row[2] for row in rows}
    assert by_state == {"Spilled": pytest.approx(2.0e9), "Restored": pytest.approx(5.0e8)}


def test_engine_rates_keep_two_actors_that_both_report_engine_zero_apart(store) -> None:
    # `engine` indexes engines within the registry that published them, so its scope depends on how
    # they were registered and two rows can carry the same index from different processes. The
    # window keys on the resource; GREATEST(delta, 0) would hide half of a cross-resource
    # subtraction as zero.
    for bucket in range(6):
        store.execute(
            f'INSERT INTO "telemetry_v1.vllm" VALUES ({", ".join("?" for _ in _COLUMNS)})',
            list(
                _row(
                    service="vllm",
                    name="generation_tokens_total",
                    value=50_000.0 + 1024.0 * (bucket + 1),
                    moment=WINDOW_START + timedelta(minutes=5 * bucket),
                    seq=bucket,
                    run_id=RUN_ID,
                    node_name=NODES[0],
                    role="inference",
                    attributes={"engine": "0"},
                )
            ),
        )

    throughput = store.execute(_panel_sql("vLLM token throughput")).fetchall()
    rates = [round(row[1], 4) for row in throughput]

    assert rates == [round(3 * 1024.0 / 300.0, 4)] * len(rates)
    assert len(rates) == 5


def test_engine_panels_read_the_embedded_stream_as_well_as_the_standalone_one(store) -> None:
    # An engine embedded in the trainer publishes through the trainer's exporter, so its rows land
    # under service='marinskyrl' with metric_source='vllm'. Reading only telemetry_v1.vllm would
    # leave every engine panel blank on such a run.
    for bucket in range(6):
        store.execute(
            f'INSERT INTO "telemetry_v1.marinskyrl" VALUES ({", ".join("?" for _ in _COLUMNS)})',
            list(
                _row(
                    service="marinskyrl",
                    name="generation_tokens_total",
                    value=1024.0 * (bucket + 1),
                    moment=WINDOW_START + timedelta(minutes=5 * bucket),
                    seq=bucket,
                    run_id=RUN_ID,
                    node_name=NODES[0],
                    role="trainer",
                    attributes={"engine": "GPU-abc", "metric_source": "vllm"},
                )
            ),
        )

    rates = [round(row[1], 4) for row in store.execute(_panel_sql("vLLM token throughput")).fetchall()]

    assert rates == [round(3 * 1024.0 / 300.0, 4)] * len(rates)
    assert len(rates) == 5


def _dashboard() -> dict:
    return stitch_all(DASHBOARDS, DASHBOARDS / "panels")["rl_runs.json"]


def test_every_labelled_series_panel_names_the_series_without_its_column() -> None:
    for panel in dashboard_panels(_dashboard()["panels"]):
        if panel.get("type") != "timeseries":
            continue
        if "series" not in {column["selector"] for target in panel.get("targets", []) for column in target["columns"]}:
            continue
        assert panel["fieldConfig"]["defaults"].get("displayName") == "${__field.labels.series}", panel["title"]


def _recent_runs_panel() -> dict:
    home = stitch_all(DASHBOARDS, DASHBOARDS / "panels")["home.json"]
    (panel,) = [p for p in home["panels"] if p.get("title") == "Recent RL runs"]
    return panel


@pytest.mark.parametrize("home_minutes", [60, 7 * 24 * 60])
def test_a_listed_run_opens_the_dashboard_whose_picker_offers_it(store, home_minutes) -> None:
    home_end_ms = _WINDOW_START_MS + home_minutes * 60000
    rows = []
    for run, kind, minutes, step, name in [
        (ASYNC_RUN_ID, "async", 0, 0, "policy_step"),
        (ASYNC_RUN_ID, "async", 5, 1, "policy_step"),
        (UNSTAMPED_RUN_ID, None, 0, 0, "policy_step"),
        (UNSTAMPED_RUN_ID, "async", -1, 0, "lifecycle"),
        ("mixed-run", None, 0, 0, "policy_step"),
        ("mixed-run", "async", 1, 0, "lifecycle"),
        ("early-stamp-run", "async", 1, 0, "lifecycle"),
        ("early-stamp-run", None, 5, 0, "policy_step"),
        ("end-boundary-run", None, 0, 0, "lifecycle"),
        ("end-boundary-run", None, home_minutes - 0.5, 0, "policy_step"),
        ("end-boundary-run", "async", home_minutes, 0, "lifecycle"),
        (ASYNC_RUN_ID, None, 2, 0, "rollout_call"),
    ]:
        rows.append(
            _row(
                service="marinskyrl",
                name=name,
                value=step,
                moment=WINDOW_START + timedelta(minutes=minutes),
                seq=minutes,
                run_id=run,
                job_id=JOB_ID,
                node_name=NODES[0],
                role="trainer",
                training_type=kind,
            )
        )
    if home_minutes > 120:
        # A long run must open over its last hour to stay within the engine query deadline.
        rows.extend(
            _row(
                service="marinskyrl",
                name=name,
                value=step,
                moment=WINDOW_START + timedelta(minutes=minutes),
                seq=minutes,
                run_id="long-run",
                job_id=JOB_ID,
                node_name=NODES[0],
                role="trainer",
                training_type=kind,
            )
            for kind, minutes, step, name in [
                ("sync", home_minutes - 180, 0, "lifecycle"),
                (None, home_minutes - 0.5, 2, "policy_step"),
            ]
        )
    store.executemany(f'INSERT INTO "telemetry_v1.marinskyrl" VALUES ({", ".join("?" for _ in _COLUMNS)})', rows)
    expected = [
        {
            "section": "recent",
            "run": run,
            "cluster": CLUSTER,
            "step": step,
            "attempts": 1,
            "window_from_ms": _WINDOW_START_MS + first * 60000,
            "window_to_ms": _WINDOW_START_MS + last * 60000,
            "last seen": _WINDOW_START_MS + minutes * 60000,
            "type": kind,
        }
        for run, step, minutes, first, last, kind in [
            (RUN_ID, 5, 25, 0, 26, "sync"),
            (ASYNC_RUN_ID, 1, 5, 0, 6, "async"),
            (UNSTAMPED_RUN_ID, 0, 0, 0, 1, "sync"),
            ("mixed-run", 0, 0, 0, 2, "async"),
            ("early-stamp-run", 0, 5, 0, 6, "async"),
            ("end-boundary-run", 0, home_minutes - 0.5, max(0, home_minutes - 60), home_minutes, "sync"),
        ] + (
            [("long-run", 2, home_minutes - 0.5, home_minutes - 60, home_minutes, "sync")] if home_minutes > 120 else []
        )
    ]
    actual = _request_rows(store, "/v1/rl/recent", {"from": _WINDOW_START_MS, "to": home_end_ms, "view": "recent"})
    assert sorted(actual, key=lambda row: row["run"]) == sorted(expected, key=lambda row: row["run"])
    (links,) = [
        prop["value"]
        for override in _recent_runs_panel()["fieldConfig"]["overrides"]
        if override["matcher"]["options"] == "run"
        for prop in override["properties"]
        if prop["id"] == "links"
    ]
    template = links[0]["url"]
    run_variable = next(v for v in _dashboard()["templating"]["list"] if v["name"] == "run")
    query = run_variable["query"]["infinityQuery"]
    linked_options = {
        RUN_ID: [RUN_ID, UNSTAMPED_RUN_ID, "end-boundary-run"],
        ASYNC_RUN_ID: [ASYNC_RUN_ID, "early-stamp-run", "mixed-run"],
        UNSTAMPED_RUN_ID: [RUN_ID, UNSTAMPED_RUN_ID, "end-boundary-run", "mixed-run"],
        "mixed-run": [ASYNC_RUN_ID, "early-stamp-run", "mixed-run"],
        "early-stamp-run": [ASYNC_RUN_ID, "early-stamp-run", "mixed-run"],
        "end-boundary-run": [RUN_ID, UNSTAMPED_RUN_ID, "end-boundary-run"],
    }
    if home_minutes > 120:
        # The opened picker must offer the linked run within the clamped window.
        linked_options["end-boundary-run"] = ["end-boundary-run", "long-run"]
        linked_options["long-run"] = ["end-boundary-run", "long-run"]
    for row in actual:
        concrete = re.sub(r"\$\{__data.fields.([^}]+)\}", lambda match, row=row: str(row[match[1]]), template)
        url = urlparse(concrete)
        assert url.path == "/d/marin-rl-runs"
        assert parse_qs(url.query) == {
            "var-training_type": [row["type"]],
            "var-run": [row["run"]],
            "var-cluster": [CLUSTER],
            "from": [str(row["window_from_ms"])],
            "to": [str(row["window_to_ms"])],
        }
        linked = parse_qs(url.query)
        params = _picker_params(
            query,
            {
                "${cluster:sqlstring}": f"'{linked['var-cluster'][0]}'",
                "${training_type:sqlstring}": f"'{linked['var-training_type'][0]}'",
                "${__from}": linked["from"][0],
                "${__to}": linked["to"][0],
            },
        )
        offered = _request_rows(store, query["url"], params)
        assert sorted(offered, key=lambda item: item["value"]) == [
            {"value": run} for run in sorted(linked_options[row["run"]])
        ]
        if row["run"] == "end-boundary-run":
            assert (
                _request_rows(
                    store,
                    "/v1/rl/overview",
                    {
                        "clusters": CLUSTER,
                        "run": linked["var-run"][0],
                        "from": linked["from"][0],
                        "to": linked["to"][0],
                        "bucket_ms": 60000,
                        "view": "critical_path",
                    },
                )
                == []
            )
    for kind, wanted in (
        (
            "sync",
            [RUN_ID, UNSTAMPED_RUN_ID, "end-boundary-run"] + (["long-run"] if home_minutes > 120 else []),
        ),
        ("async", [ASYNC_RUN_ID, "early-stamp-run", "mixed-run"]),
    ):
        params = _picker_params(
            query,
            {
                "${cluster:sqlstring}": f"'{CLUSTER}'",
                "${training_type:sqlstring}": f"'{kind}'",
                "${__from}": str(_WINDOW_START_MS),
                "${__to}": str(home_end_ms),
            },
        )
        offered = _request_rows(store, query["url"], params)
        assert sorted(offered, key=lambda row: row["value"]) == [{"value": run} for run in sorted(wanted)]


@pytest.mark.parametrize(
    ("values", "growth"),
    [
        ((1000.0, 1010.0, 0.0, 10.0), 20),
        ((0.0, 100.0, 0.0, 200.0), 300),
        ((100.0, 200.0, 0.0, 300.0), 400),
        ((10.0, 100.0, 20.0, 30.0), 100),
        ((0.0, 100.0, 0.0, 50.0, 0.0, 200.0), 350),
    ],
)
def test_engine_growth_counts_resets_inside_its_bucket(store, values, growth) -> None:
    store.execute('DELETE FROM "telemetry_v1.vllm"')
    store.execute('DELETE FROM "telemetry_v1.marinskyrl"')
    store.executemany(
        f'INSERT INTO "telemetry_v1.vllm" VALUES ({", ".join("?" for _ in _COLUMNS)})',
        [
            _row(
                service="vllm",
                name="generation_tokens_total",
                value=value,
                moment=WINDOW_START + timedelta(seconds=10 * index),
                seq=index,
                run_id=RUN_ID,
                node_name=NODES[0],
                role="inference",
                attributes={"metric_source": "vllm", "engine": "0"},
            )
            for index, value in enumerate(values)
        ],
    )

    (row,) = _overview_rows(store, "engine_tokens")

    assert row["t"] == _WINDOW_START_MS
    assert row["generation"] == pytest.approx(growth / 300)


def test_engine_rates_keep_identical_series_in_different_clusters_apart(store) -> None:
    store.execute('DELETE FROM "telemetry_v1.vllm"')
    store.execute('DELETE FROM "telemetry_v1.marinskyrl"')
    rows = []
    for cluster in (CLUSTER, "other-cluster"):
        for index, value in enumerate((0.0, 100.0)):
            row = _row(
                service="vllm",
                name="generation_tokens_total",
                value=value,
                moment=WINDOW_START + timedelta(seconds=10 * index),
                seq=index,
                run_id=RUN_ID,
                node_name=NODES[0],
                role="inference",
                attributes={"engine": "0"},
            )
            rows.append((cluster, *row[1:]))
    store.executemany(f'INSERT INTO "telemetry_v1.vllm" VALUES ({", ".join("?" for _ in _COLUMNS)})', rows)
    (row,) = _request_rows(
        store,
        "/v1/rl/overview",
        {
            "clusters": f"{CLUSTER},other-cluster",
            "run": RUN_ID,
            "from": _WINDOW_START_MS,
            "to": _NOW_MS,
            "bucket_ms": 300000,
            "view": "engine_tokens",
        },
    )
    assert row["generation"] == pytest.approx(200 / 300)


def test_engine_rates_keep_two_actors_that_differ_only_by_resource(store) -> None:
    store.execute('DELETE FROM "telemetry_v1.vllm"')
    store.execute('DELETE FROM "telemetry_v1.marinskyrl"')
    store.executemany(
        f'INSERT INTO "telemetry_v1.vllm" VALUES ({", ".join("?" for _ in _COLUMNS)})',
        [
            (
                CLUSTER,
                "vllm",
                RUN_ID,
                None,
                "iris:two-actors",
                NODES[0],
                None,
                "generation_tokens_total",
                base + 1024.0 * (bucket + 1),
                _millis(WINDOW_START + timedelta(minutes=5 * bucket)),
                bucket,
                json.dumps({"role": "inference", "training_type": "sync", "actor_uid": actor}),
                json.dumps({"metric_source": "vllm", "engine": "0"}),
            )
            for actor, base in (("a", 0.0), ("b", 50_000.0))
            for bucket in range(6)
        ],
    )

    rates = [round(row["generation"], 4) for row in _overview_rows(store, "engine_tokens")]

    assert rates == [round(2 * 1024.0 / 300.0, 4)] * len(rates)
    assert len(rates) == 5


def test_the_job_and_execution_pickers_offer_what_the_producers_report(store) -> None:
    other_job = "/atqamar/snowball-e6-muonh-0-attempt-1"
    quiet_execution = "iris:/atqamar/snowball-e6-muonh-0-attempt-0/9:attempt:9"
    rows = [
        _row(
            service="marinskyrl",
            name="phase_duration_seconds",
            value=1.0,
            moment=WINDOW_START + timedelta(minutes=5 * bucket),
            seq=bucket,
            run_id=RUN_ID,
            job_id=job_id,
            execution_uid=execution,
            attributes={"phase": "train_step", "clock_domain": "critical_path", "outcome": "success"},
        )
        for bucket in range(2)
        for job_id, execution in ((other_job, f"iris:{other_job}/0:attempt:0"), (JOB_ID, quiet_execution))
    ]
    store.executemany(f'INSERT INTO "telemetry_v1.marinskyrl" VALUES ({", ".join("?" for _ in _COLUMNS)})', rows)

    variables = {variable["name"]: variable for variable in _dashboard()["templating"]["list"]}
    substitutions = (
        ("${cluster:sqlstring}", f"'{CLUSTER}'"),
        ("${run:sqlstring}", f"'{RUN_ID}'"),
        ("${job:sqlstring}", f"'{JOB_ID}'"),
        ("${__from}", str(_WINDOW_START_MS)),
        ("${__to}", str(_NOW_MS)),
    )

    def picker_rows(name: str) -> list[dict]:
        query = variables[name]["query"]["infinityQuery"]
        params = _picker_params(query, dict(substitutions))
        return _request_rows(store, query["url"], params)

    assert picker_rows("job") == [{"value": JOB_ID}]
    assert picker_rows("execution") == [{"value": "iris:/atqamar/snowball-e6-muonh-0-attempt-0/0:attempt:0"}]
