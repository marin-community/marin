# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The live fleet allocated-accelerator dataset: chip-hours by band, user and generation from usage samples."""


from dataclasses import replace
from types import SimpleNamespace

import duckdb
import fleet_allocated_observability
import pytest
from config import ClusterTarget
from conftest import bridge_config, install_finelog_dialect_macros
from server import create_app
from starlette.testclient import TestClient

GPU_CLUSTER = "cw-us-east-02a"
MINUTE = 60_000
DAY = 24 * 60 * MINUTE
START = 20 * DAY
PARAMS = {
    "clusters": f"marin,{GPU_CLUSTER}",
    "generations": ",".join(fleet_allocated_observability.GENERATIONS),
    "from": START,
    "to": START + 10 * MINUTE,
    "bucket_ms": 10 * MINUTE,
}


def _at(ms: int) -> str:
    return f"TIMESTAMP '1970-01-01 00:00:00' + INTERVAL {ms // 1000} SECOND"


def _job(database, cluster: str, job: str, user: str, band: str, kind, accelerator_type, per_task: int, at_ms: int):
    key = f"'{cluster}', '{job}', 0, '{job}', 0"
    kind_sql = "NULL" if kind is None else f"'{kind}'"
    type_sql = "NULL" if accelerator_type is None else f"'{accelerator_type}'"
    database.execute(
        f"""INSERT INTO "iris.controller_db__jobs" (cluster, root_job_id, root_submitted_at_ms, job_id,
               submitted_at_ms, name, ts, seq, user_id) VALUES ({key}, '{job}', {_at(at_ms)}, 1, '{user}')"""
    )
    database.execute(
        f"""INSERT INTO "iris.controller_db__job_config" (cluster, root_job_id, root_submitted_at_ms, job_id,
               submitted_at_ms, res_cpu_millicores, res_memory_bytes, accelerator_kind, accelerator_type,
               accelerators_per_task, ts, seq, priority_band)
           VALUES ({key}, 1000, 0, {kind_sql}, {type_sql}, {per_task}, {_at(at_ms)}, 1, '{band}')"""
    )


def _samples(database, cluster: str, task_id: str, every_ms: int, minutes: int = 10) -> None:
    for ms in range(START, START + minutes * MINUTE, every_ms):
        database.execute(f"""INSERT INTO "iris.task" VALUES ('{cluster}', '{task_id}', 0, 'w', {_at(ms)}, 1, 1)""")


def recording_hub_client(database: duckdb.DuckDBPyConnection) -> tuple[TestClient, list[str]]:
    """A bridge whose hub ``marin`` and one other finelog cluster run every query on ``database``,
    recording the SQL sent."""
    queries: list[str] = []

    def query(sql: str, *, max_rows: int):
        queries.append(sql)
        return database.execute(sql).fetch_arrow_table()

    sources = {
        name: SimpleNamespace(target=ClusterTarget(name, "project", "zone", "fleet", "cluster"), query=query)
        for name in ("marin", GPU_CLUSTER)
    }
    app = create_app(replace(bridge_config(), max_rows=100_000), sources, {}, None, None, None)
    return TestClient(app), queries


def _create_tables(database) -> None:
    """The controller job tables and the task usage table the allocated dataset reads, empty."""
    key = "cluster VARCHAR, root_job_id VARCHAR, root_submitted_at_ms BIGINT, job_id VARCHAR, submitted_at_ms BIGINT"
    database.execute(
        f"""CREATE TABLE "iris.controller_db__jobs"({key}, name VARCHAR, ts TIMESTAMP, seq BIGINT, user_id VARCHAR)"""
    )
    database.execute(
        f"""CREATE TABLE "iris.controller_db__job_config"({key}, res_cpu_millicores BIGINT, res_memory_bytes BIGINT,
               accelerator_kind VARCHAR, accelerator_type VARCHAR, accelerators_per_task BIGINT,
               ts TIMESTAMP, seq BIGINT, priority_band VARCHAR)"""
    )
    database.execute(
        """CREATE TABLE "iris.task"(cluster VARCHAR, task_id VARCHAR, attempt_id BIGINT, worker_id VARCHAR,
               ts TIMESTAMP, cpu_millicores BIGINT, memory_mb BIGINT)"""
    )


def _database() -> duckdb.DuckDBPyConnection:
    database = duckdb.connect()
    install_finelog_dialect_macros(database)
    _create_tables(database)
    submitted = START - DAY
    # A two-host TPU slice on the hub's own cluster, whose usage rows carry an empty cluster: 4 chips a host.
    _job(database, "marin", "/user-a/tpu", "user-a", "PRIORITY_BAND_PRODUCTION", "tpu", "v5p-16", 4, submitted)
    for host in range(2):
        _samples(database, "", f"/user-a/tpu/{host}", every_ms=5_000)
    # An H100 job on CoreWeave, sampled about once a minute.
    _job(database, GPU_CLUSTER, "/user-b/gpu", "user-b", "PRIORITY_BAND_INTERACTIVE", "gpu", "H100", 8, submitted)
    _samples(database, GPU_CLUSTER, "/user-b/gpu/0", every_ms=60_700)
    # A GPU type the mapping does not know.
    _job(database, GPU_CLUSTER, "/user-c/new", "user-c", "PRIORITY_BAND_BATCH", "gpu", "X900", 1, submitted)
    _samples(database, GPU_CLUSTER, "/user-c/new/0", every_ms=60_000)
    # A CPU job: not an accelerator job, so not counted at all.
    _job(database, GPU_CLUSTER, "/user-b/cpu", "user-b", "PRIORITY_BAND_BATCH", None, None, 0, submitted)
    _samples(database, GPU_CLUSTER, "/user-b/cpu/0", every_ms=60_000)
    # A job submitted before the config lookback, and one with no config row at all: both unknown.
    old = START - fleet_allocated_observability.FLEET_ALLOCATED_CONFIG_LOOKBACK_MS - DAY
    _job(database, GPU_CLUSTER, "/user-d/old", "user-d", "PRIORITY_BAND_BATCH", "gpu", "H100", 8, old)
    _samples(database, GPU_CLUSTER, "/user-d/old/0", every_ms=60_000)
    _samples(database, GPU_CLUSTER, "/user-e/none/0", every_ms=60_000, minutes=4)
    return database


def _get(client: TestClient, view: str, **params) -> list[dict]:
    response = client.get("/finelog/marin/v1/fleet/allocated", params={**PARAMS, **params, "view": view})
    assert response.status_code == 200, response.text
    return response.json()


def test_fleet_allocated_counts_chip_hours_from_samples_by_generation_and_reports_unconfigured_tasks_apart():
    client, queries = recording_hub_client(_database())
    with client:
        by_generation = _get(client, "by_generation")
        unknown = _get(client, "unknown")

    allocated = {row["generation"]: row["chips_allocated"] for row in by_generation}
    # Allocated through the one 10-minute bucket: two hosts x 4 chips, 8 H100s, and one chip of an unmapped type.
    assert allocated == pytest.approx({"v5p": 8, "H100": 8, "other": 1})
    # The pre-lookback job for 10 minutes and the configless job for 4, as tasks: their chips are not known.
    assert [row["tasks"] for row in unknown] == pytest.approx([1.4])
    assert len(queries) == 1


def test_fleet_allocated_filters_generations_locally_on_one_hub_scan():
    client, queries = recording_hub_client(_database())
    with client:
        h100_bands = _get(client, "by_band", generations="H100")
        tpu_bands = _get(client, "by_band", generations="v5p")
        totals = _get(client, "user_totals", generations="H100,v5p")

    assert {row["band"] for row in h100_bands} == {"interactive"}
    assert {row["band"] for row in tpu_bands} == {"production"}
    assert [(row["user_id"], row["generation"]) for row in totals] == [("user-a", "v5p"), ("user-b", "H100")]
    assert len(queries) == 1


def test_fleet_allocated_names_the_top_users_and_groups_the_rest(monkeypatch):
    monkeypatch.setattr(fleet_allocated_observability, "FLEET_ALLOCATED_TOP_USERS", 1)
    client, _ = recording_hub_client(_database())
    with client:
        rows = _get(client, "by_user", generations="H100,v5p,other")

    # user-a and user-b are allocated the same chip-hours; the tie goes to the first name.
    assert {row["user_id"] for row in rows} == {"user-a", "others"}
    assert {row["user_id"]: row["chips_allocated"] for row in rows} == pytest.approx({"user-a": 8, "others": 9})


@pytest.mark.parametrize(
    "params",
    [
        {"to": START + 6 * 60 * MINUTE + 1},
        {"generations": "H100,not-a-chip"},
        {"clusters": "not-a-cluster"},
    ],
    ids=["range over 6 h", "unknown generation", "unknown cluster"],
)
def test_fleet_allocated_rejects_a_long_range_or_unknown_scope_before_any_hub_query(params):
    client, queries = recording_hub_client(_database())
    with client:
        response = client.get("/finelog/marin/v1/fleet/allocated", params={**PARAMS, **params, "view": "by_band"})

    assert response.status_code == 400
    assert queries == []


def test_fleet_allocated_is_served_only_by_the_hub():
    """Another cluster's finelog sees only its own rows, and would name its empty-cluster rows after the hub."""
    client, queries = recording_hub_client(_database())
    with client:
        response = client.get(f"/finelog/{GPU_CLUSTER}/v1/fleet/allocated", params={**PARAMS, "view": "by_band"})

    assert response.status_code == 400
    assert queries == []


def test_fleet_allocated_time_series_drop_buckets_the_range_covers_in_part():
    client, _ = recording_hub_client(_database())
    with client:
        rows = _get(
            client,
            "by_generation",
            generations="H100",
            **{"from": START + MINUTE, "to": START + 9 * MINUTE},
            bucket_ms=2 * MINUTE,
        )

    # 2-minute buckets from minute 0 to 8: the first and last are only half inside minutes 1 to 9.
    assert sorted((row["bucket"] - START) // MINUTE for row in rows) == [2, 4, 6]
    assert {row["chips_allocated"] for row in rows} == {8}
