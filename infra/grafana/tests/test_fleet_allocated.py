# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The fleet allocated-accelerator dataset: chip-hours by band, user and generation from attempt intervals."""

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
    # Two minutes past the attempts, so the 10-minute bucket ends the forwarding lag before the range does.
    "to": START + 12 * MINUTE,
    "bucket_ms": 10 * MINUTE,
}


def _at(ms: int) -> str:
    return f"TIMESTAMP '1970-01-01 00:00:00' + INTERVAL {ms // 1000} SECOND"


def _job(database, cluster: str, job: str, user: str, band: str, kind, accelerator_type, per_task: int, at_ms: int):
    key = f"'{cluster}', '{job}', 0, '{job}', {at_ms}"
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


def _attempt(
    database,
    cluster: str,
    task_id: str,
    submitted_ms: int,
    minutes: int | None = 10,
    state: str = "TASK_STATE_SUCCEEDED",
    started_ms: int = START,
) -> None:
    """An attempt's rows as the controller writes them: one when it starts at ``started_ms``, in ``state`` if it never
    finishes (``minutes`` None), else running; and, if it finishes ``minutes`` later, one in ``state`` written then."""
    job = task_id.rsplit("/", 1)[0]
    rows = [(f"'{state}'" if minutes is None else "'TASK_STATE_RUNNING'", "NULL", started_ms)]
    if minutes is not None:
        finished_ms = started_ms + minutes * MINUTE
        rows.append((f"'{state}'", _at(finished_ms), finished_ms))
    for seq, (row_state, finished, written_ms) in enumerate(rows, start=1):
        database.execute(
            f"""INSERT INTO "iris.controller_db__task_attempts" (cluster, root_job_id, root_submitted_at_ms, job_id,
                   submitted_at_ms, task_id, attempt_id, state, started_at, finished_at, ts, seq)
               VALUES ('{cluster}', '{job}', 0, '{job}', {submitted_ms}, '{task_id}', 0, {row_state},
                       {_at(started_ms)}, {finished}, {_at(written_ms)}, {seq})"""
        )


def _sample(database, cluster: str, task_id: str, at_ms: int) -> None:
    database.execute(f"""INSERT INTO "iris.task" VALUES ('{cluster}', '{task_id}', 0, 'w', {_at(at_ms)}, 1, 1)""")


def recording_hub_client(database: duckdb.DuckDBPyConnection) -> tuple[TestClient, list[str]]:
    """A bridge whose hub cluster ``marin`` runs every query on ``database``, recording the SQL it sent."""
    queries: list[str] = []

    def query(sql: str, *, max_rows: int):
        queries.append(sql)
        return database.execute(sql).fetch_arrow_table()

    source = SimpleNamespace(target=ClusterTarget("marin", "project", "zone", "fleet", "cluster"), query=query)
    app = create_app(replace(bridge_config(), max_rows=100_000), {"marin": source}, {}, None, None, None)
    return TestClient(app), queries


def _create_tables(database) -> None:
    """The controller job, config and attempt tables the allocated dataset reads, empty."""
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
        f"""CREATE TABLE "iris.controller_db__task_attempts"({key}, task_id VARCHAR, attempt_id BIGINT,
               state VARCHAR, started_at TIMESTAMP, finished_at TIMESTAMP, ts TIMESTAMP, seq BIGINT)"""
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
    # A two-host TPU slice on the hub's own cluster: 4 chips a host.
    _job(database, "marin", "/user-a/tpu", "user-a", "PRIORITY_BAND_PRODUCTION", "tpu", "v5p-16", 4, submitted)
    for host in range(2):
        _attempt(database, "marin", f"/user-a/tpu/{host}", submitted)
    # An H100 job on CoreWeave.
    _job(database, GPU_CLUSTER, "/user-b/gpu", "user-b", "PRIORITY_BAND_INTERACTIVE", "gpu", "H100", 8, submitted)
    _attempt(database, GPU_CLUSTER, "/user-b/gpu/0", submitted)
    # A GPU type the mapping does not know.
    _job(database, GPU_CLUSTER, "/user-c/new", "user-c", "PRIORITY_BAND_BATCH", "gpu", "X900", 1, submitted)
    _attempt(database, GPU_CLUSTER, "/user-c/new/0", submitted)
    # A CPU job: not an accelerator job, so not counted at all.
    _job(database, GPU_CLUSTER, "/user-b/cpu", "user-b", "PRIORITY_BAND_BATCH", None, None, 0, submitted)
    _attempt(database, GPU_CLUSTER, "/user-b/cpu/0", submitted)
    # A job submitted before the lookback, and one with no config row at all: both unknown.
    old = START - fleet_allocated_observability.FLEET_ALLOCATED_LOOKBACK_MS - DAY
    _job(database, GPU_CLUSTER, "/user-d/old", "user-d", "PRIORITY_BAND_BATCH", "gpu", "H100", 8, old)
    _attempt(database, GPU_CLUSTER, "/user-d/old/0", old)
    _attempt(database, GPU_CLUSTER, "/user-e/none/0", submitted, minutes=4)
    return database


def _get(client: TestClient, view: str, **params) -> list[dict]:
    response = client.get("/finelog/marin/v1/fleet/allocated", params={**PARAMS, **params, "view": view})
    assert response.status_code == 200, response.text
    return response.json()


def test_fleet_allocated_counts_chips_from_attempts_and_leaves_out_tasks_of_unknown_chips():
    client, queries = recording_hub_client(_database())
    with client:
        rows = _get(client, "by_cluster_user", generations="v5p,H100,other")

    # Allocated through the one 10-minute bucket: two hosts x 4 chips, 8 H100s, and one chip of an unmapped
    # type. The pre-lookback job and the configless job are left out: their chips are not known.
    assert {row["user_id"]: row["chips_allocated"] for row in rows} == pytest.approx(
        {"user-a": 8, "user-b": 8, "user-c": 1}
    )
    assert len(queries) == 1


def test_fleet_allocated_filters_generations_locally_on_one_hub_scan():
    client, queries = recording_hub_client(_database())
    with client:
        h100_bands = _get(client, "by_cluster_band", generations="H100")
        tpu_bands = _get(client, "by_cluster_band", generations="v5p")
        h100_users = _get(client, "by_cluster_user", generations="H100")

    assert {row["band"] for row in h100_bands} == {"interactive"}
    assert {row["band"] for row in tpu_bands} == {"production"}
    assert {row["user_id"] for row in h100_users} == {"user-b"}
    assert len(queries) == 1


def test_fleet_allocated_names_the_top_users_and_groups_the_rest(monkeypatch):
    monkeypatch.setattr(fleet_allocated_observability, "FLEET_ALLOCATED_TOP_USERS", 1)
    client, _ = recording_hub_client(_database())
    with client:
        rows = _get(client, "by_cluster_user", generations="H100,v5p,other")

    # user-a and user-b are allocated the same chip-hours; the tie goes to the first name. "others" keeps
    # each cluster and chip type apart: user-b's H100s and user-c's unmapped chip.
    chips = {(row["cluster"], row["generation"], row["user_id"]): row["chips_allocated"] for row in rows}
    assert chips == pytest.approx(
        {("marin", "v5p", "user-a"): 8, (GPU_CLUSTER, "H100", "others"): 8, (GPU_CLUSTER, "other", "others"): 1}
    )


def test_fleet_allocated_others_are_every_chip_not_allocated_to_a_named_user(monkeypatch):
    monkeypatch.setattr(fleet_allocated_observability, "FLEET_ALLOCATED_TOP_USERS", 2)
    database = _database()
    for name, chips in (("user-n", 2), ("user-o", 3)):
        _job(database, GPU_CLUSTER, f"/{name}/gpu", name, "PRIORITY_BAND_BATCH", "gpu", "H100", chips, START - DAY)
        _attempt(database, GPU_CLUSTER, f"/{name}/gpu/0", START - DAY)
    client, _ = recording_hub_client(database)
    with client:
        users = _get(client, "by_cluster_user", generations="H100,v5p,other")
        bands = _get(client, "by_cluster_band", generations="H100,v5p,other")

    total = sum(row["chips_allocated"] for row in bands)
    named = sum(row["chips_allocated"] for row in users if row["user_id"] != "others")
    others = sum(row["chips_allocated"] for row in users if row["user_id"] == "others")
    assert {row["user_id"] for row in users} == {"user-a", "user-b", "others"}
    assert others == pytest.approx(total - named)
    assert others == pytest.approx(1 + 2 + 3)


def test_fleet_allocated_gives_each_cluster_its_own_row_for_a_shared_chip_type():
    database = _database()
    _job(database, "cw-rno2a", "/user-p/gpu", "user-p", "PRIORITY_BAND_INTERACTIVE", "gpu", "H100", 4, START - DAY)
    _attempt(database, "cw-rno2a", "/user-p/gpu/0", START - DAY)
    client, _ = recording_hub_client(database)
    with client:
        rows = _get(client, "by_cluster_band", clusters=f"marin,{GPU_CLUSTER},cw-rno2a", generations="H100")

    chips = {(row["cluster"], row["generation"], row["band"]): row["chips_allocated"] for row in rows}
    assert chips == pytest.approx({(GPU_CLUSTER, "H100", "interactive"): 8, ("cw-rno2a", "H100", "interactive"): 4})


def test_fleet_allocated_fills_a_chart_rows_idle_buckets_with_zero_and_leaves_totals_unchanged(monkeypatch):
    monkeypatch.setattr(fleet_allocated_observability, "FLEET_ALLOCATED_TOP_USERS", 1)
    database = _database()
    # 4 H100s on cw-rno2a in the buckets at minutes 0 and 6 only.
    _job(database, "cw-rno2a", "/user-q/gpu", "user-q", "PRIORITY_BAND_BATCH", "gpu", "H100", 4, START - DAY)
    _attempt(database, "cw-rno2a", "/user-q/gpu/0", START - DAY, minutes=2)
    _attempt(database, "cw-rno2a", "/user-q/gpu/1", START - DAY, minutes=2, started_ms=START + 6 * MINUTE)
    client, _ = recording_hub_client(database)
    params = {"clusters": f"marin,{GPU_CLUSTER},cw-rno2a", "generations": "H100", "bucket_ms": 2 * MINUTE}
    with client:
        bands = _get(client, "by_cluster_band", **params)
        users = _get(client, "by_cluster_user", **params)

    # Whole buckets run from minute 0 to 8. cw-rno2a's idle ones are NULL-series rows with zero chips;
    # user-b's H100s on cw-us-east-02a cover every bucket, so that row gets none. marin has no H100s: no row.
    for rows, series in ((bands, "band"), (users, "user_id")):
        idle = sorted(((row["bucket"] - START) // MINUTE, row["cluster"]) for row in rows if row[series] is None)
        assert idle == [(2, "cw-rno2a"), (4, "cw-rno2a"), (8, "cw-rno2a")]
        assert {row["chips_allocated"] for row in rows if row[series] is None} == {0}
        assert {row["cluster"] for row in rows} == {GPU_CLUSTER, "cw-rno2a"}
    total = sum(row["chips_allocated"] for row in bands)
    named = sum(row["chips_allocated"] for row in users if row["user_id"] not in (None, "others"))
    others = sum(row["chips_allocated"] for row in users if row["user_id"] == "others")
    assert total == pytest.approx(8 * 5 + 4 * 2)
    assert others == pytest.approx(total - named)
    assert others == pytest.approx(4 * 2)


@pytest.mark.parametrize(
    ("newer", "chips"),
    [
        # A lone unfinished attempt that still samples counts through the range end, as before.
        (None, 8),
        # A resubmission under the same name repeats (task_id, attempt_id); the sample is the newer
        # attempt's, so the stale one does not count, and the newer one counts from minute 2.
        ("running", 8 * 8 / 10),
        # The newer attempt finished at minute 11 with its last sample at minute 11: it counts for its own
        # interval only, and the stale one still does not count.
        ("finished", 8 * 8 / 10),
    ],
)
def test_fleet_allocated_lets_only_the_newest_attempt_of_a_reused_task_claim_its_samples(newer, chips):
    database = _database()
    stale = START - 2 * DAY
    _job(database, GPU_CLUSTER, "/user-r/gpu", "user-r", "PRIORITY_BAND_BATCH", "gpu", "H100", 8, stale)
    _attempt(database, GPU_CLUSTER, "/user-r/gpu/0", stale, minutes=None, state="TASK_STATE_RUNNING", started_ms=stale)
    if newer is not None:
        resubmitted = START - MINUTE
        _job(database, GPU_CLUSTER, "/user-r/gpu", "user-r", "PRIORITY_BAND_BATCH", "gpu", "H100", 8, resubmitted)
        _attempt(
            database,
            GPU_CLUSTER,
            "/user-r/gpu/0",
            resubmitted,
            minutes=None if newer == "running" else 9,
            state="TASK_STATE_RUNNING" if newer == "running" else "TASK_STATE_SUCCEEDED",
            started_ms=START + 2 * MINUTE,
        )
    _sample(database, GPU_CLUSTER, "/user-r/gpu/0", PARAMS["to"] - MINUTE)
    client, _ = recording_hub_client(database)
    with client:
        rows = _get(client, "by_cluster_user", generations="H100")

    assert {row["user_id"]: row["chips_allocated"] for row in rows}["user-r"] == pytest.approx(chips)


def test_fleet_allocated_names_the_top_users_of_the_shown_buckets_only(monkeypatch):
    monkeypatch.setattr(fleet_allocated_observability, "FLEET_ALLOCATED_TOP_USERS", 1)
    database = _database()
    # 100 H100s in the bucket from minute 10 only, which the forwarding lag drops from the chart.
    _job(database, GPU_CLUSTER, "/user-s/gpu", "user-s", "PRIORITY_BAND_BATCH", "gpu", "H100", 100, START - DAY)
    _attempt(database, GPU_CLUSTER, "/user-s/gpu/0", START - DAY, minutes=2, started_ms=START + 10 * MINUTE)
    client, _ = recording_hub_client(database)
    with client:
        users = _get(client, "by_cluster_user", generations="H100,v5p,other")
        bands = _get(client, "by_cluster_band", generations="H100,v5p,other")

    # user-a and user-b tie on the shown bucket; the first name takes the one slot.
    assert {row["user_id"] for row in users} == {"user-a", "others"}
    total = sum(row["chips_allocated"] for row in bands)
    named = sum(row["chips_allocated"] for row in users if row["user_id"] != "others")
    others = sum(row["chips_allocated"] for row in users if row["user_id"] == "others")
    assert others == pytest.approx(total - named)
    assert others == pytest.approx(8 + 1)


@pytest.mark.parametrize(
    "params",
    [
        {"to": START + 14 * DAY + 1},
        {"generations": "H100,not-a-chip"},
        {"clusters": "not-a-cluster"},
    ],
    ids=["range over 14 days", "unknown generation", "unknown cluster"],
)
def test_fleet_allocated_rejects_a_long_range_or_unknown_scope_before_any_hub_query(params):
    client, queries = recording_hub_client(_database())
    with client:
        response = client.get(
            "/finelog/marin/v1/fleet/allocated", params={**PARAMS, **params, "view": "by_cluster_band"}
        )

    assert response.status_code == 400
    assert queries == []


@pytest.mark.parametrize(
    ("end_minute", "bucket_minutes"),
    [
        # The bucket at minute 8 is half inside the range; the one at 6 ends a minute before it does.
        (9, [2, 4]),
        # The bucket at minute 8 ends with the range; the one at 6 ends the whole forwarding lag before it.
        (10, [2, 4, 6]),
    ],
)
def test_fleet_allocated_time_series_drop_part_covered_buckets_and_one_ending_near_the_range_end(
    end_minute, bucket_minutes
):
    database = _database()
    # The H100 attempt finishes at minute 10, so its finish row is not written before either range ends; it reads as
    # running, and counts because it still samples just before the range end.
    _sample(database, GPU_CLUSTER, "/user-b/gpu/0", START + (end_minute - 1) * MINUTE)
    client, _ = recording_hub_client(database)
    with client:
        rows = _get(
            client,
            "by_cluster_band",
            generations="H100",
            **{"from": START + MINUTE, "to": START + end_minute * MINUTE},
            bucket_ms=2 * MINUTE,
        )

    # The first 2-minute bucket, from minute 0, is only half inside a range starting at minute 1.
    assert sorted((row["bucket"] - START) // MINUTE for row in rows) == bucket_minutes
    assert {row["chips_allocated"] for row in rows} == {8}


def test_fleet_allocated_leaves_out_an_accelerator_job_configured_with_zero_chips():
    database = _database()
    _job(database, GPU_CLUSTER, "/user-i/tpu", "user-i", "PRIORITY_BAND_BATCH", "tpu", "v5p-8", 0, START - DAY)
    _attempt(database, GPU_CLUSTER, "/user-i/tpu/0", START - DAY)
    client, _ = recording_hub_client(database)
    with client:
        users = {row["user_id"] for row in _get(client, "by_cluster_user", generations="v5p")}

    assert users == {"user-a"}


def test_fleet_allocated_gives_each_submission_of_a_job_name_its_own_chips():
    database = _database()
    _job(database, GPU_CLUSTER, "/user-j/gpu", "user-j", "PRIORITY_BAND_BATCH", "gpu", "H100", 8, START - 2 * DAY)
    _job(database, GPU_CLUSTER, "/user-j/gpu", "user-j", "PRIORITY_BAND_BATCH", "gpu", "H100", 2, START - DAY)
    _attempt(database, GPU_CLUSTER, "/user-j/gpu/0", START - 2 * DAY, minutes=4)
    _attempt(database, GPU_CLUSTER, "/user-j/gpu/0", START - DAY, minutes=6, started_ms=START + 4 * MINUTE)
    client, _ = recording_hub_client(database)
    with client:
        rows = _get(client, "by_cluster_user", generations="H100")

    # 8 chips for the first submission's 4 minutes, 2 for the second's 6, over the 10-minute bucket.
    assert {row["user_id"]: row["chips_allocated"] for row in rows}["user-j"] == pytest.approx((8 * 4 + 2 * 6) / 10)


def test_fleet_allocated_counts_an_unfinished_attempt_only_while_it_still_samples():
    database = _database()
    submitted = START - DAY
    end = PARAMS["to"]
    # Still running: no finish time, and a usage sample (on the hub's own cluster, so no cluster) a minute ago.
    _job(database, "marin", "/user-k/tpu", "user-k", "PRIORITY_BAND_BATCH", "tpu", "v5p-8", 4, submitted)
    _attempt(database, "marin", "/user-k/tpu/0", submitted, minutes=None, state="TASK_STATE_RUNNING")
    _sample(database, "", "/user-k/tpu/0", end - MINUTE)
    # Its worker died: still "running", but no sample since minute 1.
    _job(database, GPU_CLUSTER, "/user-l/gpu", "user-l", "PRIORITY_BAND_BATCH", "gpu", "H100", 8, submitted)
    _attempt(database, GPU_CLUSTER, "/user-l/gpu/0", submitted, minutes=None, state="TASK_STATE_RUNNING")
    _sample(database, GPU_CLUSTER, "/user-l/gpu/0", START + MINUTE)
    # Ended in a state that is not running, with no finish time recorded.
    _job(database, GPU_CLUSTER, "/user-m/gpu", "user-m", "PRIORITY_BAND_BATCH", "gpu", "H100", 8, submitted)
    _attempt(database, GPU_CLUSTER, "/user-m/gpu/0", submitted, minutes=None, state="TASK_STATE_WORKER_FAILED")
    _sample(database, GPU_CLUSTER, "/user-m/gpu/0", end - MINUTE)
    client, _ = recording_hub_client(database)
    with client:
        chips = {
            row["user_id"]: row["chips_allocated"] for row in _get(client, "by_cluster_user", generations="H100,v5p")
        }

    # The hub stores the state as its name. The dead "running" attempt and the one that ended unrecorded
    # are left out.
    assert chips["user-k"] == pytest.approx(4)
    assert "user-l" not in chips and "user-m" not in chips


def _chips_by_user(database) -> dict[str, float]:
    client, _ = recording_hub_client(database)
    with client:
        return {row["user_id"]: row["chips_allocated"] for row in _get(client, "by_cluster_user", generations="H100")}


def test_fleet_allocated_counts_every_attempt_that_can_hold_the_range_however_old_its_rows():
    database = _database()
    end = PARAMS["to"]
    early = START - fleet_allocated_observability.FLEET_ALLOCATED_LOOKBACK_MS + DAY

    def gpu_job(user: str, chips: int, submitted: int) -> None:
        _job(database, GPU_CLUSTER, f"/{user}/gpu", user, "PRIORITY_BAND_BATCH", "gpu", "H100", chips, submitted)

    # Finished an hour into its day-old start: no row in the range, so not counted.
    gpu_job("user-n", 8, START - DAY)
    _attempt(database, GPU_CLUSTER, "/user-n/gpu/0", START - DAY, minutes=60, started_ms=START - DAY)
    # Started early in the lookback and still running: counted while it samples, not without samples.
    gpu_job("user-o", 8, early)
    _attempt(database, GPU_CLUSTER, "/user-o/gpu/0", early, minutes=None, state="TASK_STATE_RUNNING", started_ms=early)
    _sample(database, GPU_CLUSTER, "/user-o/gpu/0", end - MINUTE)
    gpu_job("user-p", 8, early)
    _attempt(database, GPU_CLUSTER, "/user-p/gpu/0", early, minutes=None, state="TASK_STATE_RUNNING", started_ms=early)
    # Its only row was written an hour before the range, unfinished; it samples, so it counts.
    gpu_job("user-q", 2, START - DAY)
    _attempt(database, GPU_CLUSTER, "/user-q/gpu/0", START - DAY, None, "TASK_STATE_RUNNING", START - 60 * MINUTE)
    _sample(database, GPU_CLUSTER, "/user-q/gpu/0", end - MINUTE)
    # Resubmitted under the same name: both submissions' attempt 0 look running and share the sample; only the
    # later-started one counts.
    gpu_job("user-r", 8, START - 2 * DAY)
    gpu_job("user-r", 2, START - DAY)
    for submitted in (START - 2 * DAY, START - DAY):
        _attempt(database, GPU_CLUSTER, "/user-r/gpu/0", submitted, None, "TASK_STATE_RUNNING", submitted + MINUTE)
    _sample(database, GPU_CLUSTER, "/user-r/gpu/0", end - MINUTE)

    assert _chips_by_user(database) == pytest.approx({"user-b": 8, "user-o": 8, "user-q": 2, "user-r": 2})


@pytest.mark.parametrize(("sampled", "chips"), [(True, {"user-s": 8}), (False, {})])
def test_fleet_allocated_reads_a_past_range_as_of_its_end_even_if_the_attempt_finished_later(sampled, chips):
    database = _database()
    end = PARAMS["to"]
    _job(database, GPU_CLUSTER, "/user-s/gpu", "user-s", "PRIORITY_BAND_BATCH", "gpu", "H100", 8, START - DAY)
    # Finished, and its finish row written, 30 minutes after the range ends: as of the range end it was running.
    _attempt(database, GPU_CLUSTER, "/user-s/gpu/0", START - DAY, minutes=30)
    if sampled:
        _sample(database, GPU_CLUSTER, "/user-s/gpu/0", end - MINUTE)

    shown = {user: n for user, n in _chips_by_user(database).items() if user == "user-s"}
    assert shown == pytest.approx(chips)


def test_fleet_allocated_drops_a_row_stamped_before_the_finish_time_it_carries():
    """The one input on which the range pre-filter changes the result: the controller never writes it.

    A row whose ``ts`` is earlier than its ``finished_at``, with no other row in the range and no live sample, used
    to count from the range start to its finish; the pre-filter drops it, since such an attempt cannot hold the range
    when rows are written at or after the finish times they carry.
    """
    database = _database()
    _job(database, GPU_CLUSTER, "/user-t/gpu", "user-t", "PRIORITY_BAND_BATCH", "gpu", "H100", 8, START - DAY)
    database.execute(
        f"""INSERT INTO "iris.controller_db__task_attempts" (cluster, root_job_id, root_submitted_at_ms, job_id,
               submitted_at_ms, task_id, attempt_id, state, started_at, finished_at, ts, seq)
           VALUES ('{GPU_CLUSTER}', '/user-t/gpu', 0, '/user-t/gpu', {START - DAY}, '/user-t/gpu/0', 0,
                   'TASK_STATE_SUCCEEDED', {_at(START - MINUTE)}, {_at(START + 5 * MINUTE)}, {_at(START - MINUTE)}, 1)"""
    )

    assert "user-t" not in _chips_by_user(database)


def test_fleet_allocated_hub_query_reads_each_table_at_most_twice():
    # The hub inlines CTEs, so every FROM of a table is a scan of it; a CTE referenced twice would scan twice.
    sql = fleet_allocated_observability._attempt_intervals_sql(("marin",), START, START + 15 * MINUTE)
    scans = {
        table: sql.count(f'FROM "{table}"')
        for table in (
            "iris.controller_db__task_attempts",
            "iris.task",
            "iris.controller_db__job_config",
            "iris.controller_db__jobs",
        )
    }
    assert scans == {
        "iris.controller_db__task_attempts": 2,
        "iris.task": 2,
        "iris.controller_db__job_config": 1,
        "iris.controller_db__jobs": 1,
    }
    assert sql.count("FROM held ") == 1 and sql.count("FROM configured ") == 1


def test_fleet_allocated_gives_each_held_task_its_jobs_newest_config_and_owner_rows():
    database = _database()
    submitted = START - DAY
    _job(database, GPU_CLUSTER, "/user-u/gpu", "user-u", "PRIORITY_BAND_BATCH", "gpu", "H100", 2, submitted)
    # Reconfigured to 4 chips and handed to another user later in the lookback; the newest of each wins.
    for table, values, seq in (
        ("iris.controller_db__job_config", "1000, 0, 'gpu', 'H100', 4", 2),
        ("iris.controller_db__jobs", "'/user-u/gpu', 'user-v'", 2),
    ):
        columns = (
            "res_cpu_millicores, res_memory_bytes, accelerator_kind, accelerator_type, accelerators_per_task"
            if "config" in table
            else "name, user_id"
        )
        band = ", priority_band" if "config" in table else ""
        band_value = ", 'PRIORITY_BAND_BATCH'" if "config" in table else ""
        database.execute(
            f"""INSERT INTO "{table}" (cluster, root_job_id, root_submitted_at_ms, job_id, submitted_at_ms, {columns},
                   ts, seq{band}) VALUES ('{GPU_CLUSTER}', '/user-u/gpu', 0, '/user-u/gpu', {submitted}, {values},
                   {_at(submitted + 60 * MINUTE)}, {seq}{band_value})"""
        )
    # Two tasks of the job hold the same interval: each counts its 4 chips.
    for task in ("/user-u/gpu/0", "/user-u/gpu/1"):
        _attempt(database, GPU_CLUSTER, task, submitted)

    chips = _chips_by_user(database)
    assert chips.get("user-v") == pytest.approx(8) and "user-u" not in chips
