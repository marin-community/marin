# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Accelerator chip-hours allocated across the fleet, by user, priority band and chip generation.

Allocated time comes from the controllers' attempt rows: a task attempt is allocated its job's chips
from its ``started_at`` to its ``finished_at``. An unfinished attempt counts through the end of the
range if it wrote an ``iris.task`` usage sample within ``FLEET_ALLOCATED_LIVE_SAMPLE_MS`` before the
range end. A worker that dies can leave an attempt without a finish time. Unfinished attempts without
a recent sample are excluded from chip totals for the entire range, including during gaps in cluster
sample forwarding. Samples carry no submission, and ``(task_id, attempt_id)`` repeats when a job name is
reused, so an unfinished attempt claims a sample only if no later-started attempt of the lookback has
the same ``(cluster, task_id, attempt_id)``.
Each attempt's newest row within ``FLEET_ALLOCATED_LOOKBACK_MS`` of the range counts, so an attempt
unchanged for longer than that before the range is missed. The hub returns the attempts clipped to the range, grouped by
their attributes and interval, and the bridge spreads them over the buckets.

A job's chips, type, band and owner come from its newest ``job_config`` and ``jobs`` rows of the
attempt's own submission within the same lookback. Attempts whose chips are not known are left
out: a job with no config row in that lookback (it may be a CPU job), or an accelerator
job whose config stores 0 chips per task.

Time series keep only buckets the range covers whole, and drop a newest bucket that ends within
``FLEET_ALLOCATED_FORWARDING_LAG_MS`` of the range end, so a part-covered bucket or attempts not yet
forwarded to the hub do not read as a drop in use. A
cluster further behind on forwarding attempt rows still reads wrong at the right edge.

The scan reads every attempt, config and job row of the lookback, so the range is capped at
``FLEET_ALLOCATED_MAX_WINDOW_MS``.
"""

from config import CLUSTERS, FINELOG_HUB_CLUSTER, K8S_CLUSTERS
from dashboard_dataset import (
    DashboardDataset,
    SourceQuery,
    bounded_bucket_ms,
    validate_values,
)
from node_observability import NODE_IDENTITY_MAX_LENGTH
from vllm_observability import sql_string, sql_values

# A 7-day range took 12.9 s on the hub and a 6-hour one 5.4 s (2026-12-02), against the bridge's
# 20 s query timeout.
_MS_PER_HOUR = 3_600_000
FLEET_ALLOCATED_MAX_WINDOW_MS = 14 * 24 * _MS_PER_HOUR
# A job's config is written once, at submit, and an attempt's row when it changes; a job submitted, or
# an attempt last changed, earlier than this before the range is not seen.
FLEET_ALLOCATED_LOOKBACK_MS = 14 * 24 * _MS_PER_HOUR
# Controllers forward attempt rows to the hub within about a minute.
FLEET_ALLOCATED_FORWARDING_LAG_MS = 2 * 60 * 1000
# The CoreWeave node agent samples about every 60.7 s and GCP workers every 5 s.
FLEET_ALLOCATED_LIVE_SAMPLE_MS = 10 * 60 * 1000
FLEET_ALLOCATED_MIN_BUCKET_MS = 60 * 1000
FLEET_ALLOCATED_MAX_POINTS = 360
# One row per cluster, accelerator type, band, user and interval: 58,631 rows over 14 days ending
# 2026-12-03, in 12.3 s on the hub.
FLEET_ALLOCATED_MAX_SOURCE_ROWS = 200_000
FLEET_ALLOCATED_MAX_RESULT_ROWS = 100_000
# The users named in the per-user chart, with "others" twenty legend entries; the panel plugin's user
# palette has at least that many colours.
FLEET_ALLOCATED_TOP_USERS = 19
_MAX_WINDOW_ERROR = (
    f"the allocated-accelerator range must not exceed {FLEET_ALLOCATED_MAX_WINDOW_MS // (24 * _MS_PER_HOUR)} days"
)

# Chip generation by accelerator type. A GPU type names its generation; a TPU type names a slice,
# whose generation is the part before the first '-'. Any other type is shown as "other". The GPU
# types are the variants the Iris cluster configs give (lib/iris/config/cw-*.yaml).
GPU_GENERATIONS = ("GB200", "H100")
# (type prefix, generation) pairs.
TPU_GENERATIONS = (("v4", "v4"), ("v5litepod", "v5e"), ("v5p", "v5p"), ("v6e", "v6e"))
OTHER_GENERATION = "other"
# Users outside the top FLEET_ALLOCATED_TOP_USERS by chip-hours.
OTHER_USERS = "others"
GPU_KIND = "gpu"
TPU_KIND = "tpu"
# A band or owner the config and job rows did not give.
UNKNOWN = "unknown"
GENERATIONS = (*GPU_GENERATIONS, *dict.fromkeys(name for _, name in TPU_GENERATIONS), OTHER_GENERATION)

# A job name can be submitted again; the submission time tells the submissions apart.
_JOB_KEY = '"cluster", job_id, submitted_at_ms'
# A resubmitted job reuses its task ids and attempt ids.
_ATTEMPT_KEY = '"cluster", task_id, submitted_at_ms, attempt_id'
# An attempt with no finish time in these states may still be running; in any other it ended unrecorded.
_RUNNING_STATES = ("TASK_STATE_ASSIGNED", "TASK_STATE_BUILDING", "TASK_STATE_RUNNING")
# iris.task rows the hub's own cluster writes carry an empty cluster; the controller rows name it.
_ROW_CLUSTER = f"COALESCE(NULLIF(\"cluster\", ''), {sql_string(FINELOG_HUB_CLUSTER)})"


def _generation_sql() -> str:
    """Map an accelerator kind and type to its chip generation in DuckDB."""
    tpu = " ".join(
        f"WHEN split_part(accelerator_type, '-', 1) = {sql_string(prefix)} THEN {sql_string(name)}"
        for prefix, name in TPU_GENERATIONS
    )
    return (
        f"CASE WHEN accelerator_kind = {sql_string(GPU_KIND)} AND accelerator_type IN "
        f"({sql_values(GPU_GENERATIONS)}) THEN accelerator_type "
        f"WHEN accelerator_kind = {sql_string(TPU_KIND)} THEN CASE {tpu} ELSE {sql_string(OTHER_GENERATION)} END "
        f"ELSE {sql_string(OTHER_GENERATION)} END"
    )


def _validate_scope(clusters: tuple[str, ...], generations: tuple[str, ...]) -> None:
    known = {cluster.name for cluster in CLUSTERS} | {cluster.name for cluster in K8S_CLUSTERS}
    validate_values("clusters", clusters, max_values=len(known), max_length=NODE_IDENTITY_MAX_LENGTH)
    unknown_clusters = sorted(set(clusters) - known)
    if unknown_clusters:
        raise ValueError(f"unknown clusters {unknown_clusters}; configured: {sorted(known)}")
    validate_values("generations", generations, max_values=len(GENERATIONS), max_length=NODE_IDENTITY_MAX_LENGTH)
    unknown = sorted(set(generations) - set(GENERATIONS))
    if unknown:
        raise ValueError(f"unknown generations {unknown}; configured: {list(GENERATIONS)}")


def _newest_rows_sql(table: str, key: str, columns: str, where: str) -> str:
    """Return SQL selecting each controller key's newest row within ``where``."""
    return f"""
    SELECT {key}, {columns} FROM (
        SELECT {key}, {columns},
               row_number() OVER (PARTITION BY {key} ORDER BY ts DESC, seq DESC) AS rn
        FROM "{table}" WHERE {where}) WHERE rn = 1"""


def _with_top_users(selected: str) -> str:
    """``selected`` with each user outside the top users by chip-hours renamed to ``OTHER_USERS``."""
    top_users = f"""
SELECT user_id FROM ({selected}) GROUP BY user_id
ORDER BY sum(chip_hours) DESC, user_id LIMIT {FLEET_ALLOCATED_TOP_USERS}"""
    return f"""
SELECT * REPLACE (CASE WHEN user_id IN ({top_users}) THEN user_id ELSE {sql_string(OTHER_USERS)} END AS user_id)
FROM ({selected})"""


def _with_idle_buckets(view: str, series: str, first_whole: int, last_whole: int, bucket_ms: int) -> str:
    """``view`` plus a row for each whole bucket where a chart row has no chips, so idle stretches draw as zero.

    A filler row's ``series`` is NULL, which no band or user can be, since both are COALESCEd to
    ``UNKNOWN``; the panel's ``allocationPoints`` (marin-infra-panel ``data.ts``) reads a missing
    series as a filler. Only cluster and chip-type rows with chips somewhere in the view get fillers.
    """
    return f"""
WITH v AS ({view}),
grid AS (SELECT range AS bucket FROM range(epoch_ms({first_whole}), epoch_ms({last_whole + bucket_ms}),
                                           INTERVAL '{bucket_ms} milliseconds')),
chart_rows AS (SELECT DISTINCT "cluster", generation FROM v)
SELECT * FROM v
UNION ALL
SELECT g.bucket, r."cluster", r.generation, NULL AS {series}, 0.0 AS chips_allocated
FROM grid g CROSS JOIN chart_rows r
WHERE NOT EXISTS (
    SELECT 1 FROM v WHERE v.bucket = g.bucket AND v."cluster" = r."cluster" AND v.generation = r.generation)
ORDER BY 1, 2, 3, 4 NULLS FIRST"""


def _lookback(start_ms: int, end_ms: int) -> str:
    return f"ts >= to_timestamp_millis({start_ms - FLEET_ALLOCATED_LOOKBACK_MS}) AND ts < to_timestamp_millis({end_ms})"


def _attempt_intervals_sql(clusters: tuple[str, ...], start_ms: int, end_ms: int) -> str:
    """Hub SQL: allocated attempts clipped to the range, summed per cluster, job attributes and interval."""
    lookback = _lookback(start_ms, end_ms)
    attempt_rows = f'{lookback} AND "cluster" IN ({sql_values(clusters)})'
    return f"""
WITH cfg AS ({_newest_rows_sql("iris.controller_db__job_config", _JOB_KEY,
                      "accelerator_kind, accelerator_type, accelerators_per_task, priority_band", lookback)}),
owner AS ({_newest_rows_sql("iris.controller_db__jobs", _JOB_KEY, "user_id", lookback)}),
attempt AS (
    SELECT *, row_number() OVER (
        PARTITION BY "cluster", task_id, attempt_id ORDER BY started_at DESC NULLS LAST, submitted_at_ms DESC
    ) AS recency
    FROM ({_newest_rows_sql("iris.controller_db__task_attempts", _ATTEMPT_KEY,
                           "job_id, started_at, finished_at, state", attempt_rows)})
),
live AS (
    SELECT DISTINCT {_ROW_CLUSTER} AS "cluster", task_id, attempt_id FROM "iris.task"
    WHERE ts >= to_timestamp_millis({end_ms - FLEET_ALLOCATED_LIVE_SAMPLE_MS}) AND ts < to_timestamp_millis({end_ms})
      AND {_ROW_CLUSTER} IN ({sql_values(clusters)})
),
clipped AS (
    SELECT a."cluster", a.job_id, a.submitted_at_ms,
           greatest(a.started_at, to_timestamp_millis({start_ms})) AS started,
           least(COALESCE(a.finished_at, to_timestamp_millis({end_ms})), to_timestamp_millis({end_ms})) AS ended
    FROM attempt a LEFT JOIN live l USING ("cluster", task_id, attempt_id)
    WHERE a.started_at IS NOT NULL
      AND (a.finished_at IS NOT NULL
           OR (a.state IN ({sql_values(_RUNNING_STATES)}) AND l.task_id IS NOT NULL AND a.recency = 1))
)
SELECT a."cluster", c.accelerator_kind, c.accelerator_type, c.priority_band, o.user_id, a.started, a.ended,
       SUM(c.accelerators_per_task) AS chips
FROM clipped a JOIN cfg c USING ({_JOB_KEY}) LEFT JOIN owner o USING ({_JOB_KEY})
WHERE a.started < a.ended AND c.accelerators_per_task > 0
GROUP BY 1, 2, 3, 4, 5, 6, 7
"""


def _allocated_table_sql(start_ms: int, end_ms: int, bucket_ms: int) -> str:
    """Local SQL: the ``allocated`` table, each interval's chip-hours split over the buckets."""
    first = start_ms // bucket_ms * bucket_ms
    overlap_hours = (
        f"(epoch_ms(least(i.ended, b.bucket + INTERVAL '{bucket_ms} milliseconds')) - "
        f"epoch_ms(greatest(i.started, b.bucket))) / {_MS_PER_HOUR}"
    )
    return f"""
CREATE TABLE allocated AS
SELECT b.bucket, i."cluster", i.accelerator_kind, i.accelerator_type, i.priority_band, i.user_id,
       SUM(i.chips * {overlap_hours}) AS chip_hours
FROM intervals i
JOIN (SELECT range AS bucket FROM range(epoch_ms({first}), epoch_ms({end_ms}), INTERVAL '{bucket_ms} milliseconds')) b
  ON i.started < b.bucket + INTERVAL '{bucket_ms} milliseconds' AND i.ended > b.bucket
GROUP BY 1, 2, 3, 4, 5, 6
"""


def fleet_allocated_dataset(
    clusters: tuple[str, ...],
    generations: tuple[str, ...],
    start_ms: int,
    end_ms: int,
    requested_bucket_ms: int,
) -> DashboardDataset:
    """Build the fleet's allocated chip-hours source and its per-cluster band and user views."""
    _validate_scope(clusters, generations)
    bucket_ms = bounded_bucket_ms(
        start_ms,
        end_ms,
        requested_bucket_ms,
        max_window_ms=FLEET_ALLOCATED_MAX_WINDOW_MS,
        max_window_error=_MAX_WINDOW_ERROR,
        min_bucket_ms=FLEET_ALLOCATED_MIN_BUCKET_MS,
        max_points=FLEET_ALLOCATED_MAX_POINTS,
    )
    configured = f"""
SELECT bucket, "cluster", {_generation_sql()} AS generation,
       lower(replace(COALESCE(priority_band, {sql_string(UNKNOWN)}), 'PRIORITY_BAND_', '')) AS band,
       COALESCE(user_id, {sql_string(UNKNOWN)}) AS user_id, chip_hours
FROM allocated"""
    selected = f"SELECT * FROM ({configured}) WHERE generation IN ({sql_values(generations)})"
    chips_allocated = f"sum(chip_hours) / {bucket_ms / _MS_PER_HOUR}"
    first_whole = -(-start_ms // bucket_ms) * bucket_ms
    # The newest bucket must also end the forwarding lag before the range does: attempts near the end
    # of a live range may not have reached the hub yet.
    last_whole = (end_ms - FLEET_ALLOCATED_FORWARDING_LAG_MS) // bucket_ms * bucket_ms - bucket_ms
    whole = f"bucket >= epoch_ms({first_whole}) AND bucket <= epoch_ms({last_whole})"
    return DashboardDataset(
        name="fleet allocated",
        # Generations filter only the local views; the source query's SQL, which the bridge caches
        # the hub result under, is the same for every selection.
        cache_key=(tuple(sorted(clusters)), tuple(sorted(generations)), start_ms, end_ms, bucket_ms),
        sources=(
            SourceQuery(
                "intervals", _attempt_intervals_sql(clusters, start_ms, end_ms), FLEET_ALLOCATED_MAX_SOURCE_ROWS
            ),
        ),
        setup_sql=(_allocated_table_sql(start_ms, end_ms, bucket_ms),),
        views={
            # One row of the chart per cluster and chip type: chips of different types are never added.
            "by_cluster_band": _with_idle_buckets(
                f'SELECT bucket, "cluster", generation, band, {chips_allocated} AS chips_allocated '
                f"FROM ({selected}) WHERE {whole} GROUP BY 1, 2, 3, 4",
                "band",
                first_whole,
                last_whole,
                bucket_ms,
            ),
            # The top users are taken over the shown buckets of every cluster and chip type in the selection.
            "by_cluster_user": _with_idle_buckets(
                f"""
SELECT bucket, "cluster", generation, user_id, {chips_allocated} AS chips_allocated
FROM ({_with_top_users(f"SELECT * FROM ({selected}) WHERE {whole}")}) GROUP BY 1, 2, 3, 4""",
                "user_id",
                first_whole,
                last_whole,
                bucket_ms,
            ),
        },
        max_result_rows=FLEET_ALLOCATED_MAX_RESULT_ROWS,
    )
