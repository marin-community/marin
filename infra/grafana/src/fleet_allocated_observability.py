# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Accelerator chip-hours allocated across the fleet, by user, priority band and chip generation.

Allocated time comes from ``iris.task`` usage samples: a task attempt is allocated its job's chips in every
presence bin in which it wrote a sample, so time is counted in whole bins (an attempt counts up to
one bin more than it ran, and a retry within a bin counts again). Each controller writes its
attempt rows only when an attempt changes, so a long run has no row inside a short window, while
its samples keep arriving.

A job's chips, type, band and owner come from its newest ``job_config`` and ``jobs`` rows within
``FLEET_ALLOCATED_CONFIG_LOOKBACK_MS``, matched on cluster and the job id cut from the task id. A job
name can be submitted again, so samples of an earlier submission take the newest submission's
config; ``iris.task`` carries nothing that tells submissions apart. Sampled tasks whose chips are not
known are reported apart as tasks: a job with no config row in that lookback (it may be a CPU job),
or an accelerator job whose config stores 0 chips per task.

Time series keep only buckets the range covers whole, and drop a newest bucket that ends within one
presence bin of the range end, so a part-covered bucket or samples not yet forwarded to the hub do
not read as a drop in use; the per-user totals cover the whole range. A cluster further behind on
forwarding still reads low at the right edge.

These are live scans of large tables, so the range is capped at ``FLEET_ALLOCATED_MAX_WINDOW_MS``.
"""

from config import FINELOG_HUB_CLUSTER
from dashboard_dataset import (
    DashboardDataset,
    SourceQuery,
    bounded_bucket_ms,
    validate_configured_clusters,
    validate_values,
)
from node_observability import NODE_IDENTITY_MAX_LENGTH
from vllm_observability import sql_string, sql_values

# 6 h windows took 2.1-2.9 s on the hub (2026-11-30); a full day took 11.5 s or passed 20 s.
_MS_PER_HOUR = 3_600_000
FLEET_ALLOCATED_MAX_WINDOW_MS = 6 * _MS_PER_HOUR
# A job's config is written once, at submit; a job submitted earlier than this counts as unknown.
FLEET_ALLOCATED_CONFIG_LOOKBACK_MS = 14 * 24 * 60 * 60 * 1000
# GCP workers sample every 5 s and the CoreWeave node agent about every 60.7 s, so a 1-minute bin
# can miss a CoreWeave sample; every 2-minute bin of a running attempt holds at least one.
FLEET_ALLOCATED_PRESENCE_BIN_MS = 2 * 60 * 1000
FLEET_ALLOCATED_MAX_POINTS = 360
# One row per bucket, cluster, accelerator type, band and user: 1,766 rows over 6 h at 5-minute buckets.
FLEET_ALLOCATED_MAX_SOURCE_ROWS = 100_000
FLEET_ALLOCATED_MAX_RESULT_ROWS = 100_000
FLEET_ALLOCATED_TOP_USERS = 10
_MAX_WINDOW_ERROR = (
    f"the live allocated-accelerator range must not exceed {FLEET_ALLOCATED_MAX_WINDOW_MS // _MS_PER_HOUR} hours"
)

# Chip generation by accelerator type. A GPU type names its generation; a TPU type names a slice,
# whose generation is the part before the first '-'. Any other type is shown as "other".
GPU_GENERATIONS = ("A100", "B200", "GB200", "H100", "H200")
TPU_GENERATIONS = {"v4": "v4", "v5litepod": "v5e", "v5p": "v5p", "v6e": "v6e"}
OTHER_GENERATION = "other"
# Users outside the top FLEET_ALLOCATED_TOP_USERS by chip-hours.
OTHER_USERS = "others"
GPU_KIND = "gpu"
TPU_KIND = "tpu"
# A band or owner the config and job rows did not give.
UNKNOWN = "unknown"
GENERATIONS = (*GPU_GENERATIONS, *dict.fromkeys(TPU_GENERATIONS.values()), OTHER_GENERATION)

_JOB_KEY = '"cluster", job_id'
_BIN_HOURS = FLEET_ALLOCATED_PRESENCE_BIN_MS / _MS_PER_HOUR
# iris.task rows the hub's own cluster writes carry an empty cluster; the controller rows name it.
_ROW_CLUSTER = f"COALESCE(NULLIF(\"cluster\", ''), {sql_string(FINELOG_HUB_CLUSTER)})"


def _generation_sql() -> str:
    """Map an accelerator kind and type to its chip generation in DuckDB."""
    tpu = " ".join(
        f"WHEN split_part(accelerator_type, '-', 1) = {sql_string(prefix)} THEN {sql_string(name)}"
        for prefix, name in TPU_GENERATIONS.items()
    )
    return (
        f"CASE WHEN accelerator_kind = {sql_string(GPU_KIND)} AND accelerator_type IN "
        f"({sql_values(GPU_GENERATIONS)}) THEN accelerator_type "
        f"WHEN accelerator_kind = {sql_string(TPU_KIND)} THEN CASE {tpu} ELSE {sql_string(OTHER_GENERATION)} END "
        f"ELSE {sql_string(OTHER_GENERATION)} END"
    )


def _validate_scope(clusters: tuple[str, ...], generations: tuple[str, ...]) -> None:
    validate_configured_clusters(clusters, max_length=NODE_IDENTITY_MAX_LENGTH)
    validate_values("generations", generations, max_values=len(GENERATIONS), max_length=NODE_IDENTITY_MAX_LENGTH)
    unknown = sorted(set(generations) - set(GENERATIONS))
    if unknown:
        raise ValueError(f"unknown generations {unknown}; configured: {list(GENERATIONS)}")


def _newest(table: str, key: str, columns: str, where: str) -> str:
    """Each key's newest row of a controller table among the rows ``where`` selects."""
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


def _config_lookback(start_ms: int, end_ms: int) -> str:
    return (
        f"ts >= to_timestamp_millis({start_ms - FLEET_ALLOCATED_CONFIG_LOOKBACK_MS}) "
        f"AND ts < to_timestamp_millis({end_ms})"
    )


def _job_and_presence_ctes(clusters: tuple[str, ...], start_ms: int, end_ms: int) -> str:
    """CTEs ``cfg`` and ``owner`` (each job's newest config and owner) and ``present`` (sampled tasks per bin)."""
    lookback = _config_lookback(start_ms, end_ms)
    return f"""cfg AS ({_newest("iris.controller_db__job_config", _JOB_KEY,
                      "accelerator_kind, accelerator_type, accelerators_per_task, priority_band", lookback)}),
owner AS ({_newest("iris.controller_db__jobs", _JOB_KEY, "user_id", lookback)}),
present AS (
    SELECT DISTINCT {_ROW_CLUSTER} AS "cluster",
           regexp_replace(task_id, '/[^/]+$', '') AS job_id, task_id, attempt_id,
           date_bin(INTERVAL '{FLEET_ALLOCATED_PRESENCE_BIN_MS} milliseconds', ts) AS presence_bin
    FROM "iris.task"
    WHERE ts >= to_timestamp_millis({start_ms}) AND ts < to_timestamp_millis({end_ms})
      AND {_ROW_CLUSTER} IN ({sql_values(clusters)})
)"""


def fleet_allocated_dataset(
    clusters: tuple[str, ...],
    generations: tuple[str, ...],
    start_ms: int,
    end_ms: int,
    requested_bucket_ms: int,
) -> DashboardDataset:
    """Build the fleet's allocated chip-hours source and its band, user and unknown views."""
    _validate_scope(clusters, generations)
    bucket_ms = bounded_bucket_ms(
        start_ms,
        end_ms,
        requested_bucket_ms,
        max_window_ms=FLEET_ALLOCATED_MAX_WINDOW_MS,
        max_window_error=_MAX_WINDOW_ERROR,
        min_bucket_ms=FLEET_ALLOCATED_PRESENCE_BIN_MS,
        max_points=FLEET_ALLOCATED_MAX_POINTS,
    )
    # Whole presence bins per bucket, so every bucket counts the same span.
    bucket_ms = max(FLEET_ALLOCATED_PRESENCE_BIN_MS, bucket_ms - bucket_ms % FLEET_ALLOCATED_PRESENCE_BIN_MS)
    allocated_sql = f"""
WITH {_job_and_presence_ctes(clusters, start_ms, end_ms)}
SELECT date_bin(INTERVAL '{bucket_ms} milliseconds', p.presence_bin) AS bucket, p."cluster",
       c.job_id IS NULL OR COALESCE(c.accelerators_per_task, 0) = 0 AS unknown_chips,
       c.accelerator_kind, c.accelerator_type, c.priority_band, o.user_id,
       SUM(COALESCE(c.accelerators_per_task, 0)) * {_BIN_HOURS} AS chip_hours,
       COUNT(*) * {_BIN_HOURS} AS task_hours
FROM present p LEFT JOIN cfg c USING ({_JOB_KEY}) LEFT JOIN owner o USING ({_JOB_KEY})
WHERE c.job_id IS NULL OR c.accelerators_per_task > 0 OR c.accelerator_kind IN ({sql_values((GPU_KIND, TPU_KIND))})
GROUP BY 1, 2, 3, 4, 5, 6, 7
"""
    configured = f"""
SELECT bucket, {_generation_sql()} AS generation,
       lower(replace(COALESCE(priority_band, {sql_string(UNKNOWN)}), 'PRIORITY_BAND_', '')) AS band,
       COALESCE(user_id, {sql_string(UNKNOWN)}) AS user_id, chip_hours
FROM allocated WHERE NOT unknown_chips"""
    selected = f"SELECT * FROM ({configured}) WHERE generation IN ({sql_values(generations)})"
    # Time series show the mean chips allocated in each bucket, which does not change with the bucket width.
    chips_allocated = f"sum(chip_hours) / {bucket_ms / _MS_PER_HOUR}"
    first_whole = -(-start_ms // bucket_ms) * bucket_ms
    # The newest bucket must also end a presence bin before the range does: samples near the end of a
    # live range may not have reached the hub yet, and would draw a drop.
    last_whole = (end_ms - FLEET_ALLOCATED_PRESENCE_BIN_MS) // bucket_ms * bucket_ms - bucket_ms
    whole = f"bucket >= epoch_ms({first_whole}) AND bucket <= epoch_ms({last_whole})"
    return DashboardDataset(
        name="fleet allocated",
        # Generations filter only the local views; the source query's SQL, which the bridge caches
        # the hub result under, is the same for every selection.
        cache_key=(tuple(sorted(clusters)), tuple(sorted(generations)), start_ms, end_ms, bucket_ms),
        sources=(SourceQuery("allocated", allocated_sql, FLEET_ALLOCATED_MAX_SOURCE_ROWS),),
        setup_sql=(),
        views={
            "by_band": (
                f"SELECT bucket, band, {chips_allocated} AS chips_allocated FROM ({selected}) WHERE {whole} "
                "GROUP BY 1, 2 ORDER BY 1, 2"
            ),
            "by_generation": (
                f"SELECT bucket, generation, {chips_allocated} AS chips_allocated FROM ({selected}) WHERE {whole} "
                "GROUP BY 1, 2 ORDER BY 1, 2"
            ),
            "by_user": (
                f"""
SELECT bucket, user_id, {chips_allocated} AS chips_allocated
FROM ({_with_top_users(selected)}) WHERE {whole} GROUP BY 1, 2 ORDER BY 1, 2"""
            ),
            "user_totals": (
                f"""
SELECT user_id, generation, band, sum(chip_hours) AS chip_hours
FROM ({selected}) GROUP BY 1, 2, 3 ORDER BY chip_hours DESC, 1, 2, 3"""
            ),
            "unknown": (
                f"SELECT bucket, sum(task_hours) / {bucket_ms / _MS_PER_HOUR} AS tasks FROM allocated "
                f"WHERE unknown_chips AND {whole} GROUP BY 1 ORDER BY 1"
            ),
        },
        max_result_rows=FLEET_ALLOCATED_MAX_RESULT_ROWS,
    )
