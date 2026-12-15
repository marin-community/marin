# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bounded reads of SkyRL telemetry and driver timing facts."""

import re
from collections.abc import Callable
from dataclasses import dataclass

from finelog.client.log_client import LOG_NAMESPACE
from iris.cluster.stats.tables import CONTROLLER_TASK_ATTEMPT_NAMESPACE

from .query_contract import (
    BATCH_POINTS,
    COUNTER_MARGIN_MS,
    CUMULATIVE_NAMES,
    CUMULATIVE_PAIRS,
    DETAIL_NAMES,
    DETAIL_SIGNALS,
    DISPATCH_DETAIL_CARD,
    DISPATCH_WAITS,
    DRIVER_MARKERS,
    MAX_SCRAPE_SKEW_MS,
    OPTIMIZER_EVENT,
    OPTIMIZER_MARKER,
    OVERVIEW_NAMES,
    OVERVIEW_SIGNALS,
    PHASE_EVENTS,
    PHASE_WINDOW_EVENT,
    ROLLOUT_BUCKETS,
    ROLLOUT_CARD,
    ROLLOUT_GROUP_EVENT,
    SNAPSHOT_NAMES,
    SPAN_LOOKAHEAD_MS,
    RolloutBucketSignal,
)

NAMESPACE = "telemetry_v1.marinskyrl"
CHOICE_LIMIT = 8
DRIVER_LIMIT = 4096
ARCHIVE_MATCH_LIMIT = 16
ROLLOUT_CATALOG = "marin.rollout_runs"
ARCHIVE_LOG_MARKER = "[rl-iris] Run records: "
ARCHIVE_JOB_MARKER = "[rl-iris] Job:"
TASK_ZERO_SUFFIX = "/0:"
SETTINGS_LIMIT = 64
PAGE_ROWS = 24_000
PHASES_VIEW = "phases"

_CLUSTER = "coalesce(nullif(cluster, ''), 'local')"
_JOB = "coalesce(job_id, '')"
_IRIS_PREFIX = "iris:"
_UID = rf"{_IRIS_PREFIX}[a-zA-Z0-9_.-]+"
_UID_PATTERN = re.compile(_UID)
_RUN_LINK = re.compile(rf"([a-z0-9-]+)@({_UID})(?:@(.*))?")
_SERVICE_FILTER = "service = 'marinskyrl'"
CONFIG_EVENT = "async_run_configuration"
CAPACITY_EVENT = "rollout_capacity"
TRAINING_METRIC_EVENT = "training_metric_value"
GPU_METRICS = {
    "async/performance/configured_inference_gpus": "inferenceGpus",
    "async/performance/configured_policy_gpus": "policyGpus",
}
GRADING_METRICS = {"eval/all/timing/grading/mean", "eval/all/outcome/graded", "generate/outcome/graded"}
_CONTROLLER = "json_get(attributes_json, 'role') = 'controller'"
_LIFECYCLE_EVENT = "lifecycle"
_TERMINAL_EVENT = "terminal"
BUFFER_EVENT = "rollout_buffer_snapshot"
ROLLING_POLICY = "    batch_policy: rolling"
FAMILY_HEADER = "    groups_per_family:"
_START = f"name = '{_LIFECYCLE_EVENT}' AND {_CONTROLLER} AND json_get(body_json, 'state') = 'started'"
_END = f"name = '{_TERMINAL_EVENT}' AND {_CONTROLLER}"
_SOURCE_FIELDS = ("region", "node_name", "process_index", "resource_attributes_json")
_ENGINE = ", ".join(_SOURCE_FIELDS)
_ROLLOUT_CALL = "rollout_call"
_STARTED = "try_cast(json_get(body_json, 'started_unix_ms') AS BIGINT)"
_FINISHED = "try_cast(json_get(body_json, 'finished_unix_ms') AS BIGINT)"
_BATCH_WAIT = f"name = '{PHASE_WINDOW_EVENT}' AND json_get(attributes_json, 'phase') = 'rollout_wait'"


@dataclass(frozen=True)
class Window:
    start: int
    end: int

    def as_dict(self) -> dict[str, int]:
        return {"from": self.start, "to": self.end}


@dataclass(frozen=True)
class Execution:
    cluster: str
    uid: str
    job: str

    @property
    def link_id(self) -> str:
        return f"{self.cluster}@{self.uid}@{self.job}"

    @property
    def predicate(self) -> str:
        cluster_column = _CLUSTER if self.cluster == "local" else "cluster"
        job_column = "job_id" if self.job else _JOB
        return (
            f"{cluster_column} = {_literal(self.cluster)} AND execution_uid = {_literal(self.uid)}"
            f" AND {job_column} = {_literal(self.job)}"
        )

    @classmethod
    def from_link_id(cls, run: str) -> "Execution | None":
        if match := _RUN_LINK.fullmatch(run):
            cluster, uid, job = match.groups()
            if job is not None:
                return cls(cluster, uid, job)
        return None


def _cursor_sql(after: tuple[int, int] | None) -> str:
    if after is None:
        return ""
    timestamp, seq = after
    return f"AND (timestamp_ms > {timestamp} OR (timestamp_ms = {timestamp} AND seq > {seq}))"


def _literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _run_predicate(run: str) -> str:
    if execution := Execution.from_link_id(run):
        return execution.predicate
    if match := _RUN_LINK.fullmatch(run):
        cluster, uid, _ = match.groups()
        return f"{_CLUSTER} = {_literal(cluster)} AND execution_uid = {_literal(uid)}"
    if _UID_PATTERN.fullmatch(run):
        return f"execution_uid = {_literal(run)}"
    return f"(run_id = {_literal(run)} OR job_id = {_literal(run)})"


def is_execution_id(run: str) -> bool:
    return _UID_PATTERN.fullmatch(run) is not None or _RUN_LINK.fullmatch(run) is not None


def attempt_bounds_sql(run: str, search: Window) -> str:
    link = _RUN_LINK.fullmatch(run)
    uid = link[2] if link else run
    return f"""
SELECT CAST(EXTRACT(EPOCH FROM min(started_at)) * 1000 AS BIGINT) AS start_ms,
       CAST(EXTRACT(EPOCH FROM max(finished_at)) * 1000 AS BIGINT) AS end_ms
FROM "{CONTROLLER_TASK_ATTEMPT_NAMESPACE}"
WHERE attempt_uid = {_literal(uid.removeprefix(_IRIS_PREFIX))}
  AND ts >= to_timestamp_millis({search.start}) AND ts < to_timestamp_millis({search.end})"""


def _execution_bounds_sql(run: str, search: Window, predicate: str) -> str:
    return f"""
SELECT {_CLUSTER} AS cluster, execution_uid, {_JOB} AS job_id, min(run_id) AS run_id,
       min(timestamp_ms) AS first_ms, max(timestamp_ms) AS last_ms,
       min(CASE WHEN {_START} THEN timestamp_ms END) AS start_ms,
       max(CASE WHEN {_END} THEN timestamp_ms END) AS end_ms
FROM "{NAMESPACE}"
WHERE timestamp_ms >= {search.start} AND timestamp_ms < {search.end} AND {_SERVICE_FILTER}
  AND execution_uid IS NOT NULL AND execution_uid <> ''
  AND ({_run_predicate(run)})
  AND {predicate}
GROUP BY {_CLUSTER}, execution_uid, {_JOB}
ORDER BY last_ms DESC LIMIT {CHOICE_LIMIT + 1}"""


def lifecycle_sql(run: str, search: Window) -> str:
    names = _names((_LIFECYCLE_EVENT, _TERMINAL_EVENT))
    return _execution_bounds_sql(run, search, f"name IN ({names}) AND (({_START}) OR ({_END}))")


def activity_sql(run: str, search: Window) -> str:
    markers = (
        CONFIG_EVENT,
        CAPACITY_EVENT,
        PHASE_WINDOW_EVENT,
        "rollout_queue_depth",
        *DETAIL_NAMES["generation"],
        TRAINING_METRIC_EVENT,
        "weight_sync_completed",
        "work_completed",
    )
    names = _names(markers)
    candidates = _names((_LIFECYCLE_EVENT, _TERMINAL_EVENT, *markers))
    return _execution_bounds_sql(
        run, search, f"name IN ({candidates}) AND (name IN ({names}) OR ({_START}) OR ({_END}))"
    )


def telemetry_sql(
    execution: Execution, visible: Window, *, card: str | None, limit: int, after: tuple[int, int] | None
) -> str:
    timing = any(name in DETAIL_NAMES.get(card, ()) for name in CUMULATIVE_PAIRS) if card else False
    margin = COUNTER_MARGIN_MS + (MAX_SCRAPE_SKEW_MS if timing else 0)
    start = visible.start - margin
    end = visible.end + margin
    if card is None or card == PHASES_VIEW:
        phases = _names(PHASE_EVENTS)
        names = _names((*PHASE_EVENTS, OPTIMIZER_EVENT) if card == PHASES_VIEW else OVERVIEW_NAMES)
        signals = OPTIMIZER_MARKER if card == PHASES_VIEW else OVERVIEW_SIGNALS
        samples = f"""name IN ({names})
  AND (name IN ({phases}) OR (timestamp_ms < {end} AND ({signals})))"""
        end = visible.end + SPAN_LOOKAHEAD_MS
    elif card in (ROLLOUT_CARD, DISPATCH_DETAIL_CARD):
        names = (*DETAIL_NAMES[card], _ROLLOUT_CALL, ROLLOUT_GROUP_EVENT)
        before_end = f"name = '{ROLLOUT_GROUP_EVENT}'"
        spans = f"name = '{_ROLLOUT_CALL}' OR ({DISPATCH_WAITS})"
        if card == ROLLOUT_CARD:
            names = (*names, PHASE_WINDOW_EVENT)
            before_end += f" OR ({DETAIL_SIGNALS[card]})"
            spans += f" OR ({_BATCH_WAIT})"
        names_sql = _names(tuple(dict.fromkeys(names)))
        samples = f"name IN ({names_sql}) AND ({spans} OR (timestamp_ms < {end} AND ({before_end})))"
        end = visible.end + SPAN_LOOKAHEAD_MS
    else:
        samples = f"({DETAIL_SIGNALS[card]})"
    if after is not None:
        start = after[0]
    return f"""
SELECT cluster, service, run_id, execution_uid, job_id, region, node_name, process_index, seq,
       timestamp_ms, name, value, body_json, attributes_json, resource_attributes_json
FROM "{NAMESPACE}"
WHERE timestamp_ms >= {start} AND timestamp_ms < {end} AND {_SERVICE_FILTER}
  {_cursor_sql(after)}
  AND ({execution.predicate})
  AND {samples}
ORDER BY timestamp_ms, seq LIMIT {limit}"""


def _names(names: tuple[str, ...]) -> str:
    return ", ".join(map(_literal, names))


def settings_sql(execution: Execution, window: Window) -> str:
    """Reduce repeated settings snapshots to one result per setting."""
    metrics = _names((*GPU_METRICS.keys(), *sorted(GRADING_METRICS)))
    return f"""
SELECT name, json_get(attributes_json, 'metric') AS metric,
       MIN(value) AS min_value, MAX(value) AS max_value,
       MIN(CASE WHEN name = '{CONFIG_EVENT}' THEN coalesce(body_json, '') END) AS configuration,
       COUNT(DISTINCT CASE WHEN name = '{CONFIG_EVENT}' THEN coalesce(body_json, '') END) AS configurations
FROM "{NAMESPACE}"
WHERE timestamp_ms >= {window.start - COUNTER_MARGIN_MS} AND timestamp_ms < {window.end + COUNTER_MARGIN_MS}
  AND {_SERVICE_FILTER} AND ({execution.predicate})
  AND name IN ('{CONFIG_EVENT}', '{CAPACITY_EVENT}', '{TRAINING_METRIC_EVENT}')
  AND (name IN ('{CONFIG_EVENT}', '{CAPACITY_EVENT}') OR json_get(attributes_json, 'metric') IN ({metrics}))
GROUP BY name, metric"""


def _rollout_concurrency_select(visible: Window, bucket_ms: int) -> str:
    centers = ", ".join(
        f"({start}, {(start + min(start + bucket_ms, visible.end)) // 2})"
        for start in range(visible.start, visible.end, bucket_ms)
    )
    return f"""
SELECT point_ms, 'activeAttempts' AS name, NULL AS reason, COUNT(*) AS value, 1 AS samples
FROM (VALUES {centers}) AS centers(point_ms, midpoint)
JOIN attempts ON started_ms <= midpoint AND finished_ms > midpoint
GROUP BY point_ms
UNION ALL
SELECT MIN(started_ms), 'attemptCoverage', NULL, MAX(finished_ms), 1
FROM attempts WHERE started_ms < finished_ms
HAVING COUNT(*) > 0"""


def _rollout_batch_select(scope: str, page: Window, visible: Window) -> str:
    # A wait can finish on a later page. Emit each page's contribution at its batch finish time.
    source_join = " AND ".join(f"(readings.{field} IS NOT DISTINCT FROM waits.{field})" for field in _SOURCE_FIELDS)
    series_case = " ".join(f"WHEN {predicate} THEN {_literal(series)}" for series, predicate in BATCH_POINTS)
    filters = " OR ".join(predicate for _, predicate in BATCH_POINTS)
    return f"""
SELECT waits.finished_ms AS point_ms, CASE {series_case} END AS name,
       waits.step AS reason, SUM(value) AS value, 1 AS samples
FROM readings JOIN (
    SELECT DISTINCT {_STARTED} AS started_ms, {_FINISHED} AS finished_ms,
           json_get(attributes_json, 'step') AS step, {_ENGINE}
    {scope}
      AND timestamp_ms >= {page.start} AND timestamp_ms < {visible.end + COUNTER_MARGIN_MS}
      AND {_BATCH_WAIT} AND json_get(attributes_json, 'outcome') = 'success'
) AS waits ON ({source_join})
  AND json_get(readings.attributes_json, 'step') = waits.step
  AND readings.timestamp_ms BETWEEN waits.started_ms AND waits.finished_ms
WHERE ({filters}) AND readings.timestamp_ms < {page.end}
  AND waits.started_ms >= {visible.start} AND waits.finished_ms < {visible.end}
GROUP BY waits.finished_ms, CASE {series_case} END, waits.step"""


def rollout_summary_sql(execution: Execution, page: Window, visible: Window, bucket_ms: int) -> str:
    """Count rollout events and summarize measurements for one page."""
    names = _names(DETAIL_NAMES[ROLLOUT_CARD])
    scope = f'FROM "{NAMESPACE}" WHERE {_SERVICE_FILTER} AND ({execution.predicate})'
    samples = ", ".join(f"({_literal(field.series)}, {_literal(field.event)})" for field in ROLLOUT_BUCKETS)
    # A completion record belongs to one page. Its span can contribute to earlier buckets.
    read_end = page.end + SPAN_LOOKAHEAD_MS if page.end == visible.end else page.end

    def sample_field(expression: Callable[[RolloutBucketSignal], str]) -> str:
        cases = " ".join(f"WHEN {_literal(field.series)} THEN {expression(field)}" for field in ROLLOUT_BUCKETS)
        return f"CASE series {cases} END"

    return f"""
WITH readings AS (
    SELECT name, timestamp_ms, seq, value, attributes_json, body_json, {_ENGINE}
    {scope}
      AND timestamp_ms >= {page.start} AND timestamp_ms < {read_end}
      AND name IN ({names})
      AND (timestamp_ms < {page.end} OR name = '{_ROLLOUT_CALL}')
), attempts AS (
    SELECT {_STARTED} AS started_ms, {_FINISHED} AS finished_ms
    FROM readings WHERE name = '{_ROLLOUT_CALL}'
), samples AS (
    SELECT series, {sample_field(lambda field: field.time)} AS measured_ms,
           {sample_field(lambda field: field.value)} AS measurement,
           {sample_field(lambda field: field.reason)} AS reason, seq,
           {sample_field(lambda field: _literal(field.aggregate))} AS aggregate
    FROM readings JOIN (VALUES {samples}) AS signal(series, event) ON name = event
    WHERE {sample_field(lambda field: field.predicate)}
), buckets AS (
    SELECT measured_ms - (measured_ms - {visible.start}) % {bucket_ms} AS point_ms,
           series, reason, aggregate, measurement, measured_ms, seq
    FROM samples
    WHERE measured_ms >= {visible.start} AND measured_ms < {visible.end} AND measurement IS NOT NULL
)
SELECT point_ms, series AS name, reason,
       CASE aggregate WHEN 'sum' THEN SUM(measurement)
            WHEN 'last' THEN FIRST_VALUE(measurement ORDER BY measured_ms DESC, seq DESC)
            ELSE AVG(measurement) END AS value, COUNT(*) AS samples
FROM buckets GROUP BY point_ms, series, reason, aggregate
UNION ALL {_rollout_concurrency_select(visible, bucket_ms)}
UNION ALL {_rollout_batch_select(scope, page, visible)}
ORDER BY point_ms, name, reason"""


def _histogram_scrapes(means: dict[str, str]) -> str:
    count_names = _names(tuple(means.values()))
    histogram_names = _names((*means, *means.values()))
    pairs = " ".join(f"WHEN {_literal(count)} THEN {_literal(total)}" for total, count in means.items())
    return f"""
histogram_parts AS (
    SELECT CASE name {pairs} ELSE name END AS metric, name, timestamp_ms, seq, {_ENGINE}, attributes_json, value
    FROM readings WHERE name IN ({histogram_names})
), scrape_boundaries AS (
    SELECT *, CASE WHEN timestamp_ms - LAG(timestamp_ms) OVER parts <= {MAX_SCRAPE_SKEW_MS}
                   THEN 0 ELSE 1 END AS new_scrape
    FROM histogram_parts
    WINDOW parts AS (PARTITION BY metric, {_ENGINE}, attributes_json ORDER BY timestamp_ms, seq)
), scrape_parts AS (
    SELECT *, SUM(new_scrape) OVER (
        PARTITION BY metric, {_ENGINE}, attributes_json ORDER BY timestamp_ms, seq ROWS UNBOUNDED PRECEDING
    ) AS scrape
    FROM scrape_boundaries
), histogram_samples AS (
    SELECT metric, MIN(timestamp_ms) AS timestamp_ms, {_ENGINE}, attributes_json,
           CASE WHEN COUNT(*) = 2 AND COUNT(DISTINCT name) = 2
                THEN MAX(value) FILTER (WHERE name NOT IN ({count_names})) END AS value,
           CASE WHEN COUNT(*) = 2 AND COUNT(DISTINCT name) = 2
                THEN MAX(value) FILTER (WHERE name IN ({count_names})) END AS requests
    FROM scrape_parts
    GROUP BY metric, scrape, {_ENGINE}, attributes_json
)"""


def detail_summary_sql(execution: Execution, window: Window, card: str, bucket_ms: int) -> str:
    """Roll up fleet metrics at a bucket width of at least two counter margins."""
    names = DETAIL_NAMES[card]
    counter_names = tuple(name for name in names if name in CUMULATIVE_NAMES)
    snapshot_names = tuple(name for name in names if name in SNAPSHOT_NAMES)
    means = {name: count for name, count in CUMULATIVE_PAIRS.items() if name in names}
    margin = COUNTER_MARGIN_MS + (MAX_SCRAPE_SKEW_MS if means else 0)
    readings = f"""
WITH readings AS (
    SELECT timestamp_ms, name, value, seq, {_ENGINE}, attributes_json
    FROM "{NAMESPACE}"
    WHERE timestamp_ms >= {window.start - margin}
      AND timestamp_ms < {window.end + margin}
      AND {_SERVICE_FILTER} AND ({execution.predicate})
      AND name IN ({_names(names)}) AND ({DETAIL_SIGNALS[card]}) AND value IS NOT NULL
)"""

    snapshots = ""
    if snapshot_names:
        snapshots = f"""
SELECT bucket_start, name, reason, SUM(engine_mean) AS value,
       CAST(NULL AS DOUBLE) AS requests, COUNT(*) AS engines
FROM (
    SELECT timestamp_ms - (timestamp_ms - {window.start}) % {bucket_ms} AS bucket_start,
           name, json_get(attributes_json, 'reason') AS reason, AVG(value) AS engine_mean
    FROM readings
    WHERE timestamp_ms >= {window.start} AND timestamp_ms < {window.end}
      AND name IN ({_names(snapshot_names)})
    GROUP BY bucket_start, name, reason, {_ENGINE},
             json_get(attributes_json, 'engine'), json_get(attributes_json, 'engine_index'),
             json_get(attributes_json, 'model_name')
) AS engine_snapshots
GROUP BY bucket_start, name, reason"""

    if not counter_names:
        return f"{readings}\n{snapshots}\nORDER BY bucket_start, name, reason"

    samples = []
    plain_counters = _names(tuple(name for name in counter_names if name not in means and name not in means.values()))
    if plain_counters:
        samples.append(
            f"""
SELECT name AS metric, timestamp_ms, {_ENGINE}, attributes_json,
       FIRST_VALUE(value ORDER BY seq DESC) AS value, CAST(NULL AS DOUBLE) AS requests
FROM readings WHERE name IN ({plain_counters})
GROUP BY name, timestamp_ms, {_ENGINE}, attributes_json"""
        )
    needs_pair = "TRUE"
    if means:
        # Keep incomplete scrapes in the sequence so intervals cannot cross them.
        readings += "," + _histogram_scrapes(means)
        samples.append("SELECT * FROM histogram_samples")
        needs_pair = f"(metric NOT IN ({_names(tuple(means))}) OR requests >= previous_requests)"

    return f"""
{readings}, counter_samples AS (
    {" UNION ALL ".join(samples)}
), ordered AS (
    SELECT metric, timestamp_ms, value, requests,
           LAG(timestamp_ms) OVER engine AS previous_ms,
           LAG(value) OVER engine AS previous_value,
           LAG(requests) OVER engine AS previous_requests
    FROM counter_samples
    WINDOW engine AS (PARTITION BY metric, {_ENGINE}, attributes_json ORDER BY timestamp_ms)
), intervals AS (
    SELECT metric, GREATEST(previous_ms, {window.start}) AS interval_start,
           LEAST(timestamp_ms, {window.end}) AS interval_end,
           (value - previous_value) / (timestamp_ms - previous_ms) AS units_per_ms,
           (requests - previous_requests) / (timestamp_ms - previous_ms) AS requests_per_ms
    FROM ordered
    WHERE timestamp_ms - previous_ms BETWEEN 1 AND {COUNTER_MARGIN_MS}
      AND timestamp_ms > {window.start} AND previous_ms < {window.end}
      AND value >= previous_value AND {needs_pair}
), bucket_overlaps AS (
    SELECT metric, units_per_ms, requests_per_ms, interval_start, interval_end,
           interval_start - (interval_start - {window.start}) % {bucket_ms} + bucket_offset * {bucket_ms} AS bucket_start
    FROM intervals CROSS JOIN (VALUES (0), (1)) AS offsets(bucket_offset)
), contributions AS (
    SELECT *, LEAST(interval_end, bucket_start + {bucket_ms}) - GREATEST(interval_start, bucket_start) AS overlap
    FROM bucket_overlaps
)
SELECT bucket_start, metric AS name, CAST(NULL AS VARCHAR) AS reason,
       SUM(units_per_ms * overlap) AS value,
       SUM(requests_per_ms * overlap) AS requests, CAST(NULL AS BIGINT) AS engines
FROM contributions WHERE overlap > 0
GROUP BY bucket_start, metric
{"UNION ALL" + snapshots if snapshots else ""}
ORDER BY bucket_start, name, reason"""


def sampled_summary_sql(execution: Execution, windows: list[Window], card: str, slice_ms: int) -> str:
    """Build a fleet summary query for the supplied time slices."""
    # Give Finelog a separate time predicate for each slice so it can skip the gaps.
    return " UNION ALL ".join(
        f"SELECT * FROM ({detail_summary_sql(execution, window, card, slice_ms)}) AS sample_{index}"
        for index, window in enumerate(windows)
    )


def driver_sql(execution: Execution, search: Window) -> str:
    return f"""
SELECT key, epoch_ms, seq, substr(data, 1, 360) AS line
FROM "{LOG_NAMESPACE}"
WHERE epoch_ms >= {search.start} AND epoch_ms <= {search.end} AND cluster = {_literal(execution.cluster)}
  AND prefix(key, {_literal(execution.job + TASK_ZERO_SUFFIX)})
  AND ({DRIVER_MARKERS})
ORDER BY epoch_ms, seq LIMIT {DRIVER_LIMIT}"""


def rollout_catalog_sql(execution: Execution, search: Window) -> str:
    attempt_ids = f"{_literal(execution.uid)}, {_literal(execution.uid.removeprefix(_IRIS_PREFIX))}"
    uri = "CASE WHEN storage_format = 'finestore' THEN rollout_uri ELSE json_get(attributes, 'run_records_uri') END"
    return f"""
SELECT DISTINCT {uri} AS uri
FROM "{ROLLOUT_CATALOG}"
WHERE timestamp_ms >= {search.start} AND timestamp_ms < {search.end}
  AND attempt_id IN ({attempt_ids})
  AND ({uri}) IS NOT NULL
LIMIT {ARCHIVE_MATCH_LIMIT}"""


def rollout_submission_sql(execution: Execution, search: Window) -> str:
    return f"""
SELECT max(submitted_at_ms) AS submitted_ms
FROM "{CONTROLLER_TASK_ATTEMPT_NAMESPACE}"
WHERE attempt_uid = {_literal(execution.uid.removeprefix(_IRIS_PREFIX))}
  AND cluster = {_literal(execution.cluster)} AND job_id = {_literal(execution.job)}
  AND ts >= to_timestamp_millis({search.start}) AND ts < to_timestamp_millis({search.end})"""


def rollout_startup_sql(execution: Execution, search: Window) -> str:
    markers = f"contains(data, {_literal(ARCHIVE_LOG_MARKER)})"
    keys = f'prefix("key", {_literal(execution.job + TASK_ZERO_SUFFIX)})'
    coordinator = execution.job.rsplit("/", 1)[0]
    if coordinator.count("/") >= 2:
        keys += f' OR prefix("key", {_literal(coordinator + TASK_ZERO_SUFFIX)})'
        markers += f" OR contains(data, {_literal(ARCHIVE_JOB_MARKER)})"
    return f"""
SELECT "key" AS log_key, substr(data, 1, 4096) AS line
FROM "{LOG_NAMESPACE}"
WHERE epoch_ms >= {search.start} AND epoch_ms < {search.end}
  AND cluster = {_literal(execution.cluster)} AND ({keys}) AND ({markers})
ORDER BY epoch_ms, seq LIMIT {ARCHIVE_MATCH_LIMIT}"""


def buffer_sql(execution: Execution, window: Window, limit: int, after: tuple[int, int] | None) -> str:
    """Page by publication time. A wait snapshot can arrive after a periodic sample."""
    return f"""
SELECT timestamp_ms, seq, name = '{_TERMINAL_EVENT}' AS ended, body_json
FROM "{NAMESPACE}"
WHERE timestamp_ms >= {window.start} AND timestamp_ms < {window.end}
  AND {_SERVICE_FILTER} AND ({execution.predicate}) AND (name = '{BUFFER_EVENT}' OR ({_END})) {_cursor_sql(after)}
ORDER BY timestamp_ms, seq LIMIT {limit}"""


def buffer_settings_sql(execution: Execution, window: Window, limit: int) -> str:
    """Read only scalar settings and the family section of the driver startup log."""
    setting = "^ ( (n_samples_per_prompt|train_batch_size)|   max_staleness_steps|     [a-zA-Z0-9_-]+): [0-9]+$"
    return f"""
SELECT substr(data, 1, 160) AS line
FROM "{LOG_NAMESPACE}"
WHERE epoch_ms >= {window.start} AND epoch_ms < {window.end}
  AND cluster = {_literal(execution.cluster)} AND prefix(key, {_literal(execution.job + TASK_ZERO_SUFFIX)})
  AND (data IN ({_literal(FAMILY_HEADER)}, {_literal(ROLLING_POLICY)})
       OR regexp_like(data, '{setting}'))
ORDER BY epoch_ms, seq LIMIT {limit}"""


def buffer_history_sql(execution: Execution, window: Window, limit: int) -> str:
    """Read the batch chosen by the trainer and successful waits for older runs."""
    return f"""
SELECT timestamp_ms, seq, name, attributes_json, body_json
FROM "{NAMESPACE}"
WHERE timestamp_ms >= {window.start} AND timestamp_ms < {window.end}
  AND {_SERVICE_FILTER} AND ({execution.predicate})
  AND (name = 'rollout_group_disposition' OR ({_BATCH_WAIT} AND json_get(attributes_json, 'outcome') = 'success'))
ORDER BY timestamp_ms, seq LIMIT {limit}"""
