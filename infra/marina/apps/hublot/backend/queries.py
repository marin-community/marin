# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bounded reads of SkyRL telemetry and driver timing facts."""

import re
from collections.abc import Callable
from dataclasses import dataclass

from .query_contract import (
    COUNTER_MARGIN_MS,
    CUMULATIVE_NAMES,
    CUMULATIVE_PAIRS,
    DETAIL_NAMES,
    DETAIL_SIGNALS,
    DISPATCH_WAITS,
    DRIVER_MARKERS,
    MAX_SCRAPE_SKEW_MS,
    OVERVIEW_NAMES,
    OVERVIEW_SIGNALS,
    ROLLOUT_BUCKETS,
    ROLLOUT_CARD,
    SNAPSHOT_NAMES,
    SPAN_LOOKAHEAD_MS,
    RolloutBucketSignal,
)

NAMESPACE = "telemetry_v1.marinskyrl"
CHOICE_LIMIT = 8
DRIVER_LIMIT = 64
PAGE_ROWS = 24_000

_CLUSTER = "coalesce(nullif(cluster, ''), 'local')"
_JOB = "coalesce(job_id, '')"
_UID = r"iris:[a-zA-Z0-9_.-]+"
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
_START = f"name = '{_LIFECYCLE_EVENT}' AND {_CONTROLLER} AND json_get(body_json, 'state') = 'started'"
_END = f"name = '{_TERMINAL_EVENT}' AND {_CONTROLLER}"
_SOURCE_FIELDS = ("region", "node_name", "process_index", "resource_attributes_json")
_ENGINE = ", ".join(_SOURCE_FIELDS)
_ROLLOUT_CALL = "rollout_call"
_STARTED = "try_cast(json_get(body_json, 'started_unix_ms') AS BIGINT)"
_FINISHED = "try_cast(json_get(body_json, 'finished_unix_ms') AS BIGINT)"
_BATCH_WAIT = "name = 'async_phase_window' AND json_get(attributes_json, 'phase') = 'rollout_wait'"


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
        "async_phase_window",
        "rollout_queue_depth",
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
    timing = card is not None and any(name in DETAIL_NAMES[card] for name in CUMULATIVE_PAIRS)
    margin = COUNTER_MARGIN_MS + (MAX_SCRAPE_SKEW_MS if timing else 0)
    start = visible.start - margin
    end = visible.end + margin
    if card is None:
        metadata_names = _names((CONFIG_EVENT, CAPACITY_EVENT))
        names = _names((*OVERVIEW_NAMES, CONFIG_EVENT, CAPACITY_EVENT))
        samples = f"""name IN ({names})
  AND (name IN ('async_phase_window', 'weight_sync_completed')
       OR (timestamp_ms < {end} AND (name IN ({metadata_names}) OR ({OVERVIEW_SIGNALS})
           OR (name = '{TRAINING_METRIC_EVENT}'
               AND json_get(attributes_json, 'metric') IN ({_names(tuple(GPU_METRICS))})))))"""
        end = visible.end + SPAN_LOOKAHEAD_MS
    elif card == ROLLOUT_CARD:
        names = _names((*DETAIL_NAMES[card], "async_phase_window"))
        samples = f"""name IN ({names}) AND (
            name = '{_ROLLOUT_CALL}' OR ({DISPATCH_WAITS})
            OR ({_BATCH_WAIT})
            OR (timestamp_ms < {end} AND ({DETAIL_SIGNALS[card]})))"""
        end = visible.end + SPAN_LOOKAHEAD_MS
    else:
        samples = f"({DETAIL_SIGNALS[card]})"
    cursor = ""
    if after is not None:
        start, seq = after
        cursor = f"AND (timestamp_ms > {start} OR (timestamp_ms = {start} AND seq > {seq}))"
    return f"""
SELECT cluster, service, run_id, execution_uid, job_id, region, node_name, process_index, seq,
       timestamp_ms, name, value, body_json, attributes_json, resource_attributes_json
FROM "{NAMESPACE}"
WHERE timestamp_ms >= {start} AND timestamp_ms < {end} AND {_SERVICE_FILTER}
  {cursor}
  AND ({execution.predicate})
  AND {samples}
ORDER BY timestamp_ms, seq LIMIT {limit}"""


def _names(names: tuple[str, ...]) -> str:
    return ", ".join(map(_literal, names))


def rollout_summary_sql(execution: Execution, page: Window, visible: Window, bucket_ms: int) -> str:
    """Count rollout events and summarize measurements for one page."""
    names = _names(DETAIL_NAMES[ROLLOUT_CARD])
    scope = f'FROM "{NAMESPACE}" WHERE {_SERVICE_FILTER} AND ({execution.predicate})'
    samples = ", ".join(f"({_literal(field.series)}, {_literal(field.event)})" for field in ROLLOUT_BUCKETS)

    def sample_field(expression: Callable[[RolloutBucketSignal], str]) -> str:
        cases = " ".join(f"WHEN {_literal(field.series)} THEN {expression(field)}" for field in ROLLOUT_BUCKETS)
        return f"CASE series {cases} END"

    centers = ", ".join(
        f"({start}, {(start + min(start + bucket_ms, page.end)) // 2})"
        for start in range(page.start, page.end, bucket_ms)
    )
    source_join = " AND ".join(f"(readings.{field} IS NOT DISTINCT FROM waits.{field})" for field in _SOURCE_FIELDS)
    return f"""
WITH readings AS (
    SELECT name, timestamp_ms, seq, value, attributes_json, body_json, {_ENGINE}
    {scope}
      AND timestamp_ms >= {page.start} AND timestamp_ms < {page.end + SPAN_LOOKAHEAD_MS}
      AND name IN ({names})
      AND (timestamp_ms < {page.end} OR name = '{_ROLLOUT_CALL}')
), samples AS (
    SELECT series, {sample_field(lambda field: field.time)} AS measured_ms,
           {sample_field(lambda field: field.value)} AS measurement,
           {sample_field(lambda field: field.reason)} AS reason, seq,
           {sample_field(lambda field: _literal(field.aggregate))} AS aggregate
    FROM readings JOIN (VALUES {samples}) AS signal(series, event) ON name = event
    WHERE {sample_field(lambda field: field.predicate)}
), buckets AS (
    SELECT measured_ms - (measured_ms - {page.start}) % {bucket_ms} AS bucket_start,
           series, reason, aggregate, measurement, measured_ms, seq
    FROM samples
    WHERE measured_ms >= {page.start} AND measured_ms < {page.end} AND measurement IS NOT NULL
), attempts AS (
    SELECT {_STARTED} AS started_ms, {_FINISHED} AS finished_ms
    FROM readings WHERE name = '{_ROLLOUT_CALL}'
), waits AS (
    SELECT {_STARTED} AS started_ms, {_FINISHED} AS finished_ms,
           json_get(attributes_json, 'step') AS step, {_ENGINE}
    {scope}
      AND timestamp_ms >= {page.start} AND timestamp_ms < {visible.end + COUNTER_MARGIN_MS}
      AND {_BATCH_WAIT} AND json_get(attributes_json, 'outcome') = 'success'
)
SELECT bucket_start, series AS name, reason,
       CASE aggregate WHEN 'sum' THEN SUM(measurement)
            WHEN 'last' THEN FIRST_VALUE(measurement ORDER BY measured_ms DESC, seq DESC)
            ELSE AVG(measurement) END AS value,
       CAST(NULL AS DOUBLE) AS requests, CAST(NULL AS BIGINT) AS engines
FROM buckets GROUP BY bucket_start, series, reason, aggregate
UNION ALL
SELECT bucket_start, 'activeAttempts' AS name, NULL AS reason, COUNT(*) AS value, NULL AS requests, NULL AS engines
FROM (VALUES {centers}) AS centers(bucket_start, midpoint)
JOIN attempts ON started_ms <= midpoint AND finished_ms > midpoint
GROUP BY bucket_start
UNION ALL
SELECT waits.finished_ms AS bucket_start,
       CASE WHEN name = 'rollout_groups' THEN 'batchGroups' ELSE 'batchTokens' END AS name,
       waits.step AS reason, SUM(value) AS value, NULL AS requests, NULL AS engines
FROM readings JOIN waits ON ({source_join})
  AND json_get(readings.attributes_json, 'step') = waits.step
  AND readings.timestamp_ms BETWEEN waits.started_ms AND waits.finished_ms
WHERE name IN ('rollout_groups', 'rollout_group_tokens') AND json_get(attributes_json, 'disposition') = 'consumed'
  AND readings.timestamp_ms < {page.end}
  AND waits.started_ms >= {visible.start} AND waits.finished_ms < {visible.end}
GROUP BY waits.finished_ms, name, waits.step
ORDER BY bucket_start, name, reason"""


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
FROM "log"
WHERE epoch_ms >= {search.start} AND epoch_ms <= {search.end} AND cluster = {_literal(execution.cluster)}
  AND prefix(key, {_literal(execution.job + '/0:')})
  AND ({DRIVER_MARKERS})
ORDER BY epoch_ms, seq LIMIT {DRIVER_LIMIT}"""
