# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Load and served volume for standing vLLM serves, compared across jobs.

One scan of ``telemetry_v1.vllm`` reduces each job's samples to per-bucket
counter increments and gauge statistics. A second, small source reads the Iris
controller mirror for each job's accelerators and the time its task attempts
held them, so the summary can divide served tokens by held chip-hours.
"""

from types import MappingProxyType

from dashboard_dataset import DashboardDataset, SourceQuery, bounded_bucket_ms, validate_values
from vllm_observability import VLLM_SCRAPE_INTERVAL_MS, sql_string, sql_values

SERVING_MAX_WINDOW_MS = 7 * 24 * 60 * 60 * 1000
SERVING_MAX_POINTS = 360
SERVING_MIN_BUCKET_MS = VLLM_SCRAPE_INTERVAL_MS
SERVING_MAX_JOBS = 32
SERVING_MAX_IDENTITY_LENGTH = 512
SERVING_MAX_BUCKET_ROWS = SERVING_MAX_JOBS * SERVING_MAX_POINTS
SERVING_MAX_RESULT_ROWS = 50_000
# Three scrape intervals before the window give each series' first in-window
# sample a predecessor to diff against, even after a missed scrape.
SERVING_COUNTER_LOOKBACK_MS = 3 * VLLM_SCRAPE_INTERVAL_MS
MS_PER_HOUR = 60 * 60 * 1000

GENERATION_TOKENS = "generation_tokens_total"
PROMPT_TOKENS = "prompt_tokens_total"
FINISHED_REQUESTS = "request_success_total"
PREFIX_HITS = "prefix_cache_hits_total"
PREFIX_QUERIES = "prefix_cache_queries_total"
RUNNING = "num_requests_running"
WAITING = "num_requests_waiting"
KV_CACHE = "kv_cache_usage_perc"
_METRIC_NAMES = (
    GENERATION_TOKENS,
    PROMPT_TOKENS,
    FINISHED_REQUESTS,
    PREFIX_HITS,
    PREFIX_QUERIES,
    RUNNING,
    WAITING,
    KV_CACHE,
)
# vLLM labels request_success_total by finished_reason; these two are completed answers.
_COMPLETED_REASONS = ("stop", "length")

TREND_VIEWS = MappingProxyType(
    {
        "generation_tokens_per_second": "1000.0 * SUM(generation_tokens) / {bucket_ms}",
        "prompt_tokens_per_second": "1000.0 * SUM(prompt_tokens) / {bucket_ms}",
        "requests_per_minute": "60000.0 * SUM(finished_requests) / {bucket_ms}",
        "busy_percent": "100.0 * SUM(busy_samples) / NULLIF(SUM(running_samples), 0)",
        "mean_running": "SUM(running_sum) / NULLIF(SUM(running_samples), 0)",
        "mean_waiting": "SUM(waiting_sum) / NULLIF(SUM(waiting_samples), 0)",
        "kv_cache_percent": "100.0 * SUM(kv_sum) / NULLIF(SUM(kv_samples), 0)",
    }
)


def _metric_sum(metric: str, expression: str = "increment") -> str:
    return f"SUM(CASE WHEN name = {sql_string(metric)} THEN {expression} ELSE 0 END)"


def _metric_count(metric: str, condition: str = "TRUE") -> str:
    return f"COUNT(CASE WHEN name = {sql_string(metric)} AND {condition} THEN 1 END)"


def _metric_max(metric: str) -> str:
    return f"MAX(CASE WHEN name = {sql_string(metric)} THEN value END)"


def _buckets_sql(job_values: str, start_ms: int, end_ms: int, bucket_ms: int) -> str:
    """Per-job, per-bucket counter increments and gauge statistics from one vLLM scan.

    Counters are cumulative snapshots per series. A negative step is a process
    restart, so the new value is the whole increment since the restart.
    """
    bucket = f"{start_ms} + (timestamp_ms - {start_ms}) - (timestamp_ms - {start_ms}) % {bucket_ms}"
    failed_increment = f"CASE WHEN finished_reason NOT IN ({sql_values(_COMPLETED_REASONS)}) THEN increment ELSE 0 END"
    return f"""
WITH samples AS (
    SELECT job_id, name, timestamp_ms, value, execution_uid, attributes_json,
           json_get(attributes_json, 'finished_reason') AS finished_reason,
           value - LAG(value) OVER (
               PARTITION BY job_id, execution_uid, attributes_json, name ORDER BY timestamp_ms
           ) AS step
    FROM "telemetry_v1.vllm"
    WHERE service = 'vllm'
      AND job_id IN ({job_values})
      AND name IN ({sql_values(_METRIC_NAMES)})
      AND timestamp_ms >= {start_ms - SERVING_COUNTER_LOOKBACK_MS}
      AND timestamp_ms < {end_ms}
), counted AS (
    SELECT job_id, name, timestamp_ms, value, finished_reason,
           CASE WHEN name = {sql_string(RUNNING)}
                THEN timestamp_ms - timestamp_ms % {VLLM_SCRAPE_INTERVAL_MS} END AS scrape_slot,
           CASE WHEN step < 0 THEN value ELSE step END AS increment
    FROM samples
    WHERE timestamp_ms >= {start_ms}
)
SELECT job_id AS job,
       {bucket} AS t,
       {_metric_sum(GENERATION_TOKENS)} AS generation_tokens,
       {_metric_sum(PROMPT_TOKENS)} AS prompt_tokens,
       {_metric_sum(FINISHED_REQUESTS)} AS finished_requests,
       {_metric_sum(FINISHED_REQUESTS, failed_increment)} AS failed_requests,
       {_metric_sum(PREFIX_HITS)} AS prefix_hits,
       {_metric_sum(PREFIX_QUERIES)} AS prefix_queries,
       {_metric_count(RUNNING)} AS running_samples,
       COUNT(DISTINCT scrape_slot) AS scrape_slots,
       {_metric_count(RUNNING, "value > 0")} AS busy_samples,
       {_metric_sum(RUNNING, "value")} AS running_sum,
       {_metric_count(WAITING)} AS waiting_samples,
       {_metric_sum(WAITING, "value")} AS waiting_sum,
       {_metric_max(WAITING)} AS waiting_peak,
       {_metric_count(KV_CACHE)} AS kv_samples,
       {_metric_sum(KV_CACHE, "value")} AS kv_sum,
       {_metric_max(KV_CACHE)} AS kv_peak,
       MAX(timestamp_ms) AS last_ms
FROM counted
GROUP BY 1, 2
ORDER BY 1, 2
LIMIT {SERVING_MAX_BUCKET_ROWS + 1}
""".strip()


def _epoch_ms(column: str) -> str:
    return f"CAST(EXTRACT(EPOCH FROM {column}) * 1000 AS BIGINT)"


def _accelerators_sql(job_values: str, start_ms: int, end_ms: int) -> str:
    """Each job's accelerators and the chip-hours its task attempts held in the window.

    Iris reuses a job id after a job ends, so every row is keyed by the
    incarnation's ``submitted_at_ms``; the mirror can repeat a config row, so
    only the latest copy per incarnation counts. The accelerator columns describe the newest
    incarnation submitted before the window ends. Held chip-hours add up every
    incarnation's attempts, each at its own accelerators per task, from assignment
    until the attempt finishes (or the window ends), clipped to the window.
    """
    held_from = f"GREATEST({_epoch_ms('created_at')}, {start_ms})"
    held_to = f"LEAST(COALESCE({_epoch_ms('finished_at')}, {end_ms}), {end_ms})"
    return f"""
WITH config_rows AS (
    SELECT job_id, submitted_at_ms, accelerator_type, accelerators_per_task,
           ROW_NUMBER() OVER (PARTITION BY job_id, submitted_at_ms ORDER BY ts DESC) AS rn
    FROM "iris.controller_db__job_config"
    WHERE job_id IN ({job_values}) AND submitted_at_ms < {end_ms}
), config AS (
    SELECT job_id, submitted_at_ms, accelerator_type, accelerators_per_task FROM config_rows WHERE rn = 1
), incarnations AS (
    SELECT job_id, submitted_at_ms, MAX(num_tasks) AS num_tasks
    FROM "iris.controller_db__jobs"
    WHERE job_id IN ({job_values}) AND submitted_at_ms < {end_ms}
    GROUP BY 1, 2
), latest_attempts AS (
    SELECT job_id, submitted_at_ms, created_at, finished_at,
           ROW_NUMBER() OVER (PARTITION BY job_id, submitted_at_ms, task_id, attempt_id ORDER BY ts DESC) AS rn
    FROM "iris.controller_db__task_attempts"
    WHERE job_id IN ({job_values}) AND submitted_at_ms < {end_ms}
), held AS (
    SELECT job_id, submitted_at_ms, SUM(GREATEST({held_to} - {held_from}, 0)) AS held_task_ms
    FROM latest_attempts
    WHERE rn = 1
    GROUP BY 1, 2
), per_incarnation AS (
    SELECT config.job_id, config.submitted_at_ms, config.accelerator_type,
           config.accelerators_per_task * incarnations.num_tasks AS accelerators,
           config.accelerators_per_task * COALESCE(held.held_task_ms, 0) / {float(MS_PER_HOUR)} AS held_chip_hours,
           ROW_NUMBER() OVER (PARTITION BY config.job_id ORDER BY config.submitted_at_ms DESC) AS newest
    FROM config
    JOIN incarnations
      ON config.job_id = incarnations.job_id AND config.submitted_at_ms = incarnations.submitted_at_ms
    LEFT JOIN held
      ON config.job_id = held.job_id AND config.submitted_at_ms = held.submitted_at_ms
)
SELECT job_id AS job,
       MAX(CASE WHEN newest = 1 THEN accelerator_type END) AS accelerator_type,
       MAX(CASE WHEN newest = 1 THEN accelerators END) AS accelerators,
       SUM(held_chip_hours) AS held_chip_hours
FROM per_incarnation
GROUP BY 1
ORDER BY 1
LIMIT {SERVING_MAX_JOBS + 1}
""".strip()


def _summary_sql(end_ms: int, bucket_ms: int) -> str:
    """One row per job: served volume over held chip-hours, beside scrape coverage.

    Observed hours are scrape-covered time: the scrape-interval slots in which
    any engine reported, so concurrent engines share a slot and sequential
    attempts each add their own. Held hours are the Iris attempts'
    chip-hours divided by the newest incarnation's chips, so a gap between held
    and observed hours is time the chips were allocated without vLLM reporting.
    """
    observed_ms = f"LEAST({bucket_ms}, scrape_slots * {VLLM_SCRAPE_INTERVAL_MS})"
    return f"""
WITH per_job AS (
    SELECT job,
           SUM(generation_tokens) AS generation_tokens,
           SUM(prompt_tokens) AS prompt_tokens,
           SUM(finished_requests) AS finished_requests,
           SUM(failed_requests) AS failed_requests,
           SUM(prefix_hits) AS prefix_hits,
           SUM(prefix_queries) AS prefix_queries,
           SUM(running_samples) AS running_samples,
           SUM(busy_samples) AS busy_samples,
           SUM(running_sum) AS running_sum,
           MAX(waiting_peak) AS waiting_peak,
           MAX(kv_peak) AS kv_peak,
           SUM({observed_ms}) / {float(MS_PER_HOUR)} AS observed_hours,
           MAX(last_ms) AS last_ms
    FROM buckets GROUP BY 1
)
SELECT per_job.job,
       accelerators.accelerator_type,
       accelerators.accelerators,
       accelerators.held_chip_hours / NULLIF(accelerators.accelerators, 0) AS held_hours,
       per_job.observed_hours,
       per_job.finished_requests,
       per_job.failed_requests,
       per_job.prompt_tokens,
       per_job.generation_tokens,
       per_job.generation_tokens / NULLIF(per_job.observed_hours * 3600.0, 0) AS generation_tokens_per_second,
       per_job.generation_tokens / NULLIF(accelerators.held_chip_hours, 0) AS generation_tokens_per_chip_hour,
       100.0 * per_job.busy_samples / NULLIF(per_job.running_samples, 0) AS busy_percent,
       per_job.running_sum / NULLIF(per_job.running_samples, 0) AS mean_running,
       per_job.waiting_peak,
       100.0 * per_job.kv_peak AS kv_cache_peak_percent,
       100.0 * per_job.prefix_hits / NULLIF(per_job.prefix_queries, 0) AS prefix_hit_percent,
       ({end_ms} - per_job.last_ms) / 1000.0 AS sample_age_seconds
FROM per_job LEFT JOIN accelerators ON per_job.job = accelerators.job
ORDER BY per_job.generation_tokens DESC, per_job.job
""".strip()


def serving_overview_dataset(
    jobs: tuple[str, ...], start_ms: int, end_ms: int, requested_bucket_ms: int
) -> DashboardDataset:
    """Build the vLLM bucket and Iris accelerator sources and their fixed views."""
    validate_values("jobs", jobs, max_values=SERVING_MAX_JOBS, max_length=SERVING_MAX_IDENTITY_LENGTH)
    bucket_ms = bounded_bucket_ms(
        start_ms,
        end_ms,
        requested_bucket_ms,
        max_window_ms=SERVING_MAX_WINDOW_MS,
        max_window_error="Serving overview range must not exceed 7 days",
        min_bucket_ms=SERVING_MIN_BUCKET_MS,
        max_points=SERVING_MAX_POINTS,
    )
    job_values = sql_values(jobs)
    views = {"summary": _summary_sql(end_ms, bucket_ms)}
    for name, expression in TREND_VIEWS.items():
        views[name] = (
            f"SELECT t, job AS series, {expression.format(bucket_ms=bucket_ms)} AS value "
            f"FROM buckets GROUP BY 1, 2 ORDER BY 1, 2"
        )
    return DashboardDataset(
        name="Serving overview",
        cache_key=(jobs, start_ms, end_ms, bucket_ms),
        sources=(
            SourceQuery("buckets", _buckets_sql(job_values, start_ms, end_ms, bucket_ms), SERVING_MAX_BUCKET_ROWS),
            SourceQuery("accelerators", _accelerators_sql(job_values, start_ms, end_ms), SERVING_MAX_JOBS),
        ),
        setup_sql=(),
        views=views,
        max_result_rows=SERVING_MAX_RESULT_ROWS,
    )
