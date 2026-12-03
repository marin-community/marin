# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Load and served volume for standing vLLM serves, compared across jobs.

One scan of ``telemetry_v1.vllm`` reduces each job's samples to per-bucket
counter deltas and gauge statistics. A second, small source reads each job's
accelerator request from the Iris controller mirror so the summary can divide
served tokens by accelerator-hours.
"""

from dashboard_dataset import DashboardDataset, SourceQuery, bounded_bucket_ms, validate_values
from vllm_observability import VLLM_SCRAPE_INTERVAL_MS, sql_values

SERVING_MAX_WINDOW_MS = 7 * 24 * 60 * 60 * 1000
SERVING_MAX_POINTS = 360
SERVING_MIN_BUCKET_MS = VLLM_SCRAPE_INTERVAL_MS
SERVING_MAX_JOBS = 32
SERVING_MAX_IDENTITY_LENGTH = 512
SERVING_MAX_BUCKET_ROWS = SERVING_MAX_JOBS * SERVING_MAX_POINTS
SERVING_MAX_RESULT_ROWS = 50_000
# One lookback scrape gives the first in-window sample a predecessor to diff against.
SERVING_COUNTER_LOOKBACK_MS = 3 * VLLM_SCRAPE_INTERVAL_MS

_COUNTERS = (
    "generation_tokens_total",
    "prompt_tokens_total",
    "request_success_total",
    "prefix_cache_hits_total",
    "prefix_cache_queries_total",
)
_GAUGES = ("num_requests_running", "num_requests_waiting", "kv_cache_usage_perc")
# vLLM labels request_success_total by finished_reason; these two are completed answers.
_COMPLETED_REASONS = ("stop", "length")

TREND_VIEWS = {
    "generation_tokens_per_second": "1000.0 * SUM(generation_tokens) / {bucket_ms}",
    "prompt_tokens_per_second": "1000.0 * SUM(prompt_tokens) / {bucket_ms}",
    "requests_per_minute": "60000.0 * SUM(finished_requests) / {bucket_ms}",
    "busy_percent": "100.0 * SUM(busy_samples) / NULLIF(SUM(running_samples), 0)",
    "mean_running": "SUM(running_sum) / NULLIF(SUM(running_samples), 0)",
    "mean_waiting": "SUM(waiting_sum) / NULLIF(SUM(waiting_samples), 0)",
    "kv_cache_percent": "100.0 * SUM(kv_sum) / NULLIF(SUM(kv_samples), 0)",
}


def serving_overview_dataset(
    jobs: tuple[str, ...], start_ms: int, end_ms: int, requested_bucket_ms: int
) -> DashboardDataset:
    """Build the per-job bucket source, the accelerator source, and their fixed views."""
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
    bucket = f"{start_ms} + (timestamp_ms - {start_ms}) - (timestamp_ms - {start_ms}) % {bucket_ms}"
    completed = sql_values(_COMPLETED_REASONS)

    # Counters are cumulative snapshots per series. A negative step is a process
    # restart, so the new value is the whole increment since the restart.
    buckets_sql = f"""
WITH samples AS (
    SELECT job_id, name, timestamp_ms, value,
           json_get(attributes_json, 'finished_reason') AS finished_reason,
           value - LAG(value) OVER (
               PARTITION BY job_id, execution_uid, attributes_json, name ORDER BY timestamp_ms
           ) AS step
    FROM "telemetry_v1.vllm"
    WHERE service = 'vllm'
      AND job_id IN ({job_values})
      AND name IN ({sql_values((*_COUNTERS, *_GAUGES))})
      AND timestamp_ms >= {start_ms - SERVING_COUNTER_LOOKBACK_MS}
      AND timestamp_ms < {end_ms}
), counted AS (
    SELECT job_id, name, timestamp_ms, value, finished_reason,
           CASE WHEN step < 0 THEN value ELSE step END AS increment
    FROM samples
    WHERE timestamp_ms >= {start_ms}
)
SELECT job_id AS job,
       {bucket} AS t,
       SUM(CASE WHEN name = 'generation_tokens_total' THEN increment ELSE 0 END) AS generation_tokens,
       SUM(CASE WHEN name = 'prompt_tokens_total' THEN increment ELSE 0 END) AS prompt_tokens,
       SUM(CASE WHEN name = 'request_success_total' THEN increment ELSE 0 END) AS finished_requests,
       SUM(CASE WHEN name = 'request_success_total' AND finished_reason NOT IN ({completed})
                THEN increment ELSE 0 END) AS failed_requests,
       SUM(CASE WHEN name = 'prefix_cache_hits_total' THEN increment ELSE 0 END) AS prefix_hits,
       SUM(CASE WHEN name = 'prefix_cache_queries_total' THEN increment ELSE 0 END) AS prefix_queries,
       COUNT(CASE WHEN name = 'num_requests_running' THEN 1 END) AS running_samples,
       COUNT(CASE WHEN name = 'num_requests_running' AND value > 0 THEN 1 END) AS busy_samples,
       SUM(CASE WHEN name = 'num_requests_running' THEN value ELSE 0 END) AS running_sum,
       COUNT(CASE WHEN name = 'num_requests_waiting' THEN 1 END) AS waiting_samples,
       SUM(CASE WHEN name = 'num_requests_waiting' THEN value ELSE 0 END) AS waiting_sum,
       MAX(CASE WHEN name = 'num_requests_waiting' THEN value END) AS waiting_peak,
       COUNT(CASE WHEN name = 'kv_cache_usage_perc' THEN 1 END) AS kv_samples,
       SUM(CASE WHEN name = 'kv_cache_usage_perc' THEN value ELSE 0 END) AS kv_sum,
       MAX(CASE WHEN name = 'kv_cache_usage_perc' THEN value END) AS kv_peak,
       MIN(timestamp_ms) AS first_ms,
       MAX(timestamp_ms) AS last_ms
FROM counted
GROUP BY 1, 2
ORDER BY 1, 2
LIMIT {SERVING_MAX_BUCKET_ROWS + 1}
""".strip()

    # The controller mirror keeps one row per job state change, so take the latest.
    accelerators_sql = f"""
WITH config AS (
    SELECT job_id, accelerator_kind, accelerator_type, accelerators_per_task,
           ROW_NUMBER() OVER (PARTITION BY job_id ORDER BY ts DESC) AS rn
    FROM "iris.controller_db__job_config"
    WHERE job_id IN ({job_values})
), tasks AS (
    SELECT job_id, MAX(num_tasks) AS num_tasks
    FROM "iris.controller_db__jobs"
    WHERE job_id IN ({job_values})
    GROUP BY 1
)
SELECT config.job_id AS job, config.accelerator_kind, config.accelerator_type,
       config.accelerators_per_task * tasks.num_tasks AS accelerators
FROM config JOIN tasks ON config.job_id = tasks.job_id
WHERE config.rn = 1
ORDER BY 1
LIMIT {SERVING_MAX_JOBS + 1}
""".strip()

    # Busy counts scrapes with at least one running request, per engine series.
    # Observed hours are scrape-covered time, so a dead or silent serve accrues none.
    summary_sql = f"""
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
           COUNT(*) FILTER (WHERE running_samples > 0) AS observed_buckets,
           MAX(last_ms) AS last_ms
    FROM buckets GROUP BY 1
)
SELECT per_job.job,
       accelerators.accelerator_type,
       accelerators.accelerators,
       per_job.observed_buckets * {bucket_ms} / 3600000.0 AS observed_hours,
       per_job.finished_requests,
       per_job.failed_requests,
       per_job.prompt_tokens,
       per_job.generation_tokens,
       per_job.generation_tokens / NULLIF(per_job.observed_buckets * {bucket_ms} / 1000.0, 0)
           AS generation_tokens_per_second,
       per_job.generation_tokens
           / NULLIF(accelerators.accelerators * per_job.observed_buckets * {bucket_ms} / 3600000.0, 0)
           AS generation_tokens_per_accelerator_hour,
       100.0 * per_job.busy_samples / NULLIF(per_job.running_samples, 0) AS busy_percent,
       per_job.running_sum / NULLIF(per_job.running_samples, 0) AS mean_running,
       per_job.waiting_peak,
       100.0 * per_job.kv_peak AS kv_cache_peak_percent,
       100.0 * per_job.prefix_hits / NULLIF(per_job.prefix_queries, 0) AS prefix_hit_percent,
       ({end_ms} - per_job.last_ms) / 1000.0 AS sample_age_seconds
FROM per_job LEFT JOIN accelerators ON per_job.job = accelerators.job
ORDER BY per_job.generation_tokens DESC, per_job.job
""".strip()

    views = {"summary": summary_sql}
    for name, expression in TREND_VIEWS.items():
        views[name] = (
            f"SELECT t, job AS series, {expression.format(bucket_ms=bucket_ms)} AS value "
            f"FROM buckets GROUP BY 1, 2 ORDER BY 1, 2"
        )
    return DashboardDataset(
        name="Serving overview",
        cache_key=(jobs, start_ms, end_ms, bucket_ms),
        sources=(
            SourceQuery("buckets", buckets_sql, SERVING_MAX_BUCKET_ROWS),
            SourceQuery("accelerators", accelerators_sql, SERVING_MAX_JOBS),
        ),
        setup_sql=(),
        views=views,
        max_result_rows=SERVING_MAX_RESULT_ROWS,
    )
