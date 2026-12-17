# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fixed-resolution evidence, independent of the selected charts and their downsampling."""

import json
import re
from collections.abc import Callable
from typing import Any

from finelog.client.log_client import LOG_NAMESPACE

from .queries import _ENGINE, NAMESPACE, TASK_ZERO_SUFFIX, Execution, Window, _literal, _names
from .query_contract import MAX_SCRAPE_SKEW_MS

MINUTE = 60_000
FLEET_MINUTES = 15
STEP_LIMIT = 2000
SNAPSHOT_LIMIT = 1200
GAUGES = {
    "running": "num_requests_running",
    "waiting": "num_requests_waiting",
    "capacity": "num_requests_waiting_by_reason",
    "kv": "kv_cache_usage_perc",
}
COUNTERS = {
    "hits": "prefix_cache_hits_total",
    "queries": "prefix_cache_queries_total",
    "prompt": "prompt_tokens_total",
    "preemptions": "num_preemptions_total",
    "decode": "request_decode_time_seconds_sum",
    "tokens": "request_generation_tokens_sum",
}
METRICS = {
    "token_age": "async/staleness_tokens_mean",
    "group_age": "async/staleness_mean",
    "loss": "policy/loss_tokens",
    "nonzero": "rollout/nonzero_advantage_tokens",
    "core": "async/performance/core_seconds",
    "cycle": "async/performance/cycle_seconds",
    "policy": "async/performance/configured_policy_gpus",
    "inference": "async/performance/configured_inference_gpus",
}


def _scope(execution: Execution, window: Window) -> str:
    return f"""FROM "{NAMESPACE}"
    WHERE timestamp_ms >= {window.start} AND timestamp_ms < {window.end}
      AND service = 'marinskyrl' AND ({execution.predicate})"""


def _fleet(scope: str) -> str:
    # Keep source identity through differencing. A missing partner, long scrape gap or
    # counter decrease invalidates that engine's pair for this minute.
    columns = [
        f"CASE WHEN COUNT(value) FILTER (WHERE name = '{name}') >= 3 "
        f"THEN AVG(value) FILTER (WHERE name = '{name}') END AS {key}"
        for key, name in GAUGES.items()
    ]
    for key, name in COUNTERS.items():
        columns.append(
            f"""CASE WHEN COUNT(delta) FILTER (WHERE name = '{name}') >= 2
          AND COUNT(delta) FILTER (WHERE name = '{name}') = COUNT(*) FILTER (WHERE name = '{name}')
          THEN SUM(delta) FILTER (WHERE name = '{name}') END AS {key}"""
        )
    for first, second, label in (("hits", "queries", "cache_pair"), ("decode", "tokens", "decode_pair")):
        checks = []
        for expr in ("MIN(previous_time)", "MAX(timestamp_ms)", "COUNT(*)"):
            pair = [f"{expr} FILTER (WHERE name = '{COUNTERS[k]}')" for k in (first, second)]
            tolerance = 0 if expr == "COUNT(*)" else MAX_SCRAPE_SKEW_MS
            checks.append(f"ABS({pair[0]} - {pair[1]}) <= {tolerance}")
        columns.append(" AND ".join(checks) + f" AS {label}")
    partition = f"PARTITION BY {_ENGINE}, name, attributes_json ORDER BY timestamp_ms, seq"
    return f"""
WITH readings AS (
    SELECT timestamp_ms, name, value, {_ENGINE}, json_get(attributes_json,'engine') AS engine,
           json_get(attributes_json,'model_name') AS model,
           LAG(value) OVER ({partition}) AS previous_value,
           LAG(timestamp_ms) OVER ({partition}) AS previous_time
    {scope}
      AND name IN ({_names(tuple(GAUGES.values()) + tuple(COUNTERS.values()))})
      AND json_get(attributes_json,'metric_source') = 'vllm'
      AND (name <> 'num_requests_waiting_by_reason' OR json_get(attributes_json,'reason') = 'capacity')
), changes AS (
    SELECT *, timestamp_ms - timestamp_ms % {MINUTE} AS t,
           CASE WHEN value >= previous_value AND timestamp_ms - previous_time BETWEEN 1 AND 45000
                THEN value - previous_value END AS delta
    FROM readings
), engines AS (
    SELECT t, model, {_ENGINE}, engine, {", ".join(columns)}
    FROM changes GROUP BY t, model, {_ENGINE}, engine
    HAVING MAX(timestamp_ms) - MIN(timestamp_ms) >= 30000
)
SELECT t, model, COUNT(*) AS engines,
       AVG(running) AS running, MAX(waiting) AS waiting,
       COUNT(running) AS active_samples, COUNT(waiting) AS queue_samples,
       COUNT(*) FILTER (WHERE running <= 0.25 AND waiting = 0) AS idle,
       COUNT(*) FILTER (WHERE waiting >= 1) AS queued,
       COUNT(*) FILTER (WHERE kv >= 0.90 AND (capacity >= 1 OR preemptions > 0)) AS pressure,
       MAX(kv) AS kv, SUM(preemptions) AS preemptions, SUM(capacity) AS capacity,
       SUM(prompt) AS prompt, COUNT(prompt) AS inputs,
       SUM(hits) FILTER (WHERE cache_pair AND hits <= queries) AS hits,
       SUM(queries) FILTER (WHERE cache_pair AND hits <= queries) AS queries,
       COUNT(*) FILTER (WHERE cache_pair AND hits <= queries) AS pairs,
       SUM(decode) FILTER (WHERE decode_pair AND tokens > 0) AS decode,
       SUM(tokens) FILTER (WHERE decode_pair AND decode IS NOT NULL AND tokens > 0) AS tokens
FROM engines GROUP BY t, model ORDER BY t LIMIT {FLEET_MINUTES * 4 + 1}"""


def _waits(scope: str) -> str:
    columns = [
        f"AVG(value) FILTER (WHERE kind = '{kind}' AND name = 'rollout_wait_seconds') AS {kind}"
        for kind in ("env_queue", "env_exec", "model_client_await", "slot", "prompt")
    ]
    return f"""
WITH waits AS (
    SELECT timestamp_ms - timestamp_ms % {MINUTE} AS t, name, value, json_get(attributes_json,'wait') AS kind
    {scope} AND ((name = 'rollout_wait_seconds' AND json_get(attributes_json,'stat') = 'sum')
      OR (name = 'rollout_waits' AND json_get(attributes_json,'wait') = 'env_await'))
)
SELECT t, {", ".join(columns)}, COUNT(*) FILTER (WHERE kind = 'env_queue') AS attempts,
       SUM(value) FILTER (WHERE name = 'rollout_waits') AS calls
FROM waits GROUP BY t ORDER BY t LIMIT {FLEET_MINUTES + 1}"""


def _steps(scope: str) -> str:
    columns = [
        f"CASE WHEN COUNT(*) FILTER (WHERE metric = '{name}') = 1 "
        f"THEN MAX(value) FILTER (WHERE metric = '{name}') END AS {key}"
        for key, name in METRICS.items()
    ]
    return f"""
WITH facts AS (
    SELECT timestamp_ms, name, value, try_cast(json_get(attributes_json,'step') AS BIGINT) AS step,
           json_get(attributes_json,'metric') AS metric, json_get(attributes_json,'disposition') AS fate,
           try_cast(json_get(body_json,'response_tokens') AS BIGINT) AS tokens,
           try_cast(json_get(body_json,'dwell_seconds') AS DOUBLE) AS dwell_seconds
    {scope} AND (name = 'rollout_group_disposition' OR
      (name = 'training_metric_value' AND json_get(attributes_json,'metric') IN ({_names(tuple(METRICS.values()))})))
)
SELECT step, MIN(timestamp_ms) AS t, MAX(timestamp_ms) AS last_ms, {", ".join(columns)},
       AVG(dwell_seconds) FILTER (WHERE fate = 'consumed') AS dwell,
       SUM(tokens) FILTER (WHERE fate <> 'consumed') AS rejected,
       SUM(tokens) AS generated
FROM facts WHERE step IS NOT NULL GROUP BY step ORDER BY step DESC LIMIT {STEP_LIMIT + 1}"""


def nonzero_sql(execution: Execution, window: Window) -> str:
    """Return only the small scalar fragments from potentially large driver mirrors."""
    marker = "WANDB_MIRROR kind=train step="
    return f"""
SELECT key, epoch_ms, substr(data, strpos(data, '{marker}'), 68) AS header,
       substr(data, strpos(data, '"policy/loss_tokens"'), 50) AS loss,
       substr(data, strpos(data, '"rollout/nonzero_advantage_tokens"'), 64) AS nonzero
FROM "{LOG_NAMESPACE}"
WHERE epoch_ms >= {window.start} AND epoch_ms < {window.end} AND cluster = {_literal(execution.cluster)}
  AND prefix(key, {_literal(execution.job + TASK_ZERO_SUFFIX)})
  AND contains(data, '{marker}') AND contains(data, '"rollout/nonzero_advantage_tokens"')
LIMIT {STEP_LIMIT + 1}"""


def match_tokens(steps: list[dict[str, Any]], logs: list[dict[str, Any]]) -> None:
    """Only use an unambiguous driver record agreeing with the execution-scoped loss count."""
    if len(logs) > STEP_LIMIT or len({r["key"] for r in logs}) != 1:
        return
    by_step = {}
    for row in logs:
        step = re.match(r"WANDB_MIRROR kind=train step=(\d+) metrics=", row["header"])
        if step:
            n = int(step[1])
            by_step[n] = None if n in by_step else row
    for item in steps:
        log = by_step.get(item["step"])
        if not log or abs(log["epoch_ms"] - item["last_ms"]) > MINUTE or item["nonzero"] is not None:
            continue
        loss = re.match(r'"policy/loss_tokens":\s*(\d+)(?:\.0+)?[,}]', log["loss"])
        nonzero = re.match(r'"rollout/nonzero_advantage_tokens":\s*(\d+)(?:\.0+)?[,}]', log["nonzero"])
        if loss and nonzero and int(loss[1]) == item["loss"] and int(nonzero[1]) <= item["loss"]:
            item["nonzero"] = int(nonzero[1])


def evidence(read: Callable[[str, int], list[dict[str, Any]]], execution: Execution, window: Window) -> dict[str, Any]:
    # A full run may span a week. Cap even filtered trainer and snapshot scans.
    history = max(window.start, window.end - 24 * 60 * MINUTE)
    scope = _scope(execution, Window(history, window.end))
    end = window.end // MINUTE * MINUTE
    start = max((window.start + MINUTE - 1) // MINUTE * MINUTE, end - FLEET_MINUTES * MINUTE)
    dense = _scope(execution, Window(start, end))
    steps = read(_steps(scope), STEP_LIMIT + 1)
    snapshots = read(
        f"""SELECT body_json {scope} AND name = 'rollout_buffer_snapshot'
                      ORDER BY timestamp_ms DESC, seq DESC LIMIT {SNAPSHOT_LIMIT + 1}""",
        SNAPSHOT_LIMIT + 1,
    )
    # Limit snapshot bytes even if the producer sends a long list of families.
    readings = []
    size = 0
    for row in snapshots[:SNAPSHOT_LIMIT]:
        size += len(row["body_json"])
        if size > 512_000:
            break
        try:
            body = json.loads(row["body_json"])
        except (TypeError, ValueError):
            continue
        if isinstance(body, dict):
            readings.append(body)
    fleet = read(_fleet(dense), FLEET_MINUTES * 4 + 1) if start < end else []
    waits = read(_waits(dense), FLEET_MINUTES + 1) if start < end else []
    return {
        "steps": steps[:STEP_LIMIT],
        "snapshots": readings,
        "fleet": fleet,
        "waits": waits,
        "start": start,
        "end": end,
        "history": history,
        "partial": len(steps) > STEP_LIMIT or len(readings) < len(snapshots) or len(fleet) > FLEET_MINUTES * 4,
    }
