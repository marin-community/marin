# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read paired engine activity from a native SkyRL execution's Finelog rows."""

import logging
from datetime import datetime

from connectrpc.errors import ConnectError
from finelog.client import StatsError
from finestore.rl.rl_progress import InferenceActivity
from finestore.rl.run_records import AttemptRecord
from iris.client.client import IrisClient
from iris.cluster.types import JobName
from pydantic import ValidationError

logger = logging.getLogger(__name__)


def activity_query(run_id: str, job: str, execution_uid: str, start_ms: int, finish_ms: int) -> str:
    def literal(value: str) -> str:
        return "'" + value.replace("'", "''") + "'"

    return f"""
        WITH paired AS (
            SELECT json_get(attributes_json, 'engine') AS engine, timestamp_ms,
                   min(CASE WHEN name = 'idle_seconds' THEN value END) AS idle,
                   min(CASE WHEN name = 'ready_seconds' THEN value END) AS ready
            FROM "telemetry_v1.marinskyrl"
            WHERE service = 'marinskyrl' AND run_id = {literal(run_id)} AND job_id = {literal(job)}
              AND execution_uid = {literal(execution_uid)} AND timestamp_ms BETWEEN {start_ms} AND {finish_ms}
              AND json_get(attributes_json, 'metric_source') = 'vllm' AND unit = 's'
              AND name IN ('ready_seconds', 'idle_seconds')
            GROUP BY 1, 2 HAVING count(*) = 2 AND count(DISTINCT name) = 2
        ), ordered AS (
            SELECT *, row_number() OVER (PARTITION BY engine ORDER BY timestamp_ms DESC) AS newest,
                ready - lag(ready) OVER (PARTITION BY engine ORDER BY timestamp_ms) AS ready_delta,
                idle - lag(idle) OVER (PARTITION BY engine ORDER BY timestamp_ms) AS idle_delta
            FROM paired WHERE engine IS NOT NULL AND engine <> ''
                AND ready BETWEEN 0 AND 1.7976931348623157e308 AND idle BETWEEN 0 AND ready
        ), valid AS (
            SELECT *, max(CASE WHEN idle_delta < 0 OR ready_delta < 0 OR idle_delta > ready_delta + 1e-9
                               THEN 1 ELSE 0 END) OVER (PARTITION BY engine) AS invalid
            FROM ordered
        )
        SELECT sum(ready) AS ready_seconds, sum(idle) AS idle_seconds FROM valid
        WHERE newest = 1 AND invalid = 0 AND ready > 0
    """


def read_activity(client: IrisClient, attempt: AttemptRecord) -> InferenceActivity | None:
    """Return idle and ready engine-seconds for a receipt with complete Finelog observations."""
    result = attempt.native.result
    if not result.iris_job_id or not result.started_at or not result.finished_at:
        return None
    try:
        job = JobName.from_wire(result.iris_job_id)
        rank_zero = job.task(0)
        start, finish = (
            int(datetime.fromisoformat(value).timestamp() * 1000) for value in (result.started_at, result.finished_at)
        )
        metrics_start = (
            int(datetime.fromisoformat(attempt.metrics_started_at).timestamp() * 1000)
            if attempt.metrics_started_at
            else None
        )
    except ValueError:
        logger.warning("Invalid Iris job identity or time window for %s", attempt.attempt_id)
        return None
    try:
        windows = []
        for entry in client.task_status(rank_zero).attempts:
            if not (entry.attempt_uid and entry.started_at and entry.finished_at):
                continue
            first, last = max(start, entry.started_at.epoch_ms()), min(finish, entry.finished_at.epoch_ms())
            if first < last and (metrics_start is None or first <= metrics_start <= last):
                windows.append((entry.attempt_uid, first, last))
        if len(windows) != 1:
            return None
        uid, first, last = windows[0]
        query = activity_query(attempt.index_run_id, str(job), f"iris:{uid}", first, last)
        totals = client.query_finelog(query, max_rows=1).to_pylist()
        return (
            InferenceActivity.model_validate(totals[0])
            if totals and totals[0].get("ready_seconds") is not None
            else None
        )
    except (ConnectError, StatsError, OSError, ValidationError) as error:
        logger.warning("Inference activity unavailable for %s: %s", attempt.attempt_id, type(error).__name__)
        return None
