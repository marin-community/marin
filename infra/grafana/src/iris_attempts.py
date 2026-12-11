# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""When Iris task attempts held their job's chips, read from the controller mirror on the hub.

A task attempt holds its job's chips from its ``started_at`` to its ``finished_at``. An unfinished
attempt counts through the end of the range if it wrote an ``iris.task`` usage sample within
``ATTEMPT_LIVE_SAMPLE_MS`` before the range end. A worker that dies can leave an attempt without a
finish time. Unfinished attempts without a recent sample are excluded for the entire range,
including during gaps in cluster sample forwarding. Samples carry no submission, and
``(task_id, attempt_id)`` repeats when a job name is reused, so an unfinished attempt claims a
sample only if no later-started attempt of the lookback has the same ``(cluster, task_id, attempt_id)``.

Each controller row's newest copy by ``(ts, seq)`` counts. A caller may bound how far before the range
rows are read; Iris writes a job's config once, at submit, and an attempt's row only when it changes, so
a job submitted or an attempt last changed before that bound is missed.
"""

from config import FINELOG_HUB_CLUSTER
from vllm_observability import sql_string, sql_values

# The CoreWeave node agent samples about every 60.7 s and GCP workers every 5 s.
ATTEMPT_LIVE_SAMPLE_MS = 10 * 60 * 1000
TASK_ATTEMPTS_TABLE = "iris.controller_db__task_attempts"
TASK_SAMPLES_TABLE = "iris.task"

# A job name can be submitted again; the submission time tells the submissions apart.
JOB_KEY = '"cluster", job_id, submitted_at_ms'
# A resubmitted job reuses its task ids and attempt ids.
_ATTEMPT_KEY = '"cluster", task_id, submitted_at_ms, attempt_id'
# An attempt with no finish time in these states may still be running; in any other it ended unrecorded.
_RUNNING_STATES = ("TASK_STATE_ASSIGNED", "TASK_STATE_BUILDING", "TASK_STATE_RUNNING")
# The alias newest_rows_sql gives its table, so a correlated filter in ``where`` can name the outer row.
_ROW_SOURCE = "row_source"
# iris.task rows the hub's own cluster writes carry an empty cluster; the controller rows name it.
ROW_CLUSTER = f"COALESCE(NULLIF(\"cluster\", ''), {sql_string(FINELOG_HUB_CLUSTER)})"


def lookback_sql(start_ms: int, end_ms: int, lookback_ms: int | None) -> str:
    """Controller rows written before the range end, and within ``lookback_ms`` before its start if given."""
    upper = f"ts < to_timestamp_millis({end_ms})"
    if lookback_ms is None:
        return upper
    return f"ts >= to_timestamp_millis({start_ms - lookback_ms}) AND {upper}"


def newest_rows_sql(table: str, key: str, columns: str, where: str) -> str:
    """Return SQL selecting each controller key's newest row within ``where``."""
    return f"""
    SELECT {key}, {columns} FROM (
        SELECT {key}, {columns},
               row_number() OVER (PARTITION BY {key} ORDER BY ts DESC, seq DESC) AS rn
        FROM "{table}" AS {_ROW_SOURCE} WHERE {where}) WHERE rn = 1"""


def _live_sample_keys_sql(sample_where: str, end_ms: int) -> str:
    """Return the attempt keys of ``iris.task`` samples in the live window before the range end."""
    return f"""{ROW_CLUSTER} AS "cluster", task_id, attempt_id FROM "{TASK_SAMPLES_TABLE}"
            WHERE ts >= to_timestamp_millis({end_ms - ATTEMPT_LIVE_SAMPLE_MS}) AND ts < to_timestamp_millis({end_ms})
              AND {sample_where}"""


def held_attempts_sql(attempt_where: str, sample_where: str, start_ms: int, end_ms: int, lookback_ms: int | None) -> str:
    """Return SQL giving each attempt's ``(cluster, job_id, submitted_at_ms, started, ended)``, clipped to the range.

    ``attempt_where`` narrows the attempt rows and ``sample_where`` the ``iris.task`` samples, both on
    top of the lookback (see ``lookback_sql``) and live-sample windows. Attempts that held nothing in
    the range are left out. ``attempt_where`` is applied in ``newest_rows_sql``'s scan of the attempt rows, so a
    correlated subquery in it can name the scanned row as ``row_source``, as ``held_attempts_prefiltered_sql``'s does.
    """
    return f"""
    SELECT "cluster", job_id, submitted_at_ms, started, ended FROM (
        SELECT a."cluster", a.job_id, a.submitted_at_ms,
               greatest(a.started_at, to_timestamp_millis({start_ms})) AS started,
               least(COALESCE(a.finished_at, to_timestamp_millis({end_ms})), to_timestamp_millis({end_ms})) AS ended
        FROM (
            SELECT *, row_number() OVER (
                PARTITION BY "cluster", task_id, attempt_id ORDER BY started_at DESC NULLS LAST, submitted_at_ms DESC
            ) AS recency
            FROM ({
        newest_rows_sql(
            TASK_ATTEMPTS_TABLE,
            _ATTEMPT_KEY,
            "job_id, started_at, finished_at, state",
            f"{lookback_sql(start_ms, end_ms, lookback_ms)} AND {attempt_where}",
        )
    })
        ) a
        LEFT JOIN (
            SELECT DISTINCT {_live_sample_keys_sql(sample_where, end_ms)}
        ) l USING ("cluster", task_id, attempt_id)
        WHERE a.started_at IS NOT NULL
          AND (a.finished_at IS NOT NULL
               OR (a.state IN ({sql_values(_RUNNING_STATES)}) AND l.task_id IS NOT NULL AND a.recency = 1))
    ) WHERE started < ended"""


def held_attempts_prefiltered_sql(
    attempt_where: str, sample_where: str, start_ms: int, end_ms: int, lookback_ms: int | None
) -> str:
    """``held_attempts_sql``, with the attempt rows first narrowed to attempts that can hold the range.

    Kept are attempts with a row written in the range or a live sample in the window before its end. Any other
    attempt's newest row is older than the range start; if it finished, it finished before the range, since a row's
    ``ts`` is never earlier than the ``finished_at`` it carries, and if it did not, it has no live sample. The filter
    is on the recency window's partition key, so each attempt is kept or dropped whole, and the result equals
    ``held_attempts_sql``'s. It costs a bounded read of ``task_attempts`` and of ``iris.task``, so it pays off only
    when the lookback holds many attempts that cannot overlap the range.
    """
    may_hold = f"""EXISTS (
        SELECT 1 FROM (
            SELECT "cluster", task_id, attempt_id FROM "{TASK_ATTEMPTS_TABLE}"
            WHERE ts >= to_timestamp_millis({start_ms}) AND ts < to_timestamp_millis({end_ms}) AND {attempt_where}
            UNION
            SELECT {_live_sample_keys_sql(sample_where, end_ms)}
        ) k
        WHERE k."cluster" = {_ROW_SOURCE}."cluster" AND k.task_id = {_ROW_SOURCE}.task_id
          AND k.attempt_id = {_ROW_SOURCE}.attempt_id)"""
    return held_attempts_sql(f"{attempt_where} AND {may_hold}", sample_where, start_ms, end_ms, lookback_ms)
