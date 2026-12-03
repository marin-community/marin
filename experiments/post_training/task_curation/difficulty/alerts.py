# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Burn-signature alerts: scored collapse under live dispatch, and invalid-task floods.

Two failure modes escaped notice during the 2026-11 e2egit burn: identical invalid
tasks re-planned forever (scored output collapsed while dispatch continued) and, had
the hold existed then, a grader environment break could have mass-produced typed
invalid_task verdicts. Detection here is pure; the controller delivers alerts with
hour-bucketed keys, so each signature pings at most once per hour.
"""

from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

from experiments.post_training.task_curation.difficulty.state import GapReason, LedgerRow, Outcome

# A scored rate under this fraction of the trailing-window dispatch rate, sustained
# for the full window, is a collapse. The pre-burn regime scored hundreds per hour;
# the burn regime dispatched continuously while scoring under 14/hr.
COLLAPSE_WINDOW_HOURS = 2
COLLAPSE_SCORED_FLOOR_PER_HOUR = 50
COLLAPSE_DISPATCH_MIN_PER_HOUR = 30
INVALID_TASK_FLOOD_COUNT = 50
INVALID_TASK_FLOOD_WINDOW_HOURS = 1


def _recorded_within(row: LedgerRow, since: datetime, until: datetime) -> bool:
    recorded = datetime.fromisoformat(row.recorded_at)
    return since <= recorded < until


def scored_collapse(rows: Sequence[LedgerRow], now: datetime, window_hours: int = COLLAPSE_WINDOW_HOURS) -> dict | None:
    """Detect scored output collapsing while dispatch stays live.

    The burn signature: submitted/finished attempts keep flowing (children healthy,
    no infra failure) but scored attempts fall to the floor. Capacity waits alone
    (PROVIDER_CAPACITY_WAIT) do not count as dispatch.
    """
    since = now - timedelta(hours=window_hours)
    scored = sum(1 for row in rows if row.outcome == Outcome.SCORED and _recorded_within(row, since, now))
    dispatched = sum(
        1 for row in rows if row.outcome in (Outcome.SUBMITTED, Outcome.FINISHED) and _recorded_within(row, since, now)
    )
    scored_per_hour = scored / window_hours
    dispatched_per_hour = dispatched / window_hours
    if scored_per_hour >= COLLAPSE_SCORED_FLOOR_PER_HOUR or dispatched_per_hour < COLLAPSE_DISPATCH_MIN_PER_HOUR:
        return None
    return {
        "signature": "scored-collapse-under-dispatch",
        "scored": scored,
        "scored_per_hour": scored_per_hour,
        "dispatched": dispatched,
        "dispatched_per_hour": dispatched_per_hour,
        "window_hours": window_hours,
    }


def invalid_task_flood(
    rows: Sequence[LedgerRow], now: datetime, window_hours: int = INVALID_TASK_FLOOD_WINDOW_HOURS
) -> dict | None:
    """Detect a grader environment break mass-producing typed invalid_task verdicts.

    A handful of genuine invalid tasks per hour is the hold working as designed; a
    flood means the grader environment itself broke (missing modules, wrong runtime)
    and every task it touches is being declared invalid.
    """
    since = now - timedelta(hours=window_hours)
    invalid = sum(
        1
        for row in rows
        if row.outcome == Outcome.UNSCORED and row.reason == GapReason.INVALID_TASK and _recorded_within(row, since, now)
    )
    if invalid < INVALID_TASK_FLOOD_COUNT:
        return None
    by_source = Counter(
        row.source_id
        for row in rows
        if row.outcome == Outcome.UNSCORED and row.reason == GapReason.INVALID_TASK and _recorded_within(row, since, now)
    )
    return {
        "signature": "invalid-task-flood",
        "invalid_task_rows": invalid,
        "top_sources": dict(by_source.most_common(3)),
        "window_hours": window_hours,
    }


def detect_burn_signatures(rows: Sequence[LedgerRow], now: datetime | None = None) -> list[dict]:
    """Both burn signatures over their windows; pure, for the controller to deliver."""
    moment = now or datetime.now(UTC)
    return [alert for alert in (scored_collapse(rows, moment), invalid_task_flood(rows, moment)) if alert is not None]


def alert_key(signature: str, now: datetime) -> str:
    """Hour-bucketed escalation key: each signature pings at most once per hour."""
    return f"burn-alert-{signature}-{now.strftime('%Y%m%dT%H')}"
