# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Burn-signature alerts: collapse-under-dispatch and invalid-task flood detection."""

from datetime import UTC, datetime, timedelta

import pytest
from finestore.rl.difficulty import Solver

from experiments.post_training.task_curation.difficulty.alerts import (
    alert_key,
    detect_burn_signatures,
    invalid_task_flood,
    scored_collapse,
)
from experiments.post_training.task_curation.difficulty.state import GapReason, LedgerRow, Outcome
from experiments.post_training.task_curation.tests.test_difficulty_reconciler import SOURCE


def row(outcome, recorded_at, reason=None, source_id=SOURCE.source_id):
    return LedgerRow(
        SOURCE.registry_revision,
        source_id,
        "task",
        Solver.HOSTED,
        "attempt-" + recorded_at,
        outcome,
        reason,
        "run",
        0.0,
        recorded_at,
    )


NOW = datetime(2026, 12, 2, 16, 0, tzinfo=UTC)


def test_healthy_flow_produces_no_alerts():
    rows = []
    for hour in range(2):
        stamp = (NOW - timedelta(hours=hour)).isoformat()
        rows.extend(row(Outcome.SCORED, stamp) for _ in range(120))
        rows.extend(row(Outcome.SUBMITTED, stamp) for _ in range(60))
    assert detect_burn_signatures(rows, NOW) == []


def test_scored_collapse_under_live_dispatch_alerts():
    rows = []
    for hour in range(2):
        stamp = (NOW - timedelta(hours=hour)).isoformat()
        rows.extend(row(Outcome.SCORED, stamp) for _ in range(5))
        rows.extend(row(Outcome.SUBMITTED, stamp) for _ in range(60))
    alerts = detect_burn_signatures(rows, NOW)
    assert [alert["signature"] for alert in alerts] == ["scored-collapse-under-dispatch"]
    collapse = alerts[0]
    assert collapse["scored_per_hour"] == pytest.approx(2.5)
    assert collapse["dispatched_per_hour"] == pytest.approx(30)


def test_collapse_requires_live_dispatch():
    # Scored floor missed but nothing dispatching either: capacity wait, not a burn.
    stamp = (NOW - timedelta(hours=1)).isoformat()
    rows = [row(Outcome.SCORED, stamp) for _ in range(5)]
    rows.extend(row(Outcome.UNSCORED, stamp, GapReason.PROVIDER_CAPACITY_WAIT) for _ in range(50))
    assert scored_collapse(rows, NOW) is None


def test_invalid_task_flood_alerts_over_threshold():
    stamp = (NOW - timedelta(minutes=30)).isoformat()
    rows = [row(Outcome.UNSCORED, stamp, GapReason.INVALID_TASK) for _ in range(60)]
    alerts = detect_burn_signatures(rows, NOW)
    assert [alert["signature"] for alert in alerts] == ["invalid-task-flood"]
    assert alerts[0]["invalid_task_rows"] == 60
    assert list(alerts[0]["top_sources"]) == [SOURCE.source_id]


def test_scattered_invalid_tasks_are_the_hold_working():
    stamp = (NOW - timedelta(minutes=30)).isoformat()
    rows = [row(Outcome.UNSCORED, stamp, GapReason.INVALID_TASK) for _ in range(14)]
    assert invalid_task_flood(rows, NOW) is None


def test_alert_keys_are_hour_bucketed():
    # One ping per signature per hour: the escalation log dedups on the exact key.
    first = alert_key("invalid-task-flood", datetime(2026, 12, 2, 16, 3, tzinfo=UTC))
    later = alert_key("invalid-task-flood", datetime(2026, 12, 2, 16, 59, tzinfo=UTC))
    next_hour = alert_key("invalid-task-flood", datetime(2026, 12, 2, 17, 1, tzinfo=UTC))
    assert first == later
    assert first != next_hour
