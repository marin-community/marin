# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from datetime import UTC, datetime, timedelta

import pytest
from shellbox.backends.daytona.stale import DeletionState, JobLiveness, SandboxActivity, select_idle_sandboxes

NOW = datetime(2026, 11, 20, 12, tzinfo=UTC)


@pytest.mark.parametrize(
    "activity, updated, idle",
    [
        ("2026-11-20T11:00:00Z", None, True),
        ("2026-11-20T11:00:00.000001Z", None, False),
        ("2026-11-20T13:00:00+02:00", None, True),
        ("2026-11-20T10:00:00Z", "2026-11-20T11:45:00Z", False),
        ("2026-11-20T11:45:00Z", "2026-11-20T10:00:00Z", False),
        (None, "2026-11-20T10:00:00Z", True),
        ("invalid", "2026-11-20T10:00:00Z", True),
        ("2026-11-21T10:00:00Z", "2026-11-20T10:00:00Z", False),
    ],
)
def test_selector_uses_freshest_provider_time_at_threshold(activity, updated, idle):
    result = select_idle_sandboxes(
        [SandboxActivity("sandbox", activity, updated, DeletionState.NOT_DELETING)],
        now=NOW,
        minimum_idle=timedelta(hours=1),
    )
    assert [row.id for row in result.candidates] == (["sandbox"] if idle else [])
    assert [row.id for row in result.skipped] == ([] if idle else ["sandbox"])


@pytest.mark.parametrize("activity, updated", [(None, None), ("invalid", ""), ("2026-11-19T10:00:00", None)])
def test_selector_skips_sandboxes_without_usable_time(activity, updated):
    result = select_idle_sandboxes(
        [SandboxActivity("unknown", activity, updated, DeletionState.NOT_DELETING)],
        now=NOW,
        minimum_idle=timedelta(hours=1),
    )
    assert not result.candidates
    assert [(row.id, row.last_used_at) for row in result.skipped] == [("unknown", None)]


@pytest.mark.parametrize("state", [DeletionState.DESTROYING, DeletionState.DESTROYED])
def test_selector_skips_old_sandboxes_already_deleting_or_deleted(state):
    result = select_idle_sandboxes(
        [SandboxActivity("already-deleting", "2026-11-19T10:00:00Z", None, state)],
        now=NOW,
        minimum_idle=timedelta(hours=1),
    )
    assert not result.candidates
    assert [row.id for row in result.skipped] == ["already-deleting"]


def test_selector_reclaims_a_fresh_sandbox_whose_owning_job_has_ended():
    activity = SandboxActivity(
        "orphan", "2026-11-20T11:59:00Z", None, DeletionState.NOT_DELETING, owning_job="/alice/seed-runner"
    )

    result = select_idle_sandboxes(
        [activity], now=NOW, minimum_idle=timedelta(hours=1), job_monitor=lambda job: JobLiveness.ENDED
    )

    assert [row.id for row in result.candidates] == ["orphan"]
    assert result.candidates[0].reason == "owning job is no longer running"


def test_selector_keeps_a_live_jobs_fresh_sandbox_and_falls_back_when_its_liveness_is_unknown():
    fresh = SandboxActivity(
        "live", "2026-11-20T11:59:00Z", None, DeletionState.NOT_DELETING, owning_job="/alice/live-runner"
    )
    unknown = SandboxActivity(
        "unknown", "2026-11-20T11:59:00Z", None, DeletionState.NOT_DELETING, owning_job="/alice/unreported"
    )

    result = select_idle_sandboxes(
        [fresh, unknown],
        now=NOW,
        minimum_idle=timedelta(hours=1),
        job_monitor=lambda job: JobLiveness.UNKNOWN if job == "/alice/unreported" else JobLiveness.RUNNING,
    )

    assert not result.candidates
    assert [row.id for row in result.skipped] == ["live", "unknown"]


def test_selector_keeps_the_idle_rule_for_a_sandbox_without_an_owning_job():
    result = select_idle_sandboxes(
        [SandboxActivity("unlabelled", "2026-11-20T10:00:00Z", None, DeletionState.NOT_DELETING)],
        now=NOW,
        minimum_idle=timedelta(hours=1),
        job_monitor=lambda job: JobLiveness.ENDED,
    )

    assert [row.id for row in result.candidates] == ["unlabelled"]
    assert result.candidates[0].reason == "idle threshold reached"


def test_selector_reclaims_an_ended_jobs_sandbox_without_usable_timestamps():
    result = select_idle_sandboxes(
        [SandboxActivity("orphan", None, None, DeletionState.NOT_DELETING, owning_job="/alice/seed-runner")],
        now=NOW,
        minimum_idle=timedelta(hours=1),
        job_monitor=lambda job: JobLiveness.ENDED,
    )

    assert [row.id for row in result.candidates] == ["orphan"]
    assert result.candidates[0].last_used_at is None
