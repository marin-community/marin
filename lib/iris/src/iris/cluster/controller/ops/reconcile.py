# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Apply one backend reconciliation observation to controller-owned state."""

from dataclasses import dataclass

from rigging.timing import Timestamp

from iris.cluster.controller.backend import ReconcileObservation
from iris.cluster.controller.db import ControllerDB, Tx
from iris.cluster.controller.ops.task import apply_reconcile_updates
from iris.cluster.controller.reconcile.commit import commit_effects
from iris.cluster.controller.reconcile.effects import ControllerEffects
from iris.cluster.controller.reconcile.snapshot import TaskUpdate
from iris.cluster.controller.worker_health import WorkerHealthEvent, WorkerHealthEventKind, WorkerHealthTracker
from iris.cluster.types import WorkerId


@dataclass(frozen=True, slots=True)
class PreparedReconcile:
    observations: list[TaskUpdate]
    observed_at: Timestamp
    snapshot_seq: int
    effects: ControllerEffects


def prepare_observation(
    db: ControllerDB,
    observation: ReconcileObservation,
    worker_health: WorkerHealthTracker,
    *,
    now: Timestamp,
) -> tuple[PreparedReconcile | None, list[WorkerId]]:
    """Return uncommitted task effects and apply transport health events."""
    prepared = None
    if observation.task_updates:
        with db.control_read_snapshot() as snap:
            effects = apply_reconcile_updates(snap, observation.task_updates, now=now)
            prepared = PreparedReconcile(observation.task_updates, now, snap.seq, effects)
    reaped = (
        worker_health.apply(observation.worker_health_events, now_ms=now.epoch_ms())
        if observation.worker_health_events
        else []
    )
    return prepared, reaped


def commit_observation(cur: Tx, prepared: PreparedReconcile, *, initial_changes: int) -> list[WorkerId]:
    """Commit a projection against current state and return its build failures."""
    effects = prepared.effects
    # The sequence fences concurrent commits. Earlier writes in this transaction
    # also invalidate the projection, even though they have yet to advance it.
    if cur.seq != prepared.snapshot_seq or cur.total_changes != initial_changes:
        effects = apply_reconcile_updates(cur, prepared.observations, now=prepared.observed_at)
    if not effects.is_empty:
        commit_effects(cur, effects)
    return effects.health.build_failed


def apply_build_failures(
    worker_health: WorkerHealthTracker, workers: list[WorkerId], *, now: Timestamp
) -> list[WorkerId]:
    """Record observed build failures and return workers to reap."""
    return worker_health.apply(
        [WorkerHealthEvent(worker_id, WorkerHealthEventKind.BUILD_FAILED) for worker_id in workers],
        now_ms=now.epoch_ms(),
    )
