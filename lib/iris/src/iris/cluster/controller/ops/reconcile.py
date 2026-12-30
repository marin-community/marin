# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Apply one backend reconciliation observation to controller-owned state."""

from collections.abc import Iterable
from dataclasses import dataclass

from rigging.timing import Timestamp

from iris.cluster.controller.backend import ReconcileObservation
from iris.cluster.controller.db import ControllerDB
from iris.cluster.controller.ops.task import apply_reconcile_updates
from iris.cluster.controller.reconcile.commit import commit_effects
from iris.cluster.controller.reconcile.effects import ControllerEffects
from iris.cluster.controller.reconcile.snapshot import TaskUpdate
from iris.cluster.controller.worker_health import WorkerHealthEvent, WorkerHealthEventKind, WorkerHealthTracker
from iris.cluster.types import WorkerId


@dataclass(frozen=True, slots=True)
class ReconcileApplication:
    effects: ControllerEffects
    reaped_workers: list[WorkerId]


def fold_worker_health(
    worker_health: WorkerHealthTracker,
    transport_events: Iterable[WorkerHealthEvent],
    build_failed: Iterable[WorkerId],
    *,
    now: Timestamp,
) -> list[WorkerId]:
    """Fold transport reachability and accepted build failures; return workers to reap."""
    events = [
        *transport_events,
        *(WorkerHealthEvent(wid, WorkerHealthEventKind.BUILD_FAILED) for wid in build_failed),
    ]
    if not events:
        return []
    return worker_health.apply(events, now_ms=now.epoch_ms())


def apply_observation(
    db: ControllerDB,
    observation: ReconcileObservation,
    worker_health: WorkerHealthTracker,
) -> ReconcileApplication:
    """Commit backend task updates, then fold worker health in memory.

    Returns the committed ``effects`` and any ``reaped_workers`` that crossed a
    liveness threshold after folding transport events and accepted build failures.
    """
    effects = _commit_task_updates(db, observation.task_updates)
    reaped = fold_worker_health(
        worker_health,
        observation.worker_health_events,
        effects.health.build_failed,
        now=Timestamp.now(),
    )
    return ReconcileApplication(effects=effects, reaped_workers=reaped)


def _commit_task_updates(db: ControllerDB, updates: list[TaskUpdate]) -> ControllerEffects:
    """Project task updates on a read snapshot and commit if unchanged.

    Steady ticks return on ``effects.is_empty`` without taking the write lock.
    If another transaction advances ``cur.seq`` before the write lock is
    acquired, projects again against ``cur`` so concurrent cancellations stay
    terminal.
    """
    if not updates:
        return ControllerEffects()
    with db.control_read_snapshot() as snap:
        seq = snap.seq
        effects = apply_reconcile_updates(snap, updates, now=Timestamp.now())
    if effects.is_empty:
        return effects
    with db.transaction() as cur:
        if cur.seq != seq:
            effects = apply_reconcile_updates(cur, updates, now=Timestamp.now())
        if not effects.is_empty:
            commit_effects(cur, effects)
        return effects
