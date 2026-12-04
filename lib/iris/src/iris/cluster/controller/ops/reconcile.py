# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Apply one backend reconciliation observation to controller-owned state."""

from dataclasses import dataclass

from rigging.timing import Timestamp

from iris.cluster.controller.db import Tx
from iris.cluster.controller.ops.task import apply_reconcile_updates
from iris.cluster.controller.reconcile.commit import commit_effects
from iris.cluster.controller.reconcile.effects import ControllerEffects
from iris.cluster.controller.reconcile.snapshot import TaskUpdate
from iris.cluster.types import WorkerId


@dataclass(frozen=True, slots=True)
class PreparedReconcile:
    observations: list[TaskUpdate]
    observed_at: Timestamp
    snapshot_seq: int
    effects: ControllerEffects


def prepare_observation(
    cur: Tx,
    observations: list[TaskUpdate],
    *,
    now: Timestamp,
) -> PreparedReconcile:
    """Project task observations outside the writer lock on the ordinary tick."""
    effects = apply_reconcile_updates(cur, observations, now=now)
    return PreparedReconcile(observations, now, cur.seq, effects)


def commit_observation(cur: Tx, prepared: PreparedReconcile, *, earlier_writes: bool) -> list[WorkerId]:
    """Commit a projection against current state and return its build failures."""
    effects = prepared.effects
    # The sequence fences concurrent commits. Earlier writes in this transaction
    # also invalidate the projection, even though they have yet to advance it.
    if cur.seq != prepared.snapshot_seq or earlier_writes:
        effects = apply_reconcile_updates(cur, prepared.observations, now=prepared.observed_at)
    if not effects.is_empty:
        commit_effects(cur, effects)
    return effects.health.build_failed
