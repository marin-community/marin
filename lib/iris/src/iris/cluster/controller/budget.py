# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Budget tracking: resource value function and per-user spend."""

import logging
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Generic, TypeVar

from rigging.timing import Timestamp

from iris.cluster.config import UserBudgetTier
from iris.cluster.controller import reads, writes
from iris.cluster.controller.codec import device_counts_from_json
from iris.cluster.controller.db import ControllerDB, Tx
from iris.cluster.types import UserBudgetDefaults
from iris.rpc import controller_pb2, job_pb2
from iris.rpc.proto_display import PRIORITY_BAND_NAMES, PRIORITY_BAND_VALUES

logger = logging.getLogger(__name__)

T = TypeVar("T")


@dataclass(frozen=True)
class UserTask(Generic[T]):
    user_id: str
    task: T


@dataclass(frozen=True)
class BudgetContext:
    """Policy and usage from one scheduling snapshot."""

    users: dict[str, controller_pb2.Controller.GetUserBudgetResponse]
    defaults: UserBudgetDefaults

    @property
    def spend(self) -> dict[str, int]:
        return {user: row.budget_spent for user, row in self.users.items()}

    def limits_for(self, user_ids: Iterable[str]) -> dict[str, int]:
        """Include configured limits and resolve defaults for the supplied owners."""
        return {user_id: self.user(user_id).budget_limit for user_id in dict.fromkeys((*self.users, *user_ids))}

    def user(self, user_id: str) -> controller_pb2.Controller.GetUserBudgetResponse:
        return self.users.get(user_id) or controller_pb2.Controller.GetUserBudgetResponse(
            user_id=user_id, budget_limit=self.defaults.budget_limit, max_band=self.defaults.max_band
        )

    def effective_band(self, task_band: int, user_id: str) -> int:
        budget = self.user(user_id)
        return compute_effective_band(
            task_band, spend=budget.budget_spent, limit=budget.budget_limit, max_band=budget.max_band
        )

    def with_spend(self, spend: dict[str, int]) -> "BudgetContext":
        """Replace spend, using zero for omitted users and default budgets for new users."""
        users = {}
        for user_id in self.users.keys() | spend.keys():
            row = controller_pb2.Controller.GetUserBudgetResponse()
            row.CopyFrom(self.user(user_id))
            row.budget_spent = spend.get(user_id, 0)
            users[user_id] = row
        return BudgetContext(users, self.defaults)


def _has_batch_budget(limit: int, max_band: int) -> bool:
    return limit > 0 and max_band == job_pb2.PRIORITY_BAND_BATCH


def resource_value(cpu_millicores: int, memory_bytes: int, accelerator_count: int) -> int:
    """Compute a scalar resource value for budget tracking.

    Formula: 1000 * accelerators + RAM_GB + 5 * CPU_cores.
    Uses integer division so that fractional cores/GB are truncated.
    """
    ram_gb = memory_bytes // (1024**3)
    cpu_cores = cpu_millicores // 1000
    return 1000 * accelerator_count + ram_gb + 5 * cpu_cores


def compute_user_spend(tx: Tx, budgets: BudgetContext) -> dict[str, int]:
    """Compute per-user budget spend from active tasks.

    Charge active tasks by submitted band. BATCH counts for owners with a
    finite BATCH budget, including work currently running at SCAVENGER.
    """
    rows = reads.user_spend_rows(tx)

    spend: dict[str, int] = defaultdict(int)
    for row in rows:
        user_id = row.job_id.user
        if row.priority_band == job_pb2.PRIORITY_BAND_BATCH:
            budget = budgets.user(user_id)
            if not _has_batch_budget(budget.budget_limit, budget.max_band):
                continue
        cpu = row.res_cpu_millicores
        mem = row.res_memory_bytes
        counts = device_counts_from_json(row.res_device_json)
        accel = counts.gpu + counts.tpu
        value = resource_value(cpu, mem, accel)
        spend[user_id] += value * int(row.task_count)
    return dict(spend)


def compute_effective_band(task_band: int, *, spend: int, limit: int, max_band: int) -> int:
    """Apply the owner's budget overflow band to a resolved submission.

    ``task_band`` is a real band: ``LaunchJob`` resolves INHERIT once at ingestion (see
    :func:`iris.cluster.controller.ops.job.resolve_priority_band`).
    """
    if limit <= 0 or spend <= limit:
        return task_band
    if task_band == job_pb2.PRIORITY_BAND_INTERACTIVE:
        return job_pb2.PRIORITY_BAND_BATCH
    if task_band == job_pb2.PRIORITY_BAND_BATCH and _has_batch_budget(limit, max_band):
        return job_pb2.PRIORITY_BAND_SCAVENGER
    return task_band


def read_budget_context(tx: Tx, defaults: UserBudgetDefaults) -> BudgetContext:
    """Read locally owned policy and usage from one database snapshot."""
    context = BudgetContext(
        {
            row.user_id: controller_pb2.Controller.GetUserBudgetResponse(
                user_id=row.user_id, budget_limit=row.budget_limit, max_band=row.max_band
            )
            for row in reads.list_user_budgets(tx)
        },
        defaults,
    )
    return context.with_spend(compute_user_spend(tx, context))


def interleave_by_user(
    tasks: list[UserTask[T]],
    user_spend: dict[str, int],
) -> list[T]:
    """Round-robin tasks across users, ordered by ascending budget spend.

    ``tasks`` is a list of :class:`UserTask` entries. The returned list
    contains only the task objects (user_id is stripped).

    Users who have spent less get their tasks earlier in each round.
    Must be called separately for each priority band to avoid cross-band
    reordering.
    """
    by_user: dict[str, list[T]] = defaultdict(list)
    for ut in tasks:
        by_user[ut.user_id].append(ut.task)

    sorted_users = sorted(by_user.keys(), key=lambda u: user_spend.get(u, 0))

    result: list[T] = []
    round_idx = 0
    while True:
        added = False
        for user in sorted_users:
            user_tasks = by_user[user]
            if round_idx < len(user_tasks):
                result.append(user_tasks[round_idx])
                added = True
        if not added:
            break
        round_idx += 1
    return result


# Bands accepted in user_budgets config entries. UNSPECIFIED is kept out of the
# set so a missing/zeroed max_band field surfaces as a config error; callers
# must pick a real band.
_VALID_TIER_BANDS = frozenset(PRIORITY_BAND_VALUES)


def reconcile_user_budget_tiers(
    db: ControllerDB,
    tiers: Iterable[UserBudgetTier],
    now: Timestamp,
) -> int:
    """Upsert per-user budgets from cluster config into the user_budgets table.

    Runs at controller startup after auth is resolved. Each tier entry lists
    a set of user_ids that all receive the same budget_limit and max_band.
    Tiers are applied in order, so later tiers override earlier ones for
    users listed in both — lets ops promote a user by appending a later tier
    without editing earlier ones.

    Unlisted users don't get a row; their effective budget and max_band come
    from :class:`UserBudgetDefaults` at read time (see
    :func:`compute_effective_band` and the launch guard in `jobs.py`).

    Returns the number of (user_id, tier) pairs applied; duplicate user_ids
    across tiers are counted per-apply since the later tier overwrites.
    """
    count = 0
    # Startup-only: apply every tier under one transaction so a bad tier rolls the
    # whole reconcile back rather than leaving a half-applied budget state.
    with db.transaction() as _tx:
        for tier in tiers:
            if tier.max_band not in _VALID_TIER_BANDS:
                raise ValueError(
                    f"UserBudgetTier.max_band must be one of {', '.join(PRIORITY_BAND_NAMES)}; "
                    f"got {tier.max_band} for users {list(tier.user_ids)}"
                )
            for user_id in tier.user_ids:
                if not user_id:
                    raise ValueError("UserBudgetTier.user_ids contains an empty entry")
                writes.set_user_budget(_tx, user_id, tier.budget_limit, tier.max_band, now)
                count += 1
    if count:
        logger.info("Reconciled %d user budget assignment(s) from cluster config", count)
    return count
