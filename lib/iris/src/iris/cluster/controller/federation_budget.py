# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared budget enforcement through federation sync."""

import threading

from connectrpc.code import Code
from connectrpc.errors import ConnectError

from iris.cluster.controller.budget import BudgetContext, compute_user_spend, read_budget_context
from iris.cluster.controller.db import ControllerDB, Tx
from iris.cluster.types import UserBudgetDefaults
from iris.rpc import controller_pb2


class FederationBudgets:
    """Share budgets through sync, using defaults until the first policy arrives."""

    def __init__(
        self,
        db: ControllerDB,
        defaults: UserBudgetDefaults,
        *,
        cluster_id: str = "",
        parent_id: str = "",
        peers: tuple[str, ...] = (),
    ):
        self.db = db
        self.defaults = defaults
        self.parent_id = parent_id
        self._cluster_id = cluster_id
        self._peers = peers
        self._lock = threading.Lock()
        self._usage: dict[str, dict[str, int]] = {}
        self._policy: controller_pb2.Controller.FederationBudgetPolicy | None = None

    def _received_context(self, policy: controller_pb2.Controller.FederationBudgetPolicy | None) -> BudgetContext:
        if policy is None:
            return BudgetContext({}, self.defaults)
        return BudgetContext(
            {budget.user_id: budget for budget in policy.users},
            UserBudgetDefaults(policy.default_budget_limit, policy.default_max_band),
        )

    def _context(self, tx: Tx, exclude_peer: str = "") -> BudgetContext:
        with self._lock:
            policy = self._policy
            reports = dict(self._usage)
        if self.parent_id:
            context = self._received_context(policy)
            spend = context.spend
            for user, value in compute_user_spend(tx, context).items():
                spend[user] = spend.get(user, 0) + value
            return context.with_spend(spend)

        context = read_budget_context(tx, self.defaults)
        spend = context.spend
        for peer, report in reports.items():
            if peer != exclude_peer:
                for user, value in report.items():
                    spend[user] = spend.get(user, 0) + value
        return context.with_spend(spend)

    def context(self, tx: Tx) -> BudgetContext:
        return self._context(tx)

    def budget_policy(self, peer_id: str) -> controller_pb2.Controller.FederationBudgetPolicy | None:
        """Build child policy with usage from every other cluster."""
        if peer_id not in self._peers:
            return None
        with self.db.read_snapshot() as tx:
            context = self._context(tx, exclude_peer=peer_id)
        return controller_pb2.Controller.FederationBudgetPolicy(
            users=list(context.users.values()),
            default_budget_limit=context.defaults.budget_limit,
            default_max_band=context.defaults.max_band,
        )

    def record_usage(self, peer_id: str, usage: controller_pb2.Controller.FederationBudgetUsage) -> None:
        if peer_id not in self._peers:
            return
        with self._lock:
            self._usage[peer_id] = dict(usage.spend) if usage.budget_parent == self._cluster_id else {}

    def receive_policy(self, requester_id: str, policy: controller_pb2.Controller.FederationBudgetPolicy) -> None:
        if not self.parent_id or requester_id != self.parent_id:
            raise ConnectError(Code.PERMISSION_DENIED, "Only the configured budget parent may send policy")
        snapshot = controller_pb2.Controller.FederationBudgetPolicy()
        snapshot.CopyFrom(policy)
        with self._lock:
            self._policy = snapshot

    def local_usage(self, tx: Tx) -> controller_pb2.Controller.FederationBudgetUsage:
        if self.parent_id:
            with self._lock:
                policy = self._policy
            spend = compute_user_spend(tx, self._received_context(policy))
        else:
            spend = read_budget_context(tx, self.defaults).spend
        return controller_pb2.Controller.FederationBudgetUsage(budget_parent=self.parent_id, spend=spend)

    def snapshot(self) -> BudgetContext:
        with self.db.read_snapshot() as tx:
            return self.context(tx)
