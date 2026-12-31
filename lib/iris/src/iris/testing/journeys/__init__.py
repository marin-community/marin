# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Journey-model support for behavior-focused Iris tests."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager

import pytest

from iris.cluster.controller.controller import Controller


@contextmanager
def intercept_reconcile_commit(
    controller: Controller,
    monkeypatch: pytest.MonkeyPatch,
    on_commit: Callable[[], None],
) -> Iterator[list[bool]]:
    """Run ``on_commit`` once, between ``backend.reconcile`` and the next DB transaction."""
    real_reconcile = controller.backend.reconcile
    real_transaction = controller._db.transaction
    armed = False
    triggered: list[bool] = []

    def arm_after_reconcile(request):
        nonlocal armed
        observation = real_reconcile(request)
        armed = not triggered
        return observation

    def intercept_transaction():
        nonlocal armed
        if armed:
            armed = False
            triggered.append(True)
            on_commit()
        return real_transaction()

    with monkeypatch.context() as interleaving:
        interleaving.setattr(controller.backend, "reconcile", arm_after_reconcile)
        interleaving.setattr(controller._db, "transaction", intercept_transaction)
        yield triggered
