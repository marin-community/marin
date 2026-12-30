# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Journey-model support for behavior-focused Iris tests."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import pytest


@contextmanager
def intercept_reconcile_commit(
    journey: Any,
    monkeypatch: pytest.MonkeyPatch,
    on_commit: Callable[[], None],
) -> Iterator[list[bool]]:
    """Run ``on_commit`` once, between ``backend.reconcile`` and the next DB transaction."""
    real_reconcile = journey.backend.reconcile
    real_transaction = journey.controller._db.transaction
    armed = False
    triggered: list[bool] = []

    def arm_after_reconcile(request):
        nonlocal armed
        observation = real_reconcile(request)
        armed = True
        return observation

    def intercept_transaction():
        nonlocal armed
        if armed:
            armed = False
            triggered.append(True)
            on_commit()
        return real_transaction()

    with monkeypatch.context() as interleaving:
        interleaving.setattr(journey.backend, "reconcile", arm_after_reconcile)
        interleaving.setattr(journey.controller._db, "transaction", intercept_transaction)
        yield triggered
