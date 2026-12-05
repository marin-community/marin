# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Account for model evidence retained by one rollout worker."""

import sys
from collections.abc import Mapping
from dataclasses import fields, is_dataclass

import numpy as np
from rolloutengine.context_storage import PrefixView

TRACE_ATTRIBUTE_OVERHEAD_BYTES = 64


class TraceMemoryLimitExceeded(MemoryError):
    """A worker cannot retain another model turn within its configured budget."""


def trace_bytes(value: object) -> int:
    """Size a turn's reachable evidence, counting shared objects once within the turn."""
    pending = [value]
    seen = set()
    total = 0
    while pending:
        item = pending.pop()
        identity = id(item)
        if identity in seen:
            continue
        seen.add(identity)
        total += sys.getsizeof(item)
        if isinstance(item, PrefixView):
            pending.extend((item.values, item.start, item.stop))
        elif is_dataclass(item) and not isinstance(item, type):
            members = fields(item)
            # Include instance attribute storage conservatively, including slotted records.
            total += sys.getsizeof({}) + TRACE_ATTRIBUTE_OVERHEAD_BYTES * len(members)
            pending.extend(getattr(item, field.name) for field in members)
        elif isinstance(item, np.ndarray):
            # Views may keep an otherwise unreachable buffer alive; charge its payload too.
            total += item.nbytes
            if item.base is not None:
                pending.append(item.base)
        elif isinstance(item, Mapping):
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, (tuple, list, set, frozenset)):
            pending.extend(item)
    return total


class TraceMemoryBudget:
    """Bound active evidence, replacing a trajectory's charge as its shared graph grows."""

    def __init__(self, limit_bytes: int):
        if limit_bytes <= 0:
            raise ValueError("max_retained_trace_bytes must be positive")
        self.limit_bytes = limit_bytes
        self.retained_bytes = 0
        self.failure: TraceMemoryLimitExceeded | None = None

    def reserve(self, turn: object) -> int:
        return self.replace(0, turn)

    def replace(self, previous_bytes: int, evidence: object, *, context: str = "") -> int:
        """Charge a current live graph once, including storage shared by its earlier turns."""
        if self.failure is not None:
            raise self.failure
        size = trace_bytes(evidence)
        retained = self.retained_bytes - previous_bytes
        assert retained >= 0
        if retained + size > self.limit_bytes:
            self.failure = TraceMemoryLimitExceeded(
                f"RolloutWorker retained trace budget exceeded: retained={self.retained_bytes} "
                f"incoming={size - previous_bytes} limit={self.limit_bytes} bytes; "
                f"trajectory_bytes={size}; {context}; "
                "trajectory_runner.rollout_workers.max_retained_trace_bytes"
            )
            raise self.failure
        self.retained_bytes = retained + size
        return size

    def release(self, size: int) -> None:
        self.retained_bytes -= size
        assert self.retained_bytes >= 0
