# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Daytona sandbox lifecycle windows, independent of the provider SDK."""

import math
from collections.abc import Mapping
from dataclasses import dataclass

LIFECYCLE_GRACE_MINUTES = 60


@dataclass(frozen=True)
class DaytonaLifecycle:
    """Provider lifecycle windows for one sandbox, in whole minutes."""

    ttl_minutes: int
    auto_stop_interval: int
    auto_delete_interval: int

    def __post_init__(self) -> None:
        # A stopped sandbox must outlive its session: 0 makes the provider delete it on the
        # next stop, and a negative value disables deletion, so the sandbox leaks instead.
        if self.auto_delete_interval <= 0:
            raise ValueError("Daytona auto-delete interval must be positive")
        if self.auto_stop_interval <= 0:
            raise ValueError("Daytona auto-stop interval must be positive")
        if self.ttl_minutes < self.auto_stop_interval:
            raise ValueError("Daytona ttl_minutes must cover the auto-stop interval")

    @classmethod
    def of(cls, value: "DaytonaLifecycle | Mapping[str, int]") -> "DaytonaLifecycle":
        """Return ``value`` as a lifecycle; configuration arrives as a mapping."""
        return value if isinstance(value, DaytonaLifecycle) else cls(**value)

    def as_kwargs(self) -> dict[str, int]:
        """Return the lifecycle settings a deployment or provider request carries."""
        return {
            "ttl_minutes": self.ttl_minutes,
            "auto_stop_interval": self.auto_stop_interval,
            "auto_delete_interval": self.auto_delete_interval,
        }


def daytona_lifecycle(session_seconds: float) -> DaytonaLifecycle:
    """Return lifecycle windows that outlast a session of ``session_seconds``.

    ``session_seconds`` is the caller's longest tool, agent or verifier clock. The idle
    window and the hard TTL both cover it plus ``LIFECYCLE_GRACE_MINUTES``, so a sandbox is
    never stopped or expired while its session can still use it. A stopped sandbox survives
    the same grace window before the provider deletes it.
    """
    if not math.isfinite(session_seconds) or session_seconds <= 0:
        raise ValueError("session_seconds must be a positive number")
    minutes = math.ceil(session_seconds / 60) + LIFECYCLE_GRACE_MINUTES
    return DaytonaLifecycle(
        ttl_minutes=minutes, auto_stop_interval=minutes, auto_delete_interval=LIFECYCLE_GRACE_MINUTES
    )


def lifecycle_for_clock(
    declared: DaytonaLifecycle | Mapping[str, int] | None, session_seconds: float | None
) -> DaytonaLifecycle:
    """Return the lifecycle a deployment must configure for a session of ``session_seconds``.

    Without a declared lifecycle the session clock is required, and the derived windows
    outlast it. A declared lifecycle must outlast a known clock, because a shorter idle
    window or TTL stops and deletes the sandbox mid-session.
    """
    if declared is None:
        if session_seconds is None:
            raise ValueError("a Daytona deployment needs a session clock or a declared lifecycle")
        return daytona_lifecycle(session_seconds)
    lifecycle = DaytonaLifecycle.of(declared)
    if session_seconds is not None and min(lifecycle.auto_stop_interval, lifecycle.ttl_minutes) * 60 < session_seconds:
        raise ValueError("Daytona lifecycle must outlast the session clock")
    return lifecycle
