# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""How long Daytona keeps a sandbox alive around a Shellbox session."""

import math
from dataclasses import dataclass

# Minutes a sandbox keeps running past its caller's clock, on either side of the provider's idle stop.
LIFETIME_GRACE_MINUTES = 30
# An open machine renews activity this many times per idle window, because a guest command does not reset the
# provider's timer.
ACTIVITY_RENEWALS_PER_WINDOW = 3


@dataclass(frozen=True)
class DaytonaLifetime:
    """Daytona's own limits for one sandbox, in minutes.

    ``auto_stop_minutes`` bounds provider inactivity, which a running guest command does not reset, so it must
    outlive every gap between the caller's requests. ``auto_delete_minutes`` is the grace after a stop: a positive
    grace keeps a sandbox that a session may still hold from being deleted the moment it stops. ``ttl_minutes``
    caps the whole sandbox.
    """

    ttl_minutes: int
    auto_stop_minutes: int
    auto_delete_minutes: int

    def __post_init__(self) -> None:
        if self.ttl_minutes <= 0:
            raise ValueError("Daytona ttl_minutes must be positive")
        if self.auto_stop_minutes <= 0:
            raise ValueError("Daytona auto_stop_minutes must be positive")
        if self.auto_delete_minutes <= 0:
            raise ValueError(
                "Daytona auto_delete_minutes must be positive: a zero grace deletes a stopped sandbox that a "
                "session may still hold"
            )
        if self.ttl_minutes <= self.auto_stop_minutes:
            raise ValueError("Daytona ttl_minutes must outlive auto_stop_minutes")

    @classmethod
    def covering(cls, clock_seconds: float) -> "DaytonaLifetime":
        """A lifetime that outlives ``clock_seconds``, the caller's longest trial, agent, or tool clock."""
        if clock_seconds <= 0:
            raise ValueError(f"Daytona lifetime needs a positive clock, got {clock_seconds!r}")
        clock_minutes = math.ceil(clock_seconds / 60)
        return cls(
            ttl_minutes=clock_minutes + 2 * LIFETIME_GRACE_MINUTES,
            auto_stop_minutes=clock_minutes + LIFETIME_GRACE_MINUTES,
            auto_delete_minutes=LIFETIME_GRACE_MINUTES,
        )

    @property
    def activity_renewal_seconds(self) -> float:
        """How often an open machine renews the sandbox's provider activity."""
        return self.auto_stop_minutes * 60 / ACTIVITY_RENEWALS_PER_WINDOW

    def options(self) -> dict[str, int]:
        """The ``ShellboxConfig`` Daytona options that apply this lifetime."""
        return {
            "ttl_minutes": self.ttl_minutes,
            "auto_stop_minutes": self.auto_stop_minutes,
            "auto_delete_minutes": self.auto_delete_minutes,
        }
