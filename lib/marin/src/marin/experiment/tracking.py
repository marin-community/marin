# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""A launch's ``--tracking-*`` values, as a launcher hands them to the code that submits its Iris jobs."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TrackingOptions:
    """One launch's ``iris.cli.tracking.tracking_options`` values, as Iris job tags name them; None where absent."""

    category: str | None = None
    gh_issue: str | None = None
    description: str | None = None
