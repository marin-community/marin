# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""What a launcher's ``iris.cli.tracking`` options say about the Iris jobs it submits."""

from dataclasses import dataclass


@dataclass(frozen=True)
class TrackingOptions:
    """One launch's tags and description for the job it submits; None where the flag was absent.

    ``category`` and ``gh_issue`` are the ``--tracking-*`` tags, which the job's children inherit;
    ``description`` is ``--description``, the submitted job's own.
    """

    category: str | None = None
    gh_issue: str | None = None
    description: str | None = None
