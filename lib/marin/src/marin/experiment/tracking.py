# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The ``--tracking-*`` options a launcher takes to tag the Iris jobs it submits."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

import click
from iris.cluster.types import JOB_CATEGORIES, MAX_JOB_DESCRIPTION_CHARS, gh_issue_url

_Command = TypeVar("_Command", bound=Callable[..., Any])
_RETENTION = "Copied to Finelog and kept permanently: no credentials or sensitive content."


@dataclass(frozen=True)
class TrackingOptions:
    """One launch's ``--tracking-*`` values, as Iris job tags name them; None where the flag was absent."""

    category: str | None = None
    gh_issue: str | None = None
    description: str | None = None


def _gh_issue_callback(ctx: click.Context, param: click.Parameter, value: str | None) -> str | None:
    if value is None:
        return None
    try:
        return gh_issue_url(value)
    except ValueError as e:
        raise click.BadParameter(str(e), ctx=ctx, param=param) from e


def _description_callback(ctx: click.Context, param: click.Parameter, value: str | None) -> str | None:
    if value is not None and len(value) > MAX_JOB_DESCRIPTION_CHARS:
        raise click.BadParameter(
            f"{len(value)} characters; the limit is {MAX_JOB_DESCRIPTION_CHARS}", ctx=ctx, param=param
        )
    return value


def tracking_options(fn: _Command) -> _Command:
    """Add ``--tracking-category``, ``--tracking-gh-issue`` and ``--tracking-description``, as ``iris job run`` has them.

    ``fn`` receives ``tracking_category``, ``tracking_gh_issue`` (the lowercase issue URL) and
    ``tracking_description``, each None when its flag is absent. A category outside the fixed
    list, a malformed issue or an over-long description is a usage error.
    """
    for option in (
        click.option(
            "--tracking-description",
            default=None,
            callback=_description_callback,
            help=f"Iris job tag: free-form text on what the launch does, up to {MAX_JOB_DESCRIPTION_CHARS} characters. "
            + _RETENTION,
        ),
        click.option(
            "--tracking-gh-issue",
            default=None,
            callback=_gh_issue_callback,
            help="Iris job tag: the GitHub issue the launch is for, as its URL or <owner>/<repo>#<n>. " + _RETENTION,
        ),
        click.option(
            "--tracking-category",
            type=click.Choice(list(JOB_CATEGORIES)),
            default=None,
            help="Iris job tag: the kind of work, in place of the launcher's own category.",
        ),
    ):
        fn = option(fn)
    return fn
