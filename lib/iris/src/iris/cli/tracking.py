# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The options that tag and describe a job: ``iris job run`` and every launcher that submits jobs take these."""

from collections.abc import Callable
from typing import Any, TypeVar

import click

from iris.cluster.types import MAX_JOB_DESCRIPTION_CHARS, JobCategory, gh_issue_url

_Command = TypeVar("_Command", bound=Callable[..., Any])
_FINELOG_NOTICE = "This is copied to Finelog; do not include sensitive content."


def _normalize_gh_issue(ctx: click.Context, param: click.Parameter, value: str | None) -> str | None:
    if value is None:
        return None
    try:
        return gh_issue_url(value)
    except ValueError as e:
        raise click.BadParameter(str(e)) from e


def _check_description(ctx: click.Context, param: click.Parameter, value: str | None) -> str | None:
    if value is not None and len(value) > MAX_JOB_DESCRIPTION_CHARS:
        raise click.BadParameter(f"{len(value)} characters; the limit is {MAX_JOB_DESCRIPTION_CHARS}")
    return value


def tracking_category_option(fn: _Command) -> _Command:
    """Add ``--tracking-category`` to a click command.

    ``fn`` receives ``tracking_category`` (a ``JobCategory`` value), None when the flag is absent. A
    category outside the list is a usage error.
    """
    return click.option(
        "--tracking-category",
        type=click.Choice([category.value for category in JobCategory]),
        default=None,
        help="Job tag: the kind of work; on a root job, what the whole job tree is for. Child jobs inherit it. "
        + _FINELOG_NOTICE,
    )(fn)


def tracking_gh_issue_option(fn: _Command) -> _Command:
    """Add ``--tracking-gh-issue`` to a click command.

    ``fn`` receives ``tracking_gh_issue`` (the lowercase issue URL), None when the flag is absent. A
    malformed issue is a usage error.
    """
    return click.option(
        "--tracking-gh-issue",
        type=str,
        default=None,
        callback=_normalize_gh_issue,
        help="Job tag: the GitHub issue the job is for, as https://github.com/<owner>/<repo>/issues/<n> or "
        "<owner>/<repo>#<n> (stored as the URL). Child jobs inherit it. " + _FINELOG_NOTICE,
    )(fn)


def tracking_options(fn: _Command) -> _Command:
    """Add ``--tracking-category`` and ``--tracking-gh-issue``, the two job tags, to a click command."""
    return tracking_category_option(tracking_gh_issue_option(fn))


def description_option(fn: _Command) -> _Command:
    """Add ``--description``, the job's own free-form description, to a click command.

    ``fn`` receives ``description``, None when the flag is absent. One over
    ``MAX_JOB_DESCRIPTION_CHARS`` characters is a usage error.
    """
    return click.option(
        "--description",
        type=str,
        default=None,
        callback=_check_description,
        help=f"Free-form text on what this job does, up to {MAX_JOB_DESCRIPTION_CHARS} characters. Child jobs do "
        "not inherit it. " + _FINELOG_NOTICE,
    )(fn)
