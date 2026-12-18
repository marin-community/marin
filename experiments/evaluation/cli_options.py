# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared Click options for evaluation launch commands."""

from collections.abc import Callable
from typing import Any, TypeVar

import click

_Command = TypeVar("_Command", bound=Callable[..., Any])


def secret_ref_option(fn: _Command) -> _Command:
    """Attach repeatable ``--secret-ref`` for OpenBao KV v2 secret refs."""
    return click.option(
        "--secret-ref",
        "secret_refs",
        multiple=True,
        help="OpenBao KV v2 secret ref to fetch at orchestrator startup with SecretBehavior.ISOLATE "
        "(for example --secret-ref secret/tasks/users/me/evals). Repeatable.",
    )(fn)
