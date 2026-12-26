# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The routing key that pins one attempt's model requests to one data-parallel rank."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any
from urllib.parse import quote

SESSION_ID_HEADER = "X-Session-ID"
"""HTTP header carrying the attempt's stable routing key for session-aware DP servers."""

_SESSION_ID: ContextVar[str | None] = ContextVar("rolloutengine_session_id", default=None)


@contextmanager
def session_id_scope(session_id: str) -> Iterator[None]:
    """Bind ``session_id`` for all model requests issued within the current async task tree."""
    token = _SESSION_ID.set(session_id)
    try:
        yield
    finally:
        _SESSION_ID.reset(token)


def pop_request_extra_headers(options: dict[str, Any]) -> dict[str, str]:
    """Pop ``extra_headers`` from ``options`` and attach the attempt's session id when one is bound.

    The id is percent-encoded: a rollout id is an unrestricted string, while an HTTP header value
    cannot carry non-ASCII text or line breaks.
    """
    headers: dict[str, str] = dict(options.pop("extra_headers", None) or {})
    session_id = _SESSION_ID.get()
    if session_id is not None:
        headers[SESSION_ID_HEADER] = quote(session_id, safe="")
    return headers
