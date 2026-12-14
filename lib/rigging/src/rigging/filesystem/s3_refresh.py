# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reload rejected credential_process keys on cached S3 clients.

Both SDKs cache credentials on the request signer. Replace that reference
before signing a retry, including for process profiles without an expiration.
Only the credential object's identity goes into the request context.
"""

from typing import Self

import botocore.session
from aiobotocore.hooks import AioHierarchicalEmitter
from aiobotocore.session import AioSession
from botocore.credentials import ProcessProvider
from botocore.exceptions import CredentialRetrievalError

from rigging.timing import ExponentialBackoff

_CREDENTIALS_ID = "rigging_process_credentials_id"
_RELOADS = "rigging_process_reloads"
_RELOAD_PENDING = "rigging_reload_process"
_BEFORE_SIGN = "before-sign.s3"
_NEEDS_RETRY = "needs-retry.s3"
_REJECTED = frozenset({"InvalidAccessKeyId", "ExpiredToken", "InvalidToken", "TokenRefreshRequired"})
# A HEAD response has no body, so botocore reports only the status code. That
# 403 may also be a real denial, so it gets a single reload.
_HEAD_FORBIDDEN = "403"
_MAX_RELOADS = 2
_MAX_HEAD_RELOADS = 1
_BACKOFF = ExponentialBackoff(initial=0.5, maximum=2, factor=2, jitter=0.25)


def _retry_rejected_key(response, request_dict, **kwargs) -> float | None:
    """Return the retry delay in seconds, or None to defer to the SDK."""
    context = request_dict["context"]
    if response is None or _CREDENTIALS_ID not in context:
        return None
    code = response[1].get("Error", {}).get("Code")
    if code in _REJECTED:
        max_reloads = _MAX_RELOADS
    elif code == _HEAD_FORBIDDEN and request_dict["method"] == "HEAD":
        max_reloads = _MAX_HEAD_RELOADS
    else:
        return None
    reloads = context.get(_RELOADS, 0)
    if reloads >= max_reloads:
        return None
    context[_RELOADS] = reloads + 1
    context[_RELOAD_PENDING] = True
    # The SDK sleeps, rewinds the request body and signs the original request again.
    return _BACKOFF.interval(reloads)


def _record_credentials_and_take_reload(request, signer) -> bool:
    """Record the signer's process credentials on the request; return whether a reload is due."""
    credentials = signer._credentials
    if credentials is None or credentials.method != ProcessProvider.METHOD:
        return False
    context = request.context
    previous = context.get(_CREDENTIALS_ID)
    context[_CREDENTIALS_ID] = id(credentials)
    return context.pop(_RELOAD_PENDING, False) and previous == id(credentials)


def _replace_credentials(request, signer, credentials) -> None:
    if credentials is None:
        raise CredentialRetrievalError(provider=ProcessProvider.METHOD, error_msg="credential_process disappeared")
    # A concurrent request may have already replaced the rejected credentials.
    if request.context[_CREDENTIALS_ID] == id(signer._credentials):
        signer._credentials = credentials
    request.context[_CREDENTIALS_ID] = id(signer._credentials)


def register_s3_refresh(session: botocore.session.Session) -> None:
    """Retry rejected conditional operations with the session's original provider."""

    def before_sign(request, request_signer, **kwargs):
        if _record_credentials_and_take_reload(request, request_signer):
            provider = session.get_component("credential_provider").get_provider(ProcessProvider.METHOD)
            _replace_credentials(request, request_signer, provider.load())

    session.register(_BEFORE_SIGN, before_sign)
    session.register(_NEEDS_RETRY, _retry_rejected_key)


class S3RefreshHooks(AioHierarchicalEmitter):
    """Per-session hooks passed through s3fs to aiobotocore."""

    def __init__(self, profile: str | None = None):
        super().__init__()
        self.profile = profile
        self.register(_BEFORE_SIGN, self._before_sign)
        self.register(_NEEDS_RETRY, _retry_rejected_key)

    def _register_section(self, event_name, handler, unique_id, unique_id_uses_count, section):
        # s3fs builds a new AioSession around this emitter on refresh, and each
        # session registers botocore's builtin handlers again.
        if unique_id is None and handler in self._handlers.prefix_search(event_name):
            return
        super()._register_section(event_name, handler, unique_id, unique_id_uses_count, section)

    async def _before_sign(self, request, request_signer, **kwargs):
        if _record_credentials_and_take_reload(request, request_signer):
            session = AioSession(profile=self.profile)
            provider = session.get_component("credential_provider").get_provider(ProcessProvider.METHOD)
            _replace_credentials(request, request_signer, await provider.load())

    def __repr__(self) -> str:
        # fsspec keys its filesystem cache by the repr of the storage options.
        return f"S3RefreshHooks({self.profile!r})"

    def __reduce__(self) -> tuple[type[Self], tuple[str | None]]:
        # Workers build fresh session handlers when a filesystem crosses processes.
        return type(self), (self.profile,)
