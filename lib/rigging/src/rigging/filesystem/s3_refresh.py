# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reload rejected credential_process keys on cached S3 clients.

Both SDKs cache credentials on the request signer. Replace that reference
before signing a retry, including for process profiles without an expiration.
Only the credential object's identity goes into the request context.
"""

from typing import Any

import botocore.session
from aiobotocore.hooks import AioHierarchicalEmitter
from aiobotocore.session import AioSession
from botocore.credentials import ProcessProvider
from botocore.exceptions import CredentialRetrievalError

from rigging.timing import ExponentialBackoff

_REJECTED = frozenset(
    {"InvalidAccessKeyId", "ExpiredToken", "ExpiredTokenException", "InvalidToken", "TokenRefreshRequired"}
)
_MAX_RELOADS = 2
_BACKOFF = ExponentialBackoff(initial=0.5, maximum=2, factor=2, jitter=0.25)


def _retry_rejected_key(response, request_dict, **kwargs) -> float | None:
    context = request_dict["context"]
    if response is None or "process_credentials_id" not in context:
        return None
    if response[1].get("Error", {}).get("Code") not in _REJECTED:
        return None
    reloads = context.get("process_reloads", 0)
    if reloads >= _MAX_RELOADS:
        return None
    context["process_reloads"] = reloads + 1
    context["reload_process"] = True
    # The SDK sleeps, rewinds the request body and signs the original request again.
    return _BACKOFF.interval(reloads)


def _needs_reload(request, signer) -> bool:
    credentials = signer._credentials
    if credentials is None or credentials.method != ProcessProvider.METHOD:
        return False
    context = request.context
    previous = context.get("process_credentials_id")
    context["process_credentials_id"] = id(credentials)
    return context.pop("reload_process", False) and previous == id(credentials)


def _replace_credentials(request, signer, credentials) -> None:
    if credentials is None:
        raise CredentialRetrievalError(provider=ProcessProvider.METHOD, error_msg="credential_process disappeared")
    # A concurrent request may have already replaced the rejected credentials.
    if request.context["process_credentials_id"] == id(signer._credentials):
        signer._credentials = credentials
    request.context["process_credentials_id"] = id(signer._credentials)


def register_s3_refresh(session: botocore.session.Session) -> None:
    """Retry rejected conditional operations with the session's original provider."""

    def before_sign(request, request_signer, **kwargs):
        if _needs_reload(request, request_signer):
            provider = session.get_component("credential_provider").get_provider(ProcessProvider.METHOD)
            _replace_credentials(request, request_signer, provider.load())

    session.register("before-sign.s3", before_sign)
    session.register("needs-retry.s3", _retry_rejected_key)


class S3RefreshHooks(AioHierarchicalEmitter):
    """Per-session hooks passed through s3fs to aiobotocore."""

    def __init__(self, profile: str | None = None):
        super().__init__()
        self.profile = profile
        self.register("before-sign.s3", self._before_sign)
        self.register("needs-retry.s3", _retry_rejected_key)

    async def _before_sign(self, request, request_signer, **kwargs):
        if _needs_reload(request, request_signer):
            session = AioSession(profile=self.profile)
            provider = session.get_component("credential_provider").get_provider(ProcessProvider.METHOD)
            _replace_credentials(request, request_signer, await provider.load())

    def __repr__(self) -> str:
        # fsspec keys its filesystem cache by the repr of the storage options.
        return f"S3RefreshHooks({self.profile!r})"

    def __reduce__(self) -> Any:
        # Workers build fresh session handlers when a filesystem crosses processes.
        return type(self), (self.profile,)
