# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Daytona provider causes expressed through the shared task error schema.

Callers classify persisted failures by exception class name, and the v2 SDK's
names (``ConnectionError``, ``RateLimitError``, ``ConflictError``) also name
other libraries' errors, so provisioning failures leave the machine factory
as ``MachineUnavailable`` or ``DaytonaProvisioningError`` with the SDK error as
their cause.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from http import HTTPStatus
from typing import TypedDict

from daytona import DaytonaConflictError, DaytonaConnectionError, DaytonaError, DaytonaTimeoutError
from daytona.v2 import DaytonaError as DaytonaV2Error
from rigging.task_errors import ErrorIdentity, RetryDisposition, exception_identity

from shellbox.machine import MachineUnavailable
from shellbox.task_errors import ERROR_CATEGORIES

DAYTONA_DELETE_OPERATION = "delete"
# Gateway and availability statuses a Daytona API request may return before or after running it.
GATEWAY_STATUS = frozenset({HTTPStatus.BAD_GATEWAY, HTTPStatus.SERVICE_UNAVAILABLE, HTTPStatus.GATEWAY_TIMEOUT})
# Daytona v2 error codes are short upper-case identifiers such as LIMIT_EXCEEDED.
ERROR_CODE_LIMIT = 64


def daytona_error_identity(error: Exception, *, operation: str) -> ErrorIdentity:
    """Classify SDK failures and eligible deletion conflicts."""
    identity = exception_identity(error, operation=operation, categories=ERROR_CATEGORIES)
    if identity.retry_disposition is RetryDisposition.PERMANENT:
        return identity
    if (isinstance(error, DaytonaConnectionError) and identity.provider_status_code is None) or (
        isinstance(error, DaytonaConflictError)
        and operation == DAYTONA_DELETE_OPERATION
        and identity.provider_status_code is None
    ):
        return identity.model_copy(update={"retry_disposition": RetryDisposition.TRANSIENT})
    return identity


def is_ambiguous_daytona_error(error: DaytonaError) -> bool:
    """Whether Daytona may have run a request whose answer never arrived.

    A lost connection, a gateway status and a timeout are ambiguous. Repeat such a request
    only when it is idempotent, or read its effect back first.
    """
    return isinstance(error, (DaytonaConnectionError, DaytonaTimeoutError)) or error.status_code in GATEWAY_STATUS


DAYTONA_DIAGNOSTIC_CALLS = frozenset(
    {
        ("daytona.v2.daytona", "create"),
        ("daytona.v2.daytona", "delete"),
        ("daytona.v2.daytona", "find_by_name"),
        ("daytona.v2.services", "get"),
        ("daytona.v2.services", "pull"),
        ("daytona.v2.services", "build_from_context"),
        ("daytona.v2.process", "run"),
        ("daytona.v2.process", "start"),
        ("daytona.v2.process", "stream_logs"),
        ("daytona.v2.process", "write_stdin"),
        ("daytona.v2.process", "kill_all"),
        ("daytona.v2.filesystem", "write_bytes"),
        ("daytona.v2.filesystem", "read_bytes"),
        ("daytona.v2.filesystem", "upload_file"),
        ("daytona.v2.filesystem", "download_file"),
        ("daytona.v2.sandbox", "reset_idle_timer"),
    }
)


class DaytonaErrorDiagnostics(TypedDict, total=False):
    provider_sdk_call: str
    provider_retry_after_seconds: int
    provider_error_code: str


def daytona_error_diagnostics(error: BaseException) -> DaytonaErrorDiagnostics:
    """Return the SDK call, retry hint and error code of the first Daytona error in ``error``'s causes.

    Shellbox raises provider failures under its own types, so the SDK error can be a cause
    of the error a caller sees. Response text is never read.
    """
    provider_error: BaseException | None = error
    seen = set()
    while not isinstance(provider_error, DaytonaV2Error):
        if provider_error is None or id(provider_error) in seen:
            return {}
        seen.add(id(provider_error))
        provider_error = provider_error.__cause__
    diagnostics: DaytonaErrorDiagnostics = {"provider_sdk_call": "unknown"}
    retry_after = provider_error.retry_after_seconds
    if type(retry_after) is int and retry_after >= 0:
        diagnostics["provider_retry_after_seconds"] = retry_after
    code = provider_error.code
    if isinstance(code, str) and code.isascii() and code.isidentifier() and len(code) <= ERROR_CODE_LIMIT:
        diagnostics["provider_error_code"] = code
    # This identifies an SDK call, not the HTTP phase of a compound operation.
    nested_error: BaseException | None = provider_error
    seen = set()
    while nested_error is not None and id(nested_error) not in seen:
        seen.add(id(nested_error))
        traceback = nested_error.__traceback__
        while traceback is not None:
            frame = traceback.tb_frame
            call = (frame.f_globals.get("__name__"), frame.f_code.co_name)
            if call in DAYTONA_DIAGNOSTIC_CALLS:
                diagnostics["provider_sdk_call"] = ".".join(call)
            traceback = traceback.tb_next
        # The SDK translates HTTP errors with `raise ... from None`.
        nested_error = nested_error.__cause__ or nested_error.__context__
    return diagnostics


class DaytonaProvisioningError(RuntimeError):
    """Daytona refused to prepare, create or delete a sandbox, or an image or sandbox failed."""


@asynccontextmanager
async def provisioning_failures(action: str) -> AsyncIterator[None]:
    """Raise a provider error from ``action`` as ``MachineUnavailable`` when a retry may succeed.

    A lost or timed-out request, a throttle, a full limit, a conflict and a server error
    are transient; any other failure raises ``DaytonaProvisioningError``.
    """
    try:
        yield
    except DaytonaError as error:
        if daytona_error_identity(error, operation=action).retry_disposition is RetryDisposition.TRANSIENT:
            raise MachineUnavailable(f"Daytona cannot {action}: {error}") from error
        raise DaytonaProvisioningError(f"Daytona could not {action}: {error}") from error
