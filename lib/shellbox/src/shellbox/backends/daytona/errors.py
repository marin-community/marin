# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Daytona provider causes expressed through the shared task error schema.

Callers classify persisted failures by exception class name, and the v2 SDK's
names (``ConnectionError``, ``RateLimitError``, ``ConflictError``) also name
other libraries' errors, so provisioning failures leave the machine factory
under Shellbox types with the SDK error as their cause.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from http import HTTPStatus
from typing import NotRequired, TypedDict

from daytona import (
    DaytonaConflictError,
    DaytonaConnectionError,
    DaytonaError,
    DaytonaRateLimitError,
    DaytonaTimeoutError,
)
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


class DaytonaErrorDiagnostics(TypedDict):
    provider_sdk_call: str
    provider_retry_after_seconds: NotRequired[int]
    provider_error_code: NotRequired[str]


def daytona_error_diagnostics(error: DaytonaV2Error) -> DaytonaErrorDiagnostics:
    """Return the SDK call, retry hint and error code without response text."""
    diagnostics: DaytonaErrorDiagnostics = {"provider_sdk_call": "unknown"}
    retry_after = error.retry_after_seconds
    if type(retry_after) is int and retry_after >= 0:
        diagnostics["provider_retry_after_seconds"] = retry_after
    code = error.code
    if isinstance(code, str) and code.isascii() and code.isidentifier() and len(code) <= ERROR_CODE_LIMIT:
        diagnostics["provider_error_code"] = code
    # This identifies an SDK call, not the HTTP phase of a compound operation.
    nested_error: BaseException | None = error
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


class DaytonaCapacityExhausted(RuntimeError):
    """Daytona refused a sandbox or image for the account's capacity or request rate."""


class DaytonaProvisioningError(RuntimeError):
    """Daytona could not prepare, create or delete a sandbox, or an image or sandbox failed."""


@asynccontextmanager
async def provisioning_failures(action: str) -> AsyncIterator[None]:
    """Raise a provider error from ``action`` under a Shellbox type.

    A lost or timed-out request, or a server error, raises ``MachineUnavailable``, as a command's
    does; a capacity or rate refusal raises ``DaytonaCapacityExhausted``; any other failure raises
    ``DaytonaProvisioningError``.
    """
    try:
        yield
    except DaytonaRateLimitError as error:
        raise DaytonaCapacityExhausted(f"Daytona cannot {action}: {error}") from error
    except DaytonaError as error:
        if is_ambiguous_daytona_error(error) or (error.status_code or 0) >= HTTPStatus.INTERNAL_SERVER_ERROR:
            raise MachineUnavailable(f"Lost the connection to Daytona while trying to {action}: {error}") from error
        raise DaytonaProvisioningError(f"Daytona could not {action}: {error}") from error
