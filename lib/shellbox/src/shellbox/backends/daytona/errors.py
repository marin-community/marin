# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Daytona provider causes expressed through the shared task error schema."""

import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import NotRequired, TypedDict

from daytona import DaytonaConflictError, DaytonaConnectionError, DaytonaError
from rigging.task_errors import ErrorIdentity, RetryDisposition, exception_identity

from shellbox.machine import MachineOperationFailed
from shellbox.task_errors import ERROR_CATEGORIES

DAYTONA_DELETE_OPERATION = "delete"


@asynccontextmanager
async def machine_errors(operation: str) -> AsyncIterator[None]:
    """Translate SDK failures before they leave the Shellbox backend."""
    try:
        yield
    except DaytonaError as error:
        raise MachineOperationFailed(
            "Machine provider operation failed", failure=daytona_operation_failure(error, operation=operation)
        ) from error


def daytona_operation_failure(error: DaytonaError, *, operation: str) -> ErrorIdentity:
    """Include safe provider diagnostics in a failure leaving the backend."""
    identity = daytona_error_identity(error, operation=operation)
    return identity.model_copy(update={"diagnostics": dict(daytona_error_diagnostics(error))})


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


DAYTONA_DIAGNOSTIC_CALLS = frozenset(
    {
        ("daytona._async.daytona", "create"),
        ("daytona._async.daytona", "_create"),
        ("daytona._async.daytona", "delete"),
        ("daytona._async.snapshot", "get"),
        ("daytona._async.snapshot", "create"),
        ("daytona._async.sandbox", "wait_for_sandbox_start"),
        ("daytona._async.process", "exec"),
        ("daytona._async.filesystem", "upload_file_stream"),
        ("daytona._async.filesystem", "download_file"),
        ("daytona_api_client_async.api.sandbox_api", "create_sandbox"),
        ("daytona_api_client_async.api.sandbox_api", "get_toolbox_proxy_url"),
        ("daytona_api_client_async.api.sandbox_api", "get_sandbox"),
    }
)
DAYTONA_RATE_LIMIT_HEADERS = frozenset(
    f"{prefix}-{throttler}"
    for prefix in ("x-ratelimit-limit", "x-ratelimit-remaining", "x-ratelimit-reset", "retry-after")
    for throttler in ("anonymous", "authenticated", "sandbox-create", "sandbox-lifecycle")
) | {"retry-after"}


_ERROR_CODE_PATTERN = re.compile(r"[A-Za-z0-9_.-]{1,64}")


class DaytonaErrorDiagnostics(TypedDict):
    provider_sdk_call: str
    provider_status_code: NotRequired[int]
    provider_error_code: NotRequired[str]
    provider_rate_limits: NotRequired[dict[str, int]]


def daytona_error_diagnostics(error: DaytonaError) -> DaytonaErrorDiagnostics:
    """Return the SDK call, status, error code and rate-limit metadata without response text.

    The message is left out because it can contain credential-bearing URLs; the error code is kept only when it
    looks like a machine-readable identifier."""
    diagnostics: DaytonaErrorDiagnostics = {"provider_sdk_call": "unknown"}
    if isinstance(error.status_code, int):
        diagnostics["provider_status_code"] = int(error.status_code)
    if isinstance(error.error_code, str) and _ERROR_CODE_PATTERN.fullmatch(error.error_code):
        diagnostics["provider_error_code"] = error.error_code
    rate_limits = {
        name.lower(): int(value)
        for name, value in (error.headers or {}).items()
        if name.lower() in DAYTONA_RATE_LIMIT_HEADERS
        and isinstance(value, str)
        and value.isascii()
        and value.isdecimal()
        and len(value) <= 12
    }
    if rate_limits:
        diagnostics["provider_rate_limits"] = rate_limits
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
