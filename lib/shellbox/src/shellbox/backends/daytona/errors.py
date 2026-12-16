# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Daytona provider causes expressed through the shared task error schema."""

import re
import time
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any, NotRequired, TypedDict

from daytona import AsyncSandbox, DaytonaConflictError, DaytonaConnectionError, DaytonaError, SandboxState
from rigging.task_errors import ErrorIdentity, RetryDisposition, exception_identity

from shellbox.machine import MachineOperationFailed
from shellbox.task_errors import ERROR_CATEGORIES

DAYTONA_CREATE_OPERATION = "create"
DAYTONA_DELETE_OPERATION = "delete"


@asynccontextmanager
async def machine_errors(operation: str, sandbox: AsyncSandbox | None = None) -> AsyncIterator[None]:
    """Translate SDK failures before they leave the Shellbox backend, recording the operation's sandbox."""
    started = time.monotonic()
    try:
        yield
    except DaytonaError as error:
        failure = daytona_operation_failure(
            error, operation=operation, elapsed=time.monotonic() - started, sandbox=sandbox
        )
        raise MachineOperationFailed("Machine provider operation failed", failure=failure) from error


class DaytonaOperationDiagnostics(TypedDict):
    provider_operation: str
    provider_elapsed: float
    sandbox_id: NotRequired[str]
    sandbox_state: NotRequired[str]


def daytona_operation_failure(
    error: DaytonaError, *, operation: str, elapsed: float, sandbox: AsyncSandbox | None = None
) -> ErrorIdentity:
    """Include safe provider diagnostics in a failure leaving the backend.

    A rollout's stored failure names its own phase, such as ``grade``; ``provider_operation`` names the
    machine operation inside it. ``sandbox_state`` is the state Shellbox last read, not a fresh probe."""
    identity = daytona_error_identity(error, operation=operation)
    operation_diagnostics: DaytonaOperationDiagnostics = {
        "provider_operation": operation,
        "provider_elapsed": round(elapsed, 3),
    }
    if sandbox is not None:
        operation_diagnostics["sandbox_id"] = sandbox.id
        if sandbox.state is not None:
            operation_diagnostics["sandbox_state"] = SandboxState(sandbox.state).value
    return identity.model_copy(update={"diagnostics": {**daytona_error_diagnostics(error), **operation_diagnostics}})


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


DAYTONA_REQUEST_ID_HEADERS = ("x-request-id", "x-amz-cf-id")
"""Response headers that identify a request, in order of preference. Daytona's API answers through CloudFront,
which sets ``x-amz-cf-id``; the toolbox proxy sets neither."""

_ERROR_CODE_PATTERN = re.compile(r"[A-Za-z0-9_.-]{1,64}")
_REQUEST_ID_PATTERN = re.compile(r"[A-Za-z0-9_.:=-]{1,128}")


class DaytonaErrorDiagnostics(TypedDict):
    provider_sdk_call: str
    provider_status_code: NotRequired[int]
    provider_error_code: NotRequired[str]
    provider_rate_limits: NotRequired[dict[str, int]]
    provider_request_id: NotRequired[str]


def _request_id(headers: Mapping[str, Any]) -> str | None:
    lowered = {str(name).lower(): value for name, value in headers.items()}
    for name in DAYTONA_REQUEST_ID_HEADERS:
        value = lowered.get(name)
        if isinstance(value, str) and _REQUEST_ID_PATTERN.fullmatch(value):
            return value
    return None


def daytona_error_diagnostics(error: DaytonaError) -> DaytonaErrorDiagnostics:
    """Return the SDK call, status, error code, request ID and rate-limit metadata without response text.

    The message is left out because it can contain credential-bearing URLs; the error code and request ID are
    kept only when they look like machine-readable identifiers. The request ID comes from the outermost error or
    wrapped cause whose response carried one."""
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
        nested_headers = getattr(nested_error, "headers", None)
        if "provider_request_id" not in diagnostics and isinstance(nested_headers, Mapping):
            request_id = _request_id(nested_headers)
            if request_id is not None:
                diagnostics["provider_request_id"] = request_id
        traceback = nested_error.__traceback__
        while traceback is not None:
            frame = traceback.tb_frame
            call = (frame.f_globals.get("__name__"), frame.f_code.co_name)
            if call in DAYTONA_DIAGNOSTIC_CALLS:
                diagnostics["provider_sdk_call"] = ".".join(call)
            traceback = traceback.tb_next
        # The SDK translates HTTP errors with `raise ... from None`.
        nested_error = nested_error.__cause__ or (
            nested_error.__context__ if nested_error.__suppress_context__ else None
        )
    return diagnostics
