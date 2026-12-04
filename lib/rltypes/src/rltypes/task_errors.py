# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Task error types, retry classification, and shared retry delay.

Frameworks own their remaining category names and compose them with the shared
map. No framework exception classes are imported here; transport and provider
causes are classified through exception MRO names and status protocols.
"""

import math
import random
from collections.abc import Mapping
from enum import StrEnum
from ssl import SSLCertVerificationError
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field


class ErrorCategory(StrEnum):
    """Semantic category for a persisted task exception."""

    INFRASTRUCTURE = "infrastructure"  # Outside the agent; SkyRL masks by default.
    AGENT = "agent"  # Attributable to the agent; SkyRL defaults to zero reward.
    PASSTHROUGH = "passthrough"  # Usable work remains; SkyRL defaults to the verifier reward.
    UNKNOWN = "unknown"  # Requires the consumer's configured fallback.


# Maps are keyed by exception class name, not by class. Keying by class would
# make rltypes import the heavy framework and SDK packages that raise these
# errors, and would fix Harbor's exception types at the lowest layer of the
# dependency stack. Persisted task records also carry only the name.
# TODO: after the task-error cleanup, move the Harbor-specific names below into
# the framework that owns them, leaving only names that several producers share.
API_CONNECTION_ERROR = "APIConnectionError"
API_TIMEOUT_ERROR = "APITimeoutError"
AGENT_SETUP_TIMEOUT_ERROR = "AgentSetupTimeoutError"
AGENT_TIMEOUT_ERROR = "AgentTimeoutError"
CONTEXT_LENGTH_EXCEEDED_ERROR = "ContextLengthExceededError"
ENVIRONMENT_START_TIMEOUT_ERROR = "EnvironmentStartTimeoutError"
INTERNAL_SERVER_ERROR = "InternalServerError"
REWARD_FILE_EMPTY_ERROR = "RewardFileEmptyError"
REWARD_FILE_NOT_FOUND_ERROR = "RewardFileNotFoundError"
TRIAL_TIMEOUT_ERROR = "TrialTimeoutError"
VERIFIER_OUTPUT_PARSE_ERROR = "VerifierOutputParseError"
VERIFIER_RUNTIME_ERROR = "VerifierRuntimeError"
VERIFIER_TIMEOUT_ERROR = "VerifierTimeoutError"


SHARED_ERROR_CATEGORIES = MappingProxyType(
    {
        API_CONNECTION_ERROR: ErrorCategory.INFRASTRUCTURE,
        API_TIMEOUT_ERROR: ErrorCategory.INFRASTRUCTURE,
        AGENT_SETUP_TIMEOUT_ERROR: ErrorCategory.INFRASTRUCTURE,
        AGENT_TIMEOUT_ERROR: ErrorCategory.AGENT,
        CONTEXT_LENGTH_EXCEEDED_ERROR: ErrorCategory.AGENT,
        ENVIRONMENT_START_TIMEOUT_ERROR: ErrorCategory.INFRASTRUCTURE,
        INTERNAL_SERVER_ERROR: ErrorCategory.INFRASTRUCTURE,
        REWARD_FILE_EMPTY_ERROR: ErrorCategory.INFRASTRUCTURE,
        REWARD_FILE_NOT_FOUND_ERROR: ErrorCategory.INFRASTRUCTURE,
        TRIAL_TIMEOUT_ERROR: ErrorCategory.INFRASTRUCTURE,
        VERIFIER_OUTPUT_PARSE_ERROR: ErrorCategory.INFRASTRUCTURE,
        VERIFIER_RUNTIME_ERROR: ErrorCategory.INFRASTRUCTURE,
        VERIFIER_TIMEOUT_ERROR: ErrorCategory.UNKNOWN,
    }
)


def compose_error_categories(*sources: Mapping[str, ErrorCategory]) -> Mapping[str, ErrorCategory]:
    """Compose category maps, rejecting names owned by more than one source."""
    categories: dict[str, ErrorCategory] = {}
    for source in sources:
        duplicates = categories.keys() & source.keys()
        if duplicates:
            raise ValueError(f"Task error names have multiple owners: {sorted(duplicates)}")
        categories.update(source)
    return MappingProxyType(categories)


def error_category(exception_type: str, *, categories: Mapping[str, ErrorCategory]) -> ErrorCategory:
    return categories.get(exception_type, ErrorCategory.UNKNOWN)


def setup_exit_is_task_failure(exit_code: int) -> bool:
    """Identify a setup script failure below the shell's signal-exit range."""
    return 0 < exit_code < 128


def errors_by_category(category: ErrorCategory, *, categories: Mapping[str, ErrorCategory]) -> frozenset[str]:
    return frozenset(name for name, value in categories.items() if value == category)


def known_error_types(*, categories: Mapping[str, ErrorCategory]) -> frozenset[str]:
    return frozenset(categories)


DEFAULT_RETRY_EXCLUSIONS = frozenset(
    {
        AGENT_TIMEOUT_ERROR,
        VERIFIER_TIMEOUT_ERROR,
        REWARD_FILE_NOT_FOUND_ERROR,
        REWARD_FILE_EMPTY_ERROR,
        VERIFIER_OUTPUT_PARSE_ERROR,
    }
)


class RetrySettings(BaseModel):
    """Retry budget and name filters shared by task execution paths."""

    max_retries: int = Field(default=0, ge=0)
    include_exceptions: set[str] | None = Field(default=None, description="No name inclusion filter when None")
    exclude_exceptions: set[str] | None = Field(
        default_factory=lambda: set(DEFAULT_RETRY_EXCLUSIONS),
        description="Excluded names take precedence over included names",
    )
    wait_multiplier: float = Field(default=1.0, ge=1, allow_inf_nan=False)
    min_wait_sec: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    max_wait_sec: float = Field(default=60.0, ge=0, allow_inf_nan=False)
    jitter: float = Field(default=0.1, ge=0, lt=1, allow_inf_nan=False)


class RetryDisposition(StrEnum):
    TRANSIENT = "transient"
    PERMANENT = "permanent"
    UNKNOWN = "unknown"


_TRANSIENT_HTTP_STATUS = frozenset({408, 409, 429, *range(500, 600)})
_PERMANENT_HTTP_STATUS = frozenset({400, 401, 403, 405, 422})
_PERMANENT_HTTPX_ERRORS = frozenset({"LocalProtocolError", "UnsupportedProtocol"})
_TRANSIENT_HTTPX_ERRORS = frozenset({"NetworkError", "TimeoutException", "RemoteProtocolError"})


def _has_httpx_base(error: BaseException, names: frozenset[str]) -> bool:
    return any(cls.__module__.startswith("httpx") and cls.__name__ in names for cls in type(error).__mro__)


def http_retry_disposition(status_code: int | None) -> RetryDisposition:
    """Classify a provider status without using its response text."""
    if status_code in _TRANSIENT_HTTP_STATUS:
        return RetryDisposition.TRANSIENT
    if status_code in _PERMANENT_HTTP_STATUS:
        return RetryDisposition.PERMANENT
    return RetryDisposition.UNKNOWN


SHARED_RETRYABLE_ERROR_TYPES = frozenset(
    {
        API_CONNECTION_ERROR,
        API_TIMEOUT_ERROR,
        INTERNAL_SERVER_ERROR,
        ENVIRONMENT_START_TIMEOUT_ERROR,
        AGENT_SETUP_TIMEOUT_ERROR,
        TRIAL_TIMEOUT_ERROR,
    }
)


def retry_disposition_from_record(
    exception_type: str,
    cause_type: str | None,
    provider_status_code: int | None,
    *,
    retryable_error_types: frozenset[str] = SHARED_RETRYABLE_ERROR_TYPES,
) -> RetryDisposition:
    """Classify records without a disposition, honoring provider status and cause boundaries."""
    if provider_status_code is not None:
        return http_retry_disposition(provider_status_code)
    if cause_type is None and exception_type in retryable_error_types:
        return RetryDisposition.TRANSIENT
    return RetryDisposition.UNKNOWN


class ErrorIdentity(BaseModel):
    """Persisted task failure identity, independent of training treatment."""

    model_config = ConfigDict(frozen=True)

    exception_type: str
    category: ErrorCategory = Field(
        default_factory=lambda data: error_category(data["exception_type"], categories=SHARED_ERROR_CATEGORIES)
    )
    diagnostics: dict[str, Any] = Field(default_factory=dict)
    cause_type: str | None = None
    operation: str | None = None
    provider_status_code: int | None = None
    retry_disposition: RetryDisposition = Field(
        default_factory=lambda data: retry_disposition_from_record(
            data["exception_type"], data["cause_type"], data["provider_status_code"]
        )
    )


@runtime_checkable
class HttpStatusError(Protocol):
    """Provider exceptions that expose a response status independently of text."""

    @property
    def status_code(self) -> int | None: ...


@runtime_checkable
class RetryDispositionSource(Protocol):
    """An exception whose producer classifies its own retry disposition."""

    def retry_disposition(self) -> RetryDisposition: ...


def exception_identity(
    error: BaseException,
    *,
    operation: str | None = None,
    categories: Mapping[str, ErrorCategory] = SHARED_ERROR_CATEGORIES,
    retryable_error_types: frozenset[str] = SHARED_RETRYABLE_ERROR_TYPES,
) -> ErrorIdentity:
    """Capture safe exception names and retryability from provider causes."""
    cause = error.__cause__ or (error.__context__ if isinstance(error, HttpStatusError) else None)
    disposition = RetryDisposition.UNKNOWN
    status_code = None
    current: BaseException | None = error
    seen = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, HttpStatusError):
            status = current.status_code
            if isinstance(status, int) and 100 <= status <= 599:
                status_code = int(status)
                disposition = http_retry_disposition(status)
                break
            # SDKs can translate transport exceptions with `raise ... from None`.
            current = current.__cause__ or current.__context__
            continue
        if isinstance(current, (PermissionError, FileNotFoundError, SSLCertVerificationError)) or _has_httpx_base(
            current, _PERMANENT_HTTPX_ERRORS
        ):
            disposition = RetryDisposition.PERMANENT
            break
        if isinstance(current, (TimeoutError, ConnectionError)) or _has_httpx_base(current, _TRANSIENT_HTTPX_ERRORS):
            disposition = RetryDisposition.TRANSIENT
        current = current.__cause__
    exception_type = type(error).__name__
    cause_type = None if cause is None else type(cause).__name__
    named_timeout = (
        isinstance(error, TimeoutError)
        and exception_type in categories
        and status_code is None
        and disposition is not RetryDisposition.PERMANENT
    )
    if named_timeout or disposition is RetryDisposition.UNKNOWN:
        disposition = retry_disposition_from_record(
            exception_type,
            None if named_timeout else cause_type,
            status_code,
            retryable_error_types=retryable_error_types,
        )
    if isinstance(error, RetryDispositionSource):
        # The exception's producer owns its disposition; keep it unless provider
        # status or a permanent cause already decided.
        if status_code is None and disposition is not RetryDisposition.PERMANENT:
            disposition = error.retry_disposition()
    return ErrorIdentity(
        exception_type=exception_type,
        category=error_category(exception_type, categories=categories),
        cause_type=cause_type,
        operation=operation,
        retry_disposition=disposition,
        provider_status_code=status_code,
    )


def retry_delay(failure: ErrorIdentity | None, settings: RetrySettings, retries: int) -> float | None:
    """Return the shared retry delay, or None for a terminal attempt.

    Only transient dispositions retry, within the configured budget and backoff.
    Excluded names always win, and an include list selects only its names;
    permanent and unknown failures stay terminal.
    """
    if failure is None or retries >= settings.max_retries:
        return None
    if failure.retry_disposition is not RetryDisposition.TRANSIENT:
        return None
    names = {failure.exception_type, failure.cause_type} - {None}
    if names.intersection(settings.exclude_exceptions or ()):
        return None
    if settings.include_exceptions is not None and not names.intersection(settings.include_exceptions):
        return None
    initial = min(settings.min_wait_sec, settings.max_wait_sec)
    if initial == 0:
        return 0.0
    factor = settings.wait_multiplier
    if factor == 1.0:
        interval = initial
    else:
        max_attempt = int(math.log(settings.max_wait_sec / initial) / math.log(factor)) + 1
        interval = min(initial * (factor ** min(retries, max_attempt)), settings.max_wait_sec)
    if settings.jitter > 0:
        interval = max(0.001, interval + interval * settings.jitter * (2 * random.random() - 1))
    return interval
