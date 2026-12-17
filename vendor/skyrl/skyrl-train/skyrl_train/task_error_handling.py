"""Training treatment for terminal task failures."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from traceback import format_exception
from types import MappingProxyType
from typing import Any, Mapping, TypeGuard

from jinja2 import TemplateError
from loguru import logger
from rigging.redaction import redact_string
from rigging.task_errors import ErrorCategory, ErrorIdentity, RetryDisposition, exception_identity
from rolloutengine.models import RolloutContractError, RolloutOperation

from skyrl_train.error_treatment import ErrorTreatment

PASSTHROUGH_WITHOUT_LOGPROBS_ERROR = "PassthroughWithoutLogprobs"
_MASKED_ROW_ERRORS = "masked_row_errors"


DEFAULT_ERROR_TREATMENT = ErrorTreatment.ZERO


def maskable_row_error(error: Exception, operation: RolloutOperation) -> bool:
    """Identify task errors that should make the affected row ineligible for training."""
    # The serving modules use rollout telemetry, which imports this policy.
    from skyrl_train.inference_engines.inference_engine_client import InferenceFleetUnavailable
    from skyrl_train.trajectory_runners.model_clients import ModelServerError

    if isinstance(error, (ImportError, InferenceFleetUnavailable)):
        raise error
    return isinstance(error, (RolloutContractError, TypeError, AttributeError, AssertionError)) or (
        operation == RolloutOperation.MODEL
        and not isinstance(error, (ModelServerError, TimeoutError, ConnectionError, TemplateError))
    )


def is_masked_row_failure(failure: ErrorIdentity | None) -> TypeGuard[ErrorIdentity]:
    return failure is not None and _MASKED_ROW_ERRORS in failure.diagnostics


def _row_errors(failure: ErrorIdentity | None) -> dict[str, str | None]:
    if failure is None:
        return {}
    return failure.diagnostics.get(_MASKED_ROW_ERRORS, {failure.exception_type: None})


def masked_row_failure(previous: ErrorIdentity | None, error: Exception, *, operation: str) -> ErrorIdentity:
    failure = exception_identity(error, operation=operation)
    trace = redact_string("".join(format_exception(error)))[-4096:]
    errors = dict(_row_errors(previous))
    errors[failure.exception_type] = errors.get(failure.exception_type) or trace
    return failure.model_copy(
        update={
            "category": ErrorCategory.INFRASTRUCTURE,
            "retry_disposition": RetryDisposition.PERMANENT,
            "diagnostics": {
                **failure.diagnostics,
                "error": redact_string(str(error))[-1024:],
                _MASKED_ROW_ERRORS: errors,
            },
        }
    )


def count_row_errors(failures: Iterable[ErrorIdentity | None]) -> dict[str, tuple[int, str | None]]:
    """Tally each error type once per row and retain its first redacted trace."""
    counts: dict[str, tuple[int, str | None]] = {}
    for failure in failures:
        for kind, trace in _row_errors(failure).items():
            count, first_trace = counts.get(kind, (0, None))
            counts[kind] = (count + 1, first_trace or trace)
    return counts


@dataclass(frozen=True)
class ErrorHandlingConfig:
    """Typed training treatment for terminal agent and serving failures."""

    enable_error_classification: bool = False
    passthrough_exceptions: frozenset[str] = field(default_factory=frozenset)
    mask_exceptions: frozenset[str] = field(default_factory=frozenset)
    zero_exceptions: frozenset[str] = field(default_factory=frozenset)
    default_error_treatment: ErrorTreatment = DEFAULT_ERROR_TREATMENT
    preserve_logprobs_on_timeout: bool = True

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> "ErrorHandlingConfig":
        """Read the training error policy and fill omitted fields with defaults."""
        defaults = DEFAULT_ERROR_HANDLING_CONFIG
        return cls(
            enable_error_classification=bool(
                config.get("enable_error_classification", defaults.enable_error_classification)
            ),
            passthrough_exceptions=frozenset(config.get("passthrough_exceptions", defaults.passthrough_exceptions)),
            mask_exceptions=frozenset(config.get("mask_exceptions", defaults.mask_exceptions)),
            zero_exceptions=frozenset(config.get("zero_exceptions", defaults.zero_exceptions)),
            default_error_treatment=ErrorTreatment(
                config.get("default_error_treatment", defaults.default_error_treatment)
            ),
            preserve_logprobs_on_timeout=bool(
                config.get("preserve_logprobs_on_timeout", defaults.preserve_logprobs_on_timeout)
            ),
        )


DEFAULT_ERROR_HANDLING_CONFIG = ErrorHandlingConfig()


_CATEGORY_TREATMENTS = MappingProxyType(
    {
        ErrorCategory.INFRASTRUCTURE: ErrorTreatment.MASK,
        ErrorCategory.AGENT: ErrorTreatment.ZERO,
        ErrorCategory.PASSTHROUGH: ErrorTreatment.PASSTHROUGH,
    }
)


def classify_failure(failure: ErrorIdentity, config: ErrorHandlingConfig) -> ErrorTreatment:
    """Classify persisted failure metadata, honoring per-name training overrides."""
    exception_type = failure.exception_type
    override_fields = (
        (config.passthrough_exceptions, ErrorTreatment.PASSTHROUGH),
        (config.mask_exceptions, ErrorTreatment.MASK),
        (config.zero_exceptions, ErrorTreatment.ZERO),
    )
    for exception_types, treatment in override_fields:
        if exception_type in exception_types:
            return treatment

    if failure.category is not ErrorCategory.UNKNOWN:
        return _CATEGORY_TREATMENTS[failure.category]

    logger.error(
        "Unknown terminal exception type {}; applying explicit default_error_treatment={}",
        exception_type,
        config.default_error_treatment.value,
    )
    return config.default_error_treatment


def effective_failure_treatment(exception_type: str, config: ErrorHandlingConfig) -> ErrorTreatment:
    """Resolve the treatment the projection applies to an exception type.

    Without error classification every failure masks; with it, the classification
    resolver decides from the exception's category and overrides.
    """
    if not config.enable_error_classification:
        return ErrorTreatment.MASK
    return classify_failure(ErrorIdentity(exception_type=exception_type), config)


def treatment_excludes_from_baseline(treatment: ErrorTreatment, *, verifier_available: bool) -> bool:
    """Exclude masked rollouts and unverified passthrough rollouts from the baseline."""
    return treatment is ErrorTreatment.MASK or (treatment is ErrorTreatment.PASSTHROUGH and not verifier_available)


def passthrough_logprob_error_type(
    treatment: ErrorTreatment,
    *,
    has_rollout_logprobs: bool,
    rollout_logprobs_required: bool,
) -> str | None:
    """Return the masking error for a passthrough result without required behavior logprobs."""
    if treatment is not ErrorTreatment.PASSTHROUGH or not rollout_logprobs_required or has_rollout_logprobs:
        return None
    return PASSTHROUGH_WITHOUT_LOGPROBS_ERROR
