"""Categories and retry backoff for SkyRL failures, composed from their producers."""

from types import MappingProxyType

from rigging.timing import ExponentialBackoff
from rltypes.task_errors import ErrorCategory, ErrorIdentity, RetryDisposition, RetrySettings, compose_error_categories
from shellbox.task_errors import ERROR_CATEGORIES as SHELLBOX_CATEGORIES

TASK_MACHINE_ERROR = "TaskMachineError"
TEMPLATE_ERROR = "TemplateError"
TIMED_OUT_DIAGNOSTIC = "timed_out"


SKYRL_ERROR_CATEGORIES = MappingProxyType(
    {
        "ModelServerError": ErrorCategory.INFRASTRUCTURE,
        "PromptTokenizationError": ErrorCategory.INFRASTRUCTURE,
        TASK_MACHINE_ERROR: ErrorCategory.INFRASTRUCTURE,
        TEMPLATE_ERROR: ErrorCategory.INFRASTRUCTURE,
    }
)

ERROR_CATEGORIES = compose_error_categories(SHELLBOX_CATEGORIES, SKYRL_ERROR_CATEGORIES)


def retry_delay(failure: ErrorIdentity | None, settings: RetrySettings, retries: int) -> float | None:
    """Return the retry delay, or None for a terminal attempt.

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
    return ExponentialBackoff(
        initial=initial, maximum=settings.max_wait_sec, factor=settings.wait_multiplier, jitter=settings.jitter
    ).interval(retries)
