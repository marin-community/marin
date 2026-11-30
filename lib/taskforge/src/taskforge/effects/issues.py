# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Typed execution and persistence issue hierarchy for Taskforge effects."""

from typing import ClassVar, Literal


class EffectIssue(Exception):
    """A typed execution decision with provider retry history."""

    def __init__(self, message: str, *, retries: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.retries = retries


class Transient(EffectIssue):
    """Retry this effect inside its executor; interrupted startup restarts its stage."""


class Restart(EffectIssue):
    """Reconstruct an interrupted stage on a fresh machine; cached effects hit by key."""


class OutputBudgetExhausted(Restart):
    """Replace this agent's machine once; repeated exhaustion is failed agent evidence."""


class Hold(EffectIssue):
    """Publish held until explicit resume; exhausted resources require human review."""


class RequestRejected(Hold):
    """Model server rejected the request; recorded as a slot-local held slot rather than aborting siblings."""


class DecisionModelUnavailable(Hold):
    """Decision-model pool is unavailable; defers the workpiece until health recovers."""

    awaits: ClassVar[Literal["decision_model"]] = "decision_model"


class LogFailure(EffectIssue):
    """Effect cache, trace, or state encoding, decoding, or persistence failed."""


class Superseded(LogFailure):
    """Another writer took ownership of the published root; stop and publish nothing."""


class UnsupportedFormat(LogFailure):
    """The root holds another state or journal format; leave it untouched."""


class CorruptState(LogFailure):
    """The committed state or cache entry failed to decode; leave the root unclaimed."""


class PublicationFailed(LogFailure):
    """Storage refused publication or exhausted retries; the head stays at its last version."""


class ContextExceeded(EffectIssue):
    """The provider rejected the prompt because it exceeded the model context window.

    ``ModelClient`` raises ``ModelContextExceeded`` instead of returning an error-body
    ``Completion`` so judge graders never cache overflow messages as verdicts; ``GlmInference``
    translates it to ``ContextExceeded`` (which harnesses convert to ``StopReason.CONTEXT_LIMIT``),
    and ``solver_turn`` maps both ``ModelContextExceeded`` and ``GenerationTimedOut`` (sustained
    active generation past ``solver.time_limit``) to ``GenerationLimitReached``.
    """


def describe_exception(error: BaseException) -> str:
    message = str(error).strip()
    return f"{type(error).__name__}: {message}" if message else type(error).__name__


def exception_reasons(error: BaseException) -> tuple[str, ...]:
    """Flatten leaf exceptions and their ``__cause__`` chains into diagnostic strings."""
    if isinstance(error, BaseExceptionGroup):
        return tuple(reason for child in error.exceptions for reason in exception_reasons(child))
    details: list[str] = []
    seen: set[int] = set()
    cause: BaseException | None = error
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        details.append(describe_exception(cause))
        cause = cause.__cause__
    return (" <- ".join(details),)
