# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Immutable effect events, fingerprints, billing roles, and content-addressed keys."""

from dataclasses import dataclass, field, fields
from enum import StrEnum
from types import get_original_bases
from typing import ClassVar, Generic, TypeVar, get_args, get_origin

from taskforge.content_hash import digest
from taskforge.models import Exit, Stage, Workpiece


class ReplayPolicy(StrEnum):
    CACHE = "cache"
    REEXECUTE = "reexecute"


class Billing(StrEnum):
    """Role billed for a physical cached effect resolution."""

    AUTHOR = "author"
    SOLVER = "solver"
    ADVERSARY = "adversary"
    SOLVE_REVIEW = "solve_review"
    JUDGE = "judge"
    CONFIRMATION = "confirmation"
    FINAL_REVIEW = "final_review"
    UNATTRIBUTED = "unattributed"


@dataclass(frozen=True, slots=True)
class Fingerprint:
    resource: str
    digest: str
    replay: ReplayPolicy


# A phantom result parameter needs explicit covariance; PEP 695 infers invariance.
T_co = TypeVar("T_co", covariant=True)


@dataclass(frozen=True, slots=True)
class Event(Generic[T_co]):
    """An immutable request whose executor returns the declared result type."""

    kind: ClassVar[str] = ""
    result_type: ClassVar[object] = type(None)
    _digest: str | None = field(default=None, init=False, repr=False, compare=False, metadata={"serialize": False})

    def identity(self) -> object:
        return {
            item.name: event_digest(value) if isinstance(value := getattr(self, item.name), Event) else value
            for item in fields(self)
            if item.metadata.get("serialize", True)
        }

    def __init_subclass__(cls) -> None:
        for base in get_original_bases(cls):
            if get_origin(base) is Event:
                cls.result_type = get_args(base)[0]
                break
        if "kind" not in cls.__dict__:
            cls.kind = f"{cls.__module__}.{cls.__qualname__}"


def event_digest(event: Event[object]) -> str:
    """Return the cached SHA-256 content digest for ``event``."""
    if event._digest is None:
        object.__setattr__(event, "_digest", digest((event.kind, event.identity())))
    assert event._digest is not None
    return event._digest


def cache_digest(event: Event[object], fingerprints: tuple[Fingerprint, ...]) -> str:
    """Return the content-addressed cache key digest for ``(event, fingerprints)``."""
    return digest((event_digest(event), fingerprints))


@dataclass(frozen=True, slots=True)
class Resolved[T](Event[None]):
    kind = "effect.resolved"
    request: Event[T]
    fingerprints: tuple[Fingerprint, ...]
    value: T
    replayed: bool = False


@dataclass(frozen=True, slots=True)
class Note(Event[None]):
    kind = "effect.note"
    msg: str


@dataclass(frozen=True, slots=True)
class Retrying(Event[None]):
    kind = "effect.retrying"
    request: Event[object]
    attempt: int
    cause: str


@dataclass(frozen=True, slots=True)
class ScopeEntered(Event[None]):
    kind = "scope.enter"
    name: str


@dataclass(frozen=True, slots=True)
class ScopeExited(Event[None]):
    kind = "scope.exit"
    name: str
    failed: bool


@dataclass(frozen=True, slots=True)
class RunStage(Event[Exit]):
    """Execute one pipeline stage on ``workpiece`` and return its typed exit."""

    kind = "stage.run"
    stage: Stage
    workpiece: Workpiece
