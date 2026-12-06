# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Canonical lossless composite key for globally unique task identity ``(source_id, task_id)``."""

from dataclasses import dataclass

TASK_KEY_SEPARATOR = "::"


def _validate_component(value: str, *, field_name: str, forbid_separator: bool = False) -> None:
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError(f"{field_name} must be a non-empty string without leading or trailing whitespace: {value!r}")
    if forbid_separator and TASK_KEY_SEPARATOR in value:
        raise ValueError(f"{field_name} must not contain separator {TASK_KEY_SEPARATOR!r}: {value!r}")


@dataclass(frozen=True)
class TaskKey:
    """Globally unique composite task key ``<source_id>::<task_id>``."""

    source_id: str
    task_id: str

    def __post_init__(self) -> None:
        _validate_component(self.source_id, field_name="source_id", forbid_separator=True)
        _validate_component(self.task_id, field_name="task_id")

    def format(self) -> str:
        """Format as canonical ``<source_id>::<task_id>`` join key."""
        return f"{self.source_id}{TASK_KEY_SEPARATOR}{self.task_id}"

    @classmethod
    def parse(cls, raw: str) -> "TaskKey":
        """Parse ``<source_id>::<task_id>`` by splitting on the first ``::``."""
        if not isinstance(raw, str):
            raise ValueError(f"task key must be a string, got {type(raw).__name__}")
        source_id, sep, task_id = raw.partition(TASK_KEY_SEPARATOR)
        if not sep:
            raise ValueError(f"Task key missing separator {TASK_KEY_SEPARATOR!r}: {raw!r}")
        return cls(source_id=source_id, task_id=task_id)


def format_task_key(source_id: str, task_id: str) -> str:
    """Format ``(source_id, task_id)`` as canonical ``<source_id>::<task_id>``."""
    return TaskKey(source_id=source_id, task_id=task_id).format()


def parse_task_key(raw: str) -> TaskKey:
    """Parse canonical ``<source_id>::<task_id>`` into a validated ``TaskKey``."""
    return TaskKey.parse(raw)
