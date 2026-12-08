# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read the checked-in identities of RL task sets."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt

TASK_SETS_DIRECTORY = Path(__file__).parent
_VERSION_PATTERN = r"^\d{4}\.\d{2}\.\d{2}(\.\d+)?$"


class SourcePin(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    root: str
    source_key: str = Field(pattern=r"^[0-9a-f]{64}$")


class BuildRows(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    train: NonNegativeInt
    skipped: NonNegativeInt


class TaskSetBuild(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    definition_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    sources: dict[str, SourcePin]
    held_out: dict[str, str]
    skip_lists: tuple[str, ...]
    rows: BuildRows


class TaskSetLock(BaseModel):
    """The selection version and its build inputs, when available."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str = Field(pattern=_VERSION_PATTERN)
    build: TaskSetBuild | None = Field(default=None, exclude_if=lambda value: value is None)


def _validate_name(name: str) -> None:
    if (
        not name
        or name in {".", ".."}
        or any(character in name for character in "/\\@")
        or name.endswith("-pi-native")
        or "-holdout-" in name
    ):
        raise ValueError(f"Invalid task set name: {name}")


def read_lock(name: str, *, directory: Path | None = None) -> TaskSetLock:
    """Read the lock for a base task set."""
    _validate_name(name)
    path = (directory or TASK_SETS_DIRECTORY) / f"{name}.lock.json"
    return TaskSetLock.model_validate_json(path.read_text())


def task_set_ref(name: str) -> str:
    """Return the selection reference supplied by a checked-in lock."""
    return f"{name}@{read_lock(name).version}"


def lock_problems(directory: Path) -> list[str]:
    """Return local definition and lock validation failures."""
    # Recipe validation depends on the builder, which imports the lock models above.
    from experiments.post_training.task_sets.lock import _lock_problems  # noqa: PLC0415

    return _lock_problems(directory)
