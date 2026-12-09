# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read the checked-in identities of RL task sets."""

from pathlib import Path
from typing import Literal

from marin.execution.artifact import CALVER_RE
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, field_validator

TASK_SETS_DIRECTORY = Path(__file__).parent
COHORT_SIZE = 30


class _LockModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SourcePin(_LockModel):
    root: str
    source_key: str = Field(pattern=r"^[0-9a-f]{64}$")


class BuildRows(_LockModel):
    train: NonNegativeInt
    skipped: NonNegativeInt


class EvalLiteRows(_LockModel):
    full_validation: NonNegativeInt
    validation: NonNegativeInt


class BuildInputs(_LockModel):
    sources: dict[str, SourcePin]
    held_out: dict[str, str]
    skip_lists: tuple[str, ...]


class TaskSetBuild(BuildInputs):
    rows: BuildRows | EvalLiteRows


class TaskSetLock(_LockModel):
    """The selection version and its build inputs, when available."""

    version: str = Field(pattern=CALVER_RE.pattern)
    build: TaskSetBuild | None = Field(default=None, exclude_if=lambda value: value is None)
    definition_sha256: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$", exclude_if=lambda value: value is None
    )

    @property
    def is_cohort(self) -> bool:
        """A cohort locks its definition without a selection build."""
        return self.definition_sha256 is not None and self.build is None


def validate_task_set_name(name: str) -> None:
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
    validate_task_set_name(name)
    path = (directory or TASK_SETS_DIRECTORY) / f"{name}.lock.json"
    return TaskSetLock.model_validate_json(path.read_text())


def check_task_set_definition(name: str) -> None:
    """Validate the definition paired with the launch's task set lock."""
    if (TASK_SETS_DIRECTORY / f"{name}.json").is_file():
        from experiments.post_training.task_sets.lock import _definition  # noqa: PLC0415 - lock imports task_sets

        lock = read_lock(name)
        if _definition(TASK_SETS_DIRECTORY, name, lock.version).digest != lock.definition_sha256:
            raise ValueError(f"{name} definition differs from its lock. Run `lock {name}`.")


def task_set_ref(name: str, *, training: bool = False) -> str:
    """Return the selection reference supplied by a checked-in lock."""
    try:
        lock = read_lock(name)
    except FileNotFoundError as error:
        raise FileNotFoundError(f"{name} has no lock in experiments/post_training/task_sets") from error
    if lock.is_cohort:
        raise ValueError(f"{name} has kind harbor_cohort. Expected a selection")
    if training and lock.build is not None and isinstance(lock.build.rows, EvalLiteRows):
        raise ValueError(f"{name} is an evaluation set. Expected a training selection")
    return f"{name}@{lock.version}"


class HarborCohort(_LockModel):
    """The fixed package membership of one checkpoint cohort."""

    kind: Literal["harbor_cohort"]
    packages: tuple[str, ...] = Field(min_length=COHORT_SIZE, max_length=COHORT_SIZE)

    @field_validator("packages")
    @classmethod
    def _distinct_packages(cls, packages: tuple[str, ...]) -> tuple[str, ...]:
        if not all(packages) or len(set(packages)) != len(packages):
            raise ValueError(f"Harbor cohort must declare {COHORT_SIZE} distinct package names")
        return packages


def read_cohort(name: str) -> tuple[HarborCohort, TaskSetLock]:
    """Read checkpoint members and the lock without binding an artifact."""
    lock = read_lock(name)
    definition = HarborCohort.model_validate_json((TASK_SETS_DIRECTORY / f"{name}.json").read_text())
    return definition, lock
