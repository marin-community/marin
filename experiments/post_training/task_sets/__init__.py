# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read the checked-in identities of RL task sets."""

import json
import re
from pathlib import Path
from typing import Literal

import pyarrow.parquet as pq
from finestore.rl.source_identity import canonical_source_id
from finestore.rl.strata import SELECTION_MANIFEST_FILENAME
from marin.execution.artifact import CALVER_RE
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.task_edits import EDITED_SET_MARKER

TASK_SETS_DIRECTORY = Path(__file__).parent
_SHA256 = r"^[0-9a-f]{64}$"


class SourcePin(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    root: str
    source_key: str = Field(pattern=_SHA256)


class TaskSetLock(BaseModel):
    """A set's kind and version, and the inputs of its build when a definition produced it."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["selection", "eval_lite", "harbor_cohort"]
    version: str = Field(pattern=CALVER_RE.pattern)
    definition_sha256: str | None = Field(default=None, pattern=_SHA256)
    content_sha256: str | None = Field(default=None, pattern=_SHA256)
    sources: dict[str, SourcePin] = {}
    held_out: dict[str, str] = {}
    skip_lists: tuple[str, ...] = ()
    # Eval item table and matcher of a decontaminated selection.
    decontamination: str | None = None
    rows: dict[str, NonNegativeInt] = {}


def validate_task_set_name(name: str) -> None:
    """Accept one path segment that no derived copy of a set uses."""
    if (
        not re.fullmatch(r"\w[\w.-]*", name)
        or name.endswith("-pi-native")
        or re.search(f"-holdout-|{EDITED_SET_MARKER}", name)
    ):
        raise ValueError(f"Invalid task set name: {name}")


def read_lock(name: str, directory: Path | None = None) -> TaskSetLock:
    """Read a base task set's lock, refusing a definition edited after the lock was written."""
    validate_task_set_name(name)
    directory = directory or TASK_SETS_DIRECTORY
    try:
        lock = TaskSetLock.model_validate_json((directory / f"{name}.lock.json").read_text())
    except FileNotFoundError as error:
        raise ValueError(f"{name} has no lock in experiments/post_training/task_sets") from error
    definition = directory / f"{name}.json"
    digest = canonical_sha256(json.loads(definition.read_text())) if definition.exists() else None
    if digest != lock.definition_sha256:
        raise ValueError(f"{name} definition differs from its lock. Run `lock {name}`.")
    return lock


def training_source_ids(name: str, recipe: dict, directory: Path | None = None) -> dict[str, str]:
    """Map each value of a published set's ``source`` column to its source ID.

    A set published before releases carried a source ID names a release by its URI. The checked-in definition
    gives the ID of the same pinned file, and a release it does not name is left out.
    """
    definition = (directory or TASK_SETS_DIRECTORY) / f"{name}.json"
    released = json.loads(definition.read_text()).get("released", ()) if definition.exists() else ()
    by_uri = {release["uri"]: release["source_id"] for release in released}
    source_ids = {source: canonical_source_id(source) for source in recipe["sources"]}
    for release in recipe.get("released", ()):
        if (source_id := release.get("source_id")) is not None:
            source_ids[source_id] = canonical_source_id(source_id)
        elif release["uri"] in by_uri:
            source_ids[release["uri"]] = canonical_source_id(by_uri[release["uri"]])
    return source_ids


def content_sha256(panel: StoragePath) -> str:
    """Hash a published manifest's rows: each task's ID, digest, membership state and strata.

    The trainer's manifest reader checks the task files against these rows when it loads the set.
    """
    with (panel / SELECTION_MANIFEST_FILENAME).open("rb") as stream:
        rows = pq.ParquetFile(stream).read().to_pylist()
    return canonical_sha256({"tasks": sorted(rows, key=lambda row: row["task_id"])})


def check_content(name: str, version: str, panel: StoragePath) -> None:
    """Verify matching full locks, skipping version-only locks, other versions, and unlocked names."""
    if (TASK_SETS_DIRECTORY / f"{name}.lock.json").is_file() and (lock := read_lock(name)).version == version:
        if lock.definition_sha256 and (not (expected := lock.content_sha256) or content_sha256(panel) != expected):
            raise ValueError(f"{name}@{version} in storage differs from its lock")


def task_set_ref(name: str, kind: str = "selection") -> str:
    """Return ``NAME@VERSION`` from the checked-in lock of a set of the given kind."""
    lock = read_lock(name)
    if lock.kind != kind:
        raise ValueError(f"{name} has kind {lock.kind}. Expected {kind}")
    return f"{name}@{lock.version}"
