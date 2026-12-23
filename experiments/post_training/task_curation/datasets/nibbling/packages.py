# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Read the Harbor packages of Base Labs' Nibbling environments.

The repository stores each package as ``<environment>/<shard>/<name>.tar.gz``, whose files sit under
``tasks/<name>/``. Its card publishes train and held-out counts, but no file says which tasks were held
out, so any split here is the environment module's own.
"""

import base64
import io
import tarfile
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from rigging.filesystem.storage_path import StoragePath
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.harbor_packages import ARCHIVE_SUFFIX, TASK_CONFIG, extract_package
from experiments.post_training.task_curation.pipeline import RowSelector

REPO = "baselabs/nibbling-environments"
REVISION = "1f90bb9aef6666fb26f723e45877530646db1b33"
UPSTREAM_DATASET = "nibbling-environments"
BUILD_PATH = "Nibbling environments"


@dataclass(frozen=True)
class SourceSplit:
    """One side of an environment's train and held-out split."""

    name: str
    variant: str | None
    intended_use: IntendedUse
    select: RowSelector


def split_sources(name: str, is_held_out: RowSelector) -> tuple[SourceSplit, SourceSplit]:
    """An environment's training source and its held-out source."""
    return (
        SourceSplit(name, None, IntendedUse.TRAIN, partial(_is_training, is_held_out)),
        SourceSplit(f"{name}-heldout", "heldout", IntendedUse.EVAL, is_held_out),
    )


def _is_training(is_held_out: RowSelector, row: dict[str, Any], context: ConversionContext) -> bool:
    return not is_held_out(row, context)


def package_rows(path: StoragePath, _context: ConversionContext) -> Iterator[dict[str, Any]]:
    """One row per package archive: its name, the ``[metadata]`` table of its ``task.toml`` and the base64 archive.

    Rows are recorded as JSON, which holds no bytes.
    """
    row = {"name": path.name.removesuffix(ARCHIVE_SUFFIX), "archive": base64.b64encode(path.read_bytes()).decode()}
    yield {**row, "metadata": package_config(row)["metadata"]}


def package_config(row: dict[str, Any]) -> dict[str, Any]:
    """The parsed ``task.toml`` in a row's archive."""
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(row["archive"])), mode="r:gz") as package:
        config = package.extractfile(f"tasks/{row['name']}/{TASK_CONFIG}")
        if config is None:
            raise ValueError(f"The archive of {row['name']} holds no {TASK_CONFIG}")
        return tomllib.loads(config.read().decode())


def unpack(row: dict[str, Any], destination: Path) -> Path:
    """Unpack a row's archive below ``destination`` and return the package directory."""
    extract_package(base64.b64decode(row["archive"]), destination)
    return destination / "tasks" / row["name"]
