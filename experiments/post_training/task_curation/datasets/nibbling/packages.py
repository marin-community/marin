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
from pathlib import Path
from typing import Any

from rigging.filesystem.storage_path import StoragePath
from taskcompendium.pipeline.inputs import ConversionContext

from experiments.post_training.task_curation.harbor_packages import ARCHIVE_SUFFIX, TASK_CONFIG, extract_package

REPO = "baselabs/nibbling-environments"
REVISION = "1f90bb9aef6666fb26f723e45877530646db1b33"
UPSTREAM_DATASET = "nibbling-environments"
BUILD_PATH = "Nibbling environments"


def package_rows(path: StoragePath, _context: ConversionContext) -> Iterator[dict[str, Any]]:
    """One row per package archive: its name, the ``[metadata]`` table of its ``task.toml`` and the base64 archive.

    Rows are recorded as JSON, which holds no bytes.
    """
    name, archive = path.name.removesuffix(ARCHIVE_SUFFIX), path.read_bytes()
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as package:
        config = package.extractfile(f"tasks/{name}/{TASK_CONFIG}")
        if config is None:
            raise ValueError(f"The archive of {name} holds no {TASK_CONFIG}")
        metadata = tomllib.loads(config.read().decode())["metadata"]
    yield {"name": name, "metadata": metadata, "archive": base64.b64encode(archive).decode()}


def unpack(row: dict[str, Any], destination: Path) -> Path:
    """Unpack a row's archive below ``destination`` and return the package directory."""
    extract_package(base64.b64decode(row["archive"]), destination)
    return destination / "tasks" / row["name"]
