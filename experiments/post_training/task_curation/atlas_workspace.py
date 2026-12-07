# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Restore a digest-verified code bundle using Iris's maintained zip extractor."""

from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID
from zipfile import ZipFile

from finestore.atlas.execution_store import ExecutionConflict
from iris.cluster.bundle import BundleStore
from rigging.filesystem.conditional_object import conditional_object
from sqlalchemy import Engine, text

MAX_WORKSPACE_BYTES = 100 * 1024 * 1024


@contextmanager
def workspace_from_ledger(engine: Engine, artifact_id: UUID, *, region: str) -> Iterator[Path]:
    """Materialize a small regional code workspace; never a dataset or model archive."""
    with engine.connect() as connection:
        artifact = (
            connection.execute(
                text(
                    "SELECT a.* FROM atlas_ledger.artifact a JOIN atlas_ledger.aggregate_head h "
                    "ON h.aggregate_type='artifact' AND h.aggregate_id=a.id WHERE a.id=:id AND h.state='verified'"
                ),
                {"id": str(artifact_id)},
            )
            .mappings()
            .one()
        )
    uri, digest = artifact["uri"], artifact["sha256"]
    if (
        artifact["kind"] != "workspace"
        or artifact["region"] != region
        or artifact["bytes"] > MAX_WORKSPACE_BYTES
        or uri.rsplit("/", 1)[-1] != digest
    ):
        raise ExecutionConflict("workspace must be a bounded, digest-addressed regional code artifact")
    obj = conditional_object(uri)
    if obj.version() != artifact["object_version"]:
        raise ExecutionConflict("workspace object version differs")
    store = BundleStore(storage_dir=uri.rsplit("/", 1)[0], max_cache_bytes=MAX_WORKSPACE_BYTES)
    try:
        data = store.get(digest)
        if (
            len(data) != artifact["bytes"]
            or sha256(data).hexdigest() != digest
            or obj.version() != artifact["object_version"]
        ):
            raise ExecutionConflict("workspace size or version differs")
        with ZipFile(BytesIO(data)) as archive:
            if sum(member.file_size for member in archive.infolist()) > MAX_WORKSPACE_BYTES:
                raise ExecutionConflict("expanded workspace exceeds the code bundle limit")
        with TemporaryDirectory(prefix="atlas-workspace-") as directory:
            destination = Path(directory)
            store.extract_bundle_to(digest, destination)
            yield destination
    finally:
        store.close()
