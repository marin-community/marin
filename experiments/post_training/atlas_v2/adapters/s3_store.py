# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""ObjectStore adapter backed by Marin's rigging/fsspec storage layer (S3, GCS, memory, file)."""

import io
import json
from collections.abc import Sequence
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.factory import url_to_fs
from rigging.filesystem.s3_compat import configure_coreweave_s3

from experiments.post_training.atlas_v2.models import IntegrityError, sha256_bytes


class S3ObjectStore:
    """Write-once, SHA-256-verified ObjectStore using Marin's rigging fsspec factory.

    Performs point-addressed reads/writes only (no bulk directory listings).
    """

    def __init__(self, *, configure_coreweave: bool = False) -> None:
        if configure_coreweave:
            configure_coreweave_s3()

    def _fs_and_path(self, uri: str) -> tuple[Any, str]:
        return url_to_fs(uri)

    def exists_with_sha256(self, uri: str, expected_sha256: str) -> bool:
        fs, path = self._fs_and_path(uri)
        if not fs.exists(path):
            return False
        with fs.open(path, "rb") as fh:
            data = fh.read()
        return sha256_bytes(data) == expected_sha256

    def write_bytes_immutable(
        self,
        uri: str,
        data: bytes,
        expected_sha256: str | None = None,
    ) -> tuple[str, str]:
        digest = sha256_bytes(data)
        if expected_sha256 is not None and digest != expected_sha256:
            raise IntegrityError(f"Digest mismatch writing {uri}: expected {expected_sha256}, got {digest}")

        fs, path = self._fs_and_path(uri)
        if fs.exists(path):
            with fs.open(path, "rb") as fh:
                existing_digest = sha256_bytes(fh.read())
            if existing_digest == digest:
                return uri, digest
            raise IntegrityError(f"Immutable object conflict at {uri}: existing={existing_digest}, new={digest}")

        parent = path.rsplit("/", 1)[0] if "/" in path else ""
        if parent:
            fs.makedirs(parent, exist_ok=True)
        with fs.open(path, "wb") as fh:
            fh.write(data)
        return uri, digest

    def read_bytes_verified(self, uri: str, expected_sha256: str) -> bytes:
        fs, path = self._fs_and_path(uri)
        if not fs.exists(path):
            raise IntegrityError(f"Object not found: {uri}")
        with fs.open(path, "rb") as fh:
            data = fh.read()
        digest = sha256_bytes(data)
        if digest != expected_sha256:
            raise IntegrityError(f"Read integrity failure for {uri}: expected {expected_sha256}, got {digest}")
        return data

    def write_json_immutable(self, uri: str, payload: Any) -> tuple[str, str]:
        data = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        return self.write_bytes_immutable(uri, data)

    def read_json_verified(self, uri: str, expected_sha256: str) -> dict[str, Any]:
        data = self.read_bytes_verified(uri, expected_sha256)
        parsed = json.loads(data.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise IntegrityError(f"Expected JSON object at {uri}")
        return parsed

    def write_parquet_immutable(
        self,
        uri: str,
        rows: Sequence[dict[str, Any]],
    ) -> tuple[str, str]:
        table = pa.Table.from_pylist(list(rows))
        buf = io.BytesIO()
        pq.write_table(table, buf)
        return self.write_bytes_immutable(uri, buf.getvalue())

    def read_parquet_verified(self, uri: str, expected_sha256: str) -> list[dict[str, Any]]:
        data = self.read_bytes_verified(uri, expected_sha256)
        table = pq.read_table(io.BytesIO(data))
        return table.to_pylist()
