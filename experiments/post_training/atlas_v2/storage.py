# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Object storage protocol and local filesystem-backed immutable store for Atlas v2."""

import io
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import pyarrow as pa
import pyarrow.parquet as pq

from experiments.post_training.atlas_v2.models import IntegrityError, sha256_bytes


class ObjectStore(Protocol):
    """Immutable write-once object storage abstraction (S3 in prod, local FS in tests)."""

    def exists_with_sha256(self, uri: str, expected_sha256: str) -> bool: ...

    def write_bytes_immutable(
        self,
        uri: str,
        data: bytes,
        expected_sha256: str | None = None,
    ) -> tuple[str, str]: ...

    def read_bytes_verified(self, uri: str, expected_sha256: str) -> bytes: ...

    def write_json_immutable(self, uri: str, payload: Any) -> tuple[str, str]: ...

    def read_json_verified(self, uri: str, expected_sha256: str) -> dict[str, Any]: ...

    def write_parquet_immutable(
        self,
        uri: str,
        rows: Sequence[dict[str, Any]],
    ) -> tuple[str, str]: ...

    def read_parquet_verified(self, uri: str, expected_sha256: str) -> list[dict[str, Any]]: ...


class BaseObjectStore:
    """Shared JSON/Parquet serialization and SHA-256 verification over raw byte I/O."""

    def _read_raw_if_exists(self, uri: str) -> bytes | None:
        raise NotImplementedError

    def _write_raw(self, uri: str, data: bytes) -> None:
        raise NotImplementedError

    def exists_with_sha256(self, uri: str, expected_sha256: str) -> bool:
        data = self._read_raw_if_exists(uri)
        if data is None:
            return False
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
        existing = self._read_raw_if_exists(uri)
        if existing is not None:
            existing_digest = sha256_bytes(existing)
            if existing_digest == digest:
                return uri, digest
            raise IntegrityError(f"Immutable object conflict at {uri}: existing={existing_digest}, new={digest}")
        self._write_raw(uri, data)
        return uri, digest

    def read_bytes_verified(self, uri: str, expected_sha256: str) -> bytes:
        data = self._read_raw_if_exists(uri)
        if data is None:
            raise IntegrityError(f"Object not found: {uri}")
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


class LocalObjectStore(BaseObjectStore):
    """Local-directory ObjectStore enforcing write-once immutability and SHA-256 verification."""

    def __init__(self, root: Path) -> None:
        self._root = root
        self._root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, uri: str) -> Path:
        stripped = uri
        for prefix in ("s3://", "gs://", "file://"):
            if stripped.startswith(prefix):
                stripped = stripped[len(prefix) :]
                break
        rel = Path(stripped.lstrip("/"))
        target = (self._root / rel).resolve()
        root_resolved = self._root.resolve()
        if not target.is_relative_to(root_resolved):
            raise IntegrityError(f"URI escapes store root: {uri}")
        return target

    def _read_raw_if_exists(self, uri: str) -> bytes | None:
        path = self._resolve(uri)
        if not path.is_file():
            return None
        return path.read_bytes()

    def _write_raw(self, uri: str, data: bytes) -> None:
        path = self._resolve(uri)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
