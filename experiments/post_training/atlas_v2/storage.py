# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Object storage protocol and local filesystem-backed immutable store for Atlas v2."""

import hashlib
import io
import json
from collections.abc import Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, BinaryIO, Protocol
from uuid import uuid4

import pyarrow as pa
import pyarrow.parquet as pq
from rigging.filesystem.storage_path import StoragePath

from experiments.post_training.atlas_v2.models import IntegrityError, sha256_bytes

ARCHIVE_CHUNK_BYTES = 8 * 1024 * 1024


class MissingObjectError(IntegrityError):
    """Raised when an expected immutable object does not exist in storage."""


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

    def open_verified_file(self, uri: str, expected_sha256: str) -> AbstractContextManager[Path]: ...

    def write_stream_immutable(
        self,
        uri: str,
        reader: BinaryIO,
        *,
        expected_sha256: str | None,
        expected_bytes: int | None,
    ) -> tuple[str, int]: ...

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

    def _path(self, uri: str) -> StoragePath:
        raise NotImplementedError

    def _read_raw_if_exists(self, uri: str) -> bytes | None:
        path = self._path(uri)
        return path.read_bytes() if path.exists() else None

    def _write_raw(self, uri: str, data: bytes) -> None:
        self._path(uri).write_bytes(data, auto_mkdir=True)

    def exists_with_sha256(self, uri: str, expected_sha256: str) -> bool:
        path = self._path(uri)
        if not path.exists():
            return False
        with path.open("rb") as reader:
            return hashlib.file_digest(reader, "sha256").hexdigest() == expected_sha256

    def write_stream_immutable(
        self,
        uri: str,
        reader: BinaryIO,
        *,
        expected_sha256: str | None,
        expected_bytes: int | None,
    ) -> tuple[str, int]:
        """Copy and verify a stream before exposing it at its immutable URI."""
        path = self._path(uri)
        staged = path.parent / f".{path.name}.{uuid4().hex}.staging"
        digest = hashlib.sha256()
        size = 0
        try:
            with staged.open("wb", auto_mkdir=True) as writer:
                while chunk := reader.read(ARCHIVE_CHUNK_BYTES):
                    digest.update(chunk)
                    size += len(chunk)
                    writer.write(chunk)
            actual_sha256 = digest.hexdigest()
            if expected_bytes is not None and size != expected_bytes:
                raise IntegrityError(f"Size mismatch for {uri}: expected {expected_bytes}, got {size}")
            if expected_sha256 is not None and actual_sha256 != expected_sha256:
                raise IntegrityError(f"SHA-256 mismatch for {uri}: expected {expected_sha256}, got {actual_sha256}")
            if path.exists():
                if not self.exists_with_sha256(uri, actual_sha256):
                    raise IntegrityError(f"Immutable object conflict at {uri}: new={actual_sha256}")
            else:
                staged.rename(path)
            return actual_sha256, size
        finally:
            if staged.exists():
                staged.rm()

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
            raise MissingObjectError(f"Object not found: {uri}")
        digest = sha256_bytes(data)
        if digest != expected_sha256:
            raise IntegrityError(f"Read integrity failure for {uri}: expected {expected_sha256}, got {digest}")
        return data

    @contextmanager
    def open_verified_file(self, uri: str, expected_sha256: str) -> Iterator[Path]:
        """Stream an object to a temporary file and verify its SHA-256 before yielding the path."""
        with TemporaryDirectory(prefix="atlas-verified-") as directory:
            target = Path(directory) / "object"
            hasher = hashlib.sha256()
            source = self._path(uri)
            try:
                with source.open("rb") as reader, target.open("wb") as writer:
                    while chunk := reader.read(ARCHIVE_CHUNK_BYTES):
                        hasher.update(chunk)
                        writer.write(chunk)
            except FileNotFoundError as error:
                raise MissingObjectError(f"Object not found: {uri}") from error
            digest = hasher.hexdigest()
            if digest != expected_sha256:
                raise IntegrityError(f"Read integrity failure for {uri}: expected {expected_sha256}, got {digest}")
            yield target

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

    def _path(self, uri: str) -> StoragePath:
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
        return StoragePath.parse(str(target))

    @contextmanager
    def open_verified_file(self, uri: str, expected_sha256: str) -> Iterator[Path]:
        path = Path(str(self._path(uri)))
        if not path.is_file():
            raise MissingObjectError(f"Object not found: {uri}")
        with path.open("rb") as reader:
            digest = hashlib.file_digest(reader, "sha256").hexdigest()
        if digest != expected_sha256:
            raise IntegrityError(f"Read integrity failure for {uri}: expected {expected_sha256}, got {digest}")
        yield path
