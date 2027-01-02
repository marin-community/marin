# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Write and read versioned, digest-bound Parquet repair deltas."""

import hashlib
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import batched
from typing import Annotated, Any, Literal

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter
from rigging.filesystem.storage_path import StoragePath

from taskcompendium.identity import canonical_sha256

SHA256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
MANIFEST_FILENAME = "manifest.json"


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ArtifactRef(_Record):
    """Exact object bytes at an explicit storage location."""

    uri: str
    sha256: SHA256


class ParquetArtifact(ArtifactRef):
    rows: int = Field(ge=0)


class ParquetSource(_Record):
    """The source snapshot; ordinals run across these files in order."""

    revision: str
    files: tuple[ParquetArtifact, ...] = Field(min_length=1)

    @property
    def rows(self) -> int:
        return sum(file.rows for file in self.files)


class RepairVersion(_Record):
    repair_id: str
    version: str


class RowReceipt(_Record):
    """A verified replacement bound to its original zero-based source ordinal."""

    ordinal: int = Field(ge=0)
    input_sha256: SHA256
    output_sha256: SHA256
    repairs: tuple[RepairVersion, ...] = Field(min_length=1)


@dataclass(frozen=True)
class VerifiedReplacement:
    """A receipt and only the replacement row; rejected attempts have no delta."""

    receipt: RowReceipt
    row: dict[str, Any]


class DeltaPart(_Record):
    parquet: ParquetArtifact
    receipts: ArtifactRef


class DeltaManifest(_Record):
    version: Literal[1] = 1
    source: ParquetSource
    parts: tuple[DeltaPart, ...]


_RECEIPTS = TypeAdapter(tuple[RowReceipt, ...])


def read_pinned_bytes(ref: ArtifactRef) -> bytes:
    payload = StoragePath(ref.uri).read_bytes()
    if hashlib.sha256(payload).hexdigest() != ref.sha256:
        raise ValueError(f"Artifact SHA-256 mismatch: {ref.uri}")
    return payload


def write_new_bytes(path: StoragePath, payload: bytes) -> ArtifactRef:
    if path.exists():
        raise FileExistsError(str(path))
    path.write_bytes(payload)
    return ArtifactRef(uri=str(path), sha256=hashlib.sha256(payload).hexdigest())


def fresh_output_root(root: str) -> StoragePath:
    """Refuse to write to a prefix that already holds run artifacts."""
    path = StoragePath(root)
    if path.exists() or (path / MANIFEST_FILENAME).exists():
        raise FileExistsError(str(path))
    return path


def _check_replacement(replacement: VerifiedReplacement, source: ParquetSource, previous: int) -> int:
    """Return the validated ordinal to use as the next replacement's lower bound."""
    receipt = replacement.receipt
    if not previous < receipt.ordinal < source.rows:
        raise ValueError(f"Replacement ordinal {receipt.ordinal} is out of order, duplicate, or outside its source")
    if canonical_sha256(replacement.row) != receipt.output_sha256:
        raise ValueError(f"Replacement output digest mismatch at row {receipt.ordinal}")
    return receipt.ordinal


def _write_part(root: StoragePath, index: int, table: pa.Table, receipts: tuple[RowReceipt, ...]) -> DeltaPart:
    buffer = pa.BufferOutputStream()
    pq.write_table(table, buffer)
    parquet = write_new_bytes(root / "deltas" / f"{index:06d}.parquet", buffer.getvalue().to_pybytes())
    metadata = write_new_bytes(root / "receipts" / f"{index:06d}.json", _RECEIPTS.dump_json(receipts))
    return DeltaPart(parquet=ParquetArtifact(**parquet.model_dump(), rows=len(receipts)), receipts=metadata)


def write_verified_deltas(
    root: str,
    *,
    source: ParquetSource,
    schema: pa.Schema,
    replacements: Iterable[VerifiedReplacement],
    part_rows: int = 128,
) -> ArtifactRef:
    """Write sorted verified replacements to a caller-owned run prefix; commit the manifest last."""
    path = fresh_output_root(root)
    parts = []
    previous = -1
    for index, batch in enumerate(batched(replacements, part_rows)):
        for replacement in batch:
            previous = _check_replacement(replacement, source, previous)
        receipts = tuple(item.receipt for item in batch)
        table = pa.Table.from_pylist([item.row for item in batch], schema=schema)
        for row, receipt in zip(table.to_pylist(), receipts, strict=True):
            if canonical_sha256(row) != receipt.output_sha256:
                raise ValueError(f"Delta schema changes the verified replacement at row {receipt.ordinal}")
        parts.append(_write_part(path, index, table, receipts))
    manifest = DeltaManifest(source=source, parts=tuple(parts))
    return write_new_bytes(path / MANIFEST_FILENAME, manifest.model_dump_json().encode())


def read_delta_manifest(ref: ArtifactRef) -> DeltaManifest:
    return DeltaManifest.model_validate_json(read_pinned_bytes(ref))


def read_verified_deltas(manifest: DeltaManifest) -> Iterator[VerifiedReplacement]:
    """Read and validate one part at a time, in ascending original row order."""
    previous = -1
    for part in manifest.parts:
        receipts = _RECEIPTS.validate_json(read_pinned_bytes(part.receipts))
        table = pq.read_table(pa.BufferReader(read_pinned_bytes(part.parquet)))
        if len(receipts) != part.parquet.rows or len(table) != len(receipts):
            raise ValueError(f"Delta and receipt row counts disagree: {part.parquet.uri}")
        for row, receipt in zip(table.to_pylist(), receipts, strict=True):
            replacement = VerifiedReplacement(receipt=receipt, row=row)
            previous = _check_replacement(replacement, manifest.source, previous)
            yield replacement
