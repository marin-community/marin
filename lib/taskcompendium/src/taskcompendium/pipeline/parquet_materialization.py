# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Apply verified deltas to pinned Parquet without grading or publishing."""

import hashlib
import heapq
import shutil
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from enum import StrEnum
from itertools import groupby
from tempfile import TemporaryFile
from typing import BinaryIO, Literal

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict
from rigging.filesystem.storage_path import StoragePath
from zephyr.context import ZephyrContext
from zephyr.dataset import Dataset

from taskcompendium.identity import canonical_sha256
from taskcompendium.pipeline.repair_deltas import (
    MANIFEST_FILENAME,
    ArtifactRef,
    ParquetArtifact,
    ParquetSource,
    RowReceipt,
    VerifiedReplacement,
    fresh_output_root,
    read_delta_manifest,
    read_pinned_bytes,
    read_verified_deltas,
    write_new_bytes,
)


@dataclass(frozen=True)
class MaterializationPlan:
    """One Zephyr work item; the caller chooses exact inputs and a fresh destination."""

    source: ParquetSource
    delta_manifests: tuple[ArtifactRef, ...]
    output: str
    added_fields: tuple[pa.Field, ...] = ()


class MaterializationStatus(StrEnum):
    READY = "ready"
    NEEDS_RESOLUTION = "needs_resolution"


class MaterializationManifest(BaseModel):
    """The exact staged result; consumers must not promote a held candidate."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1] = 1
    status: MaterializationStatus
    source: ParquetSource
    delta_manifests: tuple[ArtifactRef, ...]
    parquet: ParquetArtifact
    conflicts: ArtifactRef | None
    applied_rows: int
    conflicted_rows: int
    duplicate_replacements: int


def read_materialization_manifest(ref: ArtifactRef) -> MaterializationManifest:
    return MaterializationManifest.model_validate_json(read_pinned_bytes(ref))


@dataclass(frozen=True)
class _Entry:
    manifest: ArtifactRef
    replacement: VerifiedReplacement

    @property
    def ordinal(self) -> int:
        return self.replacement.receipt.ordinal


def _entries(plan: MaterializationPlan) -> Iterator[_Entry]:
    def entries(ref: ArtifactRef) -> Iterator[_Entry]:
        manifest = read_delta_manifest(ref)
        if manifest.source != plan.source:
            raise ValueError(f"Delta was made from a different source snapshot: {ref.uri}")
        for replacement in read_verified_deltas(manifest):
            yield _Entry(ref, replacement)

    return heapq.merge(*(entries(ref) for ref in plan.delta_manifests), key=lambda entry: entry.ordinal)


@contextmanager
def _pinned_parquet(ref: ParquetArtifact) -> Iterator[pq.ParquetFile]:
    # Keep only one pinned input file on worker scratch. Verify its exact bytes
    # before interpreting its ordinals or schema.
    with TemporaryFile() as staged, StoragePath(ref.uri).open("rb") as source:
        shutil.copyfileobj(source, staged)
        staged.seek(0)
        if hashlib.file_digest(staged, "sha256").hexdigest() != ref.sha256:
            raise ValueError(f"Source Parquet SHA-256 mismatch: {ref.uri}")
        staged.seek(0)
        parquet = pq.ParquetFile(staged)
        if parquet.metadata.num_rows != ref.rows:
            raise ValueError(f"Source Parquet row count mismatch: {ref.uri}")
        yield parquet


def _output_schema(base: pa.Schema, additions: Sequence[pa.Field]) -> pa.Schema:
    schema = base
    for field in additions:
        if not field.nullable or field.name in schema.names:
            raise ValueError(f"Added field must be new and nullable: {field.name}")
        schema = schema.append(field)
    return schema


def _validate_group(base: pa.RecordBatch, local: int, group: list[_Entry]) -> None:
    expected = canonical_sha256(base.slice(local, 1).to_pylist()[0])
    for entry in group:
        if entry.replacement.receipt.input_sha256 != expected:
            raise ValueError(f"Replacement input digest mismatch at row {entry.ordinal}: {entry.manifest.uri}")


def _replacement_batch(replacement: VerifiedReplacement, base: pa.Schema, schema: pa.Schema) -> pa.RecordBatch:
    row = replacement.row
    ordinal = replacement.receipt.ordinal
    if not set(base.names) <= row.keys() or not row.keys() <= set(schema.names):
        raise ValueError(f"Replacement changes undeclared columns at row {ordinal}")
    batch = pa.RecordBatch.from_pylist([row], schema=schema)
    [restored] = batch.to_pylist()
    if canonical_sha256({name: restored[name] for name in row}) != replacement.receipt.output_sha256:
        raise ValueError(f"Output schema changes the verified replacement at row {ordinal}")
    return batch


class ConflictAlternative(BaseModel):
    manifest: ArtifactRef
    receipt: RowReceipt


class RowConflict(BaseModel):
    ordinal: int
    replacements: list[ConflictAlternative]


@dataclass
class _Merge:
    groups: Iterator[tuple[int, list[_Entry]]]
    pending: tuple[int, list[_Entry]] | None
    conflicts: BinaryIO
    applied: int = 0
    conflict_count: int = 0
    duplicates: int = 0

    @classmethod
    def start(cls, plan: MaterializationPlan, conflicts: BinaryIO) -> "_Merge":
        groups = (
            (ordinal, list(entries)) for ordinal, entries in groupby(_entries(plan), key=lambda entry: entry.ordinal)
        )
        return cls(groups, next(groups, None), conflicts)

    def _record_conflict(self, ordinal: int, group: list[_Entry]) -> None:
        self.conflict_count += 1
        conflict = RowConflict(
            ordinal=ordinal,
            replacements=[
                ConflictAlternative(manifest=entry.manifest, receipt=entry.replacement.receipt) for entry in group
            ],
        )
        self.conflicts.write((conflict.model_dump_json() + "\n").encode())

    def apply(self, batch: pa.RecordBatch, offset: int, schema: pa.Schema) -> pa.Table:
        extended = pa.RecordBatch.from_arrays(
            [*batch.columns, *(pa.nulls(len(batch), type=field.type) for field in list(schema)[batch.num_columns :])],
            schema=schema,
        )
        parts = []
        start = 0
        while self.pending is not None and self.pending[0] < offset + len(batch):
            ordinal, group = self.pending
            self.pending = next(self.groups, None)
            local = ordinal - offset
            _validate_group(batch, local, group)
            outputs = {entry.replacement.receipt.output_sha256 for entry in group}
            if len(outputs) > 1:
                self._record_conflict(ordinal, group)
                continue
            if start < local:
                parts.append(extended.slice(start, local - start))
            parts.append(_replacement_batch(group[0].replacement, batch.schema, schema))
            self.applied += 1
            self.duplicates += len(group) - 1
            start = local + 1
        if start < len(batch):
            parts.append(extended.slice(start))
        return pa.Table.from_batches(parts, schema=schema)


def _assemble(plan: MaterializationPlan, output: BinaryIO, merge: _Merge) -> pa.Schema:
    offset = 0
    base = None
    schema = None
    writer = None
    with ExitStack() as stack:
        for ref in plan.source.files:
            with _pinned_parquet(ref) as parquet:
                if writer is None:
                    base = parquet.schema_arrow
                    schema = _output_schema(base, plan.added_fields)
                    writer = stack.enter_context(pq.ParquetWriter(output, schema))
                elif base is None or not base.equals(parquet.schema_arrow, check_metadata=True):
                    raise ValueError(f"Pinned source files do not have one schema: {ref.uri}")
                assert schema is not None
                for batch in parquet.iter_batches(batch_size=256):
                    writer.write_table(merge.apply(batch, offset, schema))
                    offset += len(batch)
    if schema is None or offset != plan.source.rows or merge.pending is not None:
        raise ValueError("Materialization did not cover the complete pinned source")
    return schema


def _stream_sha256(stream: BinaryIO) -> str:
    digest = hashlib.sha256()
    while block := stream.read(8 * 1024 * 1024):
        digest.update(block)
    return digest.hexdigest()


def _upload_checked(stream: BinaryIO, target: StoragePath) -> ArtifactRef:
    if target.exists():
        raise FileExistsError(str(target))
    stream.seek(0)
    digest = _stream_sha256(stream)
    stream.seek(0)
    with target.open("wb") as destination:
        shutil.copyfileobj(stream, destination)
    with target.open("rb") as readback:
        if _stream_sha256(readback) != digest:
            raise ValueError(f"Written artifact failed SHA-256 read-back: {target}")
    return ArtifactRef(uri=str(target), sha256=digest)


def materialize_parquet(plan: MaterializationPlan) -> ArtifactRef:
    """Preserve original rows at conflicts and publish a staging manifest, not a release."""
    target = fresh_output_root(plan.output)
    with TemporaryFile() as output, TemporaryFile() as conflicts:
        merge = _Merge.start(plan, conflicts)
        schema = _assemble(plan, output, merge)
        output.seek(0)
        parquet = pq.ParquetFile(output)
        if parquet.metadata.num_rows != plan.source.rows or not schema.equals(parquet.schema_arrow, check_metadata=True):
            raise ValueError("Output Parquet failed schema or row-count read-back")
        artifact = _upload_checked(output, target / "tasks.parquet")
        conflict_artifact = _upload_checked(conflicts, target / "conflicts.jsonl") if merge.conflict_count else None
    manifest = MaterializationManifest(
        status=MaterializationStatus.NEEDS_RESOLUTION if merge.conflict_count else MaterializationStatus.READY,
        source=plan.source,
        delta_manifests=plan.delta_manifests,
        parquet=ParquetArtifact(**artifact.model_dump(), rows=plan.source.rows),
        conflicts=conflict_artifact,
        applied_rows=merge.applied,
        conflicted_rows=merge.conflict_count,
        duplicate_replacements=merge.duplicates,
    )
    return write_new_bytes(target / MANIFEST_FILENAME, manifest.model_dump_json(indent=2).encode())


def materialize_parquet_outputs(plans: Sequence[MaterializationPlan], *, context: ZephyrContext) -> list[ArtifactRef]:
    """Run independent output writers in Zephyr; one plan is one source shard."""
    outputs = [str(StoragePath(plan.output)) for plan in plans]
    if len(set(outputs)) != len(outputs):
        raise ValueError("Materialization plans must use distinct output prefixes")
    return context.execute(Dataset.from_list(list(plans)).map(materialize_parquet)).results
