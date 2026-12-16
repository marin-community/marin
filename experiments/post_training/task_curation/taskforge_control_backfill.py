# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Resolve a pinned release row to its original private Taskforge controls."""

import gzip
import hashlib
import io
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any
from urllib.parse import urlsplit

from pydantic import ValidationError
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.identity import canonical_sha256
from taskforge.model.controls import CONTROLS, Control

from experiments.post_training.task_curation.taskforge_release_controls import released_task_payload

MAX_RECORD_JSON_BYTES = 8 * 1024 * 1024
FORGE_RECORD_DATASET = "forge-task-records"


class ArchiveKind(StrEnum):
    RECORD = "record"
    WORKPIECE = "workpiece"
    STATE = "state"


@dataclass(frozen=True)
class WorkpiecePointer:
    """An existing archive location with a byte or canonical record digest."""

    identity: str
    kind: ArchiveKind
    uri: str
    digest: str
    canonical_record_digest: bool = False


@dataclass(frozen=True)
class ArchivedControls:
    archive_sha256: str
    controls: tuple[Control, ...]


def _checked_pointer(
    identity: str, kind: ArchiveKind, uri: str, digest: str, *, canonical_record: bool = False
) -> WorkpiecePointer:
    url = urlsplit(uri)
    if (
        url.scheme != "s3"
        or not url.netloc
        or not url.path.strip("/")
        or url.query
        or url.fragment
        or any(part in {".", ".."} for part in url.path.split("/"))
    ):
        raise ValueError("archive location must be a plain S3 object URI")
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("archive digest must be a hex SHA-256")
    return WorkpiecePointer(identity, kind, uri, digest, canonical_record)


def indexed_workpiece(row: Mapping[str, Any], inventory: Mapping[str, Any]) -> WorkpiecePointer:
    """Resolve GLM remainder or Kimi rich using their existing pinned indices."""
    identity = row["path"]
    if inventory["id"] != identity:
        raise ValueError("inventory identity does not match the release row")
    location_keys = [kind for kind in ArchiveKind if kind in inventory]
    if len(location_keys) != 1:
        raise ValueError("inventory must name exactly one archive object")
    kind = location_keys[0]
    digest_key = {
        ArchiveKind.RECORD: "record_sha256",
        ArchiveKind.WORKPIECE: "workpiece_sha256",
        ArchiveKind.STATE: "sha256",
    }[kind]
    return _checked_pointer(identity, kind, inventory[kind], inventory[digest_key])


def match_indexed_workpiece(
    row: Mapping[str, Any], entries: Sequence[Mapping[str, Any]], source_dataset: str, source_revision: str
) -> tuple[WorkpiecePointer, str | None]:
    """Return the unique archive and, for Forge exports, the pinned canonical record hash."""
    pointers = {indexed_workpiece(row, entry) for entry in entries if entry.get("id") == row["path"]}
    if source_dataset == FORGE_RECORD_DATASET:
        # The original GLM remainder retains the Forge export's canonical hash
        # while its intake index authenticates the compressed object bytes.
        pointers = {pointer for pointer in pointers if pointer.kind == ArchiveKind.RECORD}
        pinned_record_sha256 = source_revision
    else:
        pointers = {pointer for pointer in pointers if pointer.digest == source_revision}
        pinned_record_sha256 = None
    if len(pointers) != 1:
        raise ValueError("archive is ambiguous or does not identify the pinned release row")
    return next(iter(pointers)), pinned_record_sha256


def glm_main_workpiece(row: Mapping[str, Any], records_root: str) -> WorkpiecePointer:
    """Resolve GLM main's deterministic record path using the digest in the published task."""
    identity = row["path"]
    payload, _ = released_task_payload(row)
    task = json.loads(payload)["task"]
    source = task["source"]
    if task["id"] != identity or source["row"] != identity or source["dataset"] != FORGE_RECORD_DATASET:
        raise ValueError("GLM main row does not identify its archived record")
    if any(not part or part in {".", ".."} for part in identity.split("/")):
        raise ValueError("GLM main identity must be a relative record path")
    return _checked_pointer(
        identity,
        ArchiveKind.RECORD,
        str(StoragePath(records_root) / identity / "task.json.gz"),
        source["revision"],
        canonical_record=True,
    )


def decode_archived_controls(
    pointer: WorkpiecePointer, payload: bytes, *, pinned_record_sha256: str | None = None
) -> ArchivedControls:
    """Verify the archive, including a separate pinned canonical record hash when supplied."""
    if pinned_record_sha256 is not None and pointer.kind != ArchiveKind.RECORD:
        raise ValueError("only record archives have a separate canonical record digest")
    payload_digest = hashlib.sha256(payload).hexdigest()
    if not pointer.canonical_record_digest and payload_digest != pointer.digest:
        raise ValueError("archived object does not match its inventory digest")
    if pointer.kind == ArchiveKind.RECORD:
        with gzip.GzipFile(fileobj=io.BytesIO(payload)) as stream:
            decoded = stream.read(MAX_RECORD_JSON_BYTES + 1)
        if len(decoded) > MAX_RECORD_JSON_BYTES:
            raise ValueError("archived record exceeds decompression limit")
        record = json.loads(decoded)
        if record.get("schema") != "forge-task-record/1" or record.get("id") != pointer.identity:
            raise ValueError("archived record schema or identity differs from release provenance")
        expected_record = pointer.digest if pointer.canonical_record_digest else pinned_record_sha256
        if expected_record is not None and canonical_sha256(record) != expected_record:
            raise ValueError("archived record does not match the published task's source digest")
        workpiece = record["workpiece"]
    else:
        if len(payload) > MAX_RECORD_JSON_BYTES:
            raise ValueError("archived checkpoint exceeds read limit")
        checkpoint = json.loads(payload)
        workpiece = checkpoint["workpiece"] if pointer.kind == ArchiveKind.STATE else checkpoint
    if not isinstance(workpiece, dict) or workpiece.get("terminal") != "accepted":
        raise ValueError("the controls do not belong to a final accepted workpiece")
    try:
        controls = CONTROLS.validate_python(workpiece["submission"]["controls"])
    except (KeyError, TypeError, ValidationError):
        raise ValueError("archived workpiece does not contain valid authored controls") from None
    return ArchivedControls(payload_digest, controls)
