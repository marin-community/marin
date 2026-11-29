# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Restore manifests for durable prepare/backup/validate/finalize operations."""

from typing import Literal
from uuid import UUID

from pydantic import AwareDatetime, Field

from finestore.atlas.types import CodeIdentity, Record, Sha256


class TableCount(Record):
    schema_name: str
    table_name: str
    row_count: int


class RestoredInvariant(Record):
    name: str
    expected_sha256: Sha256
    restored_sha256: Sha256


class BackupIntent(Record):
    id: UUID
    prepare_id: UUID | None
    phase_cutover: str | None
    schema_sha256: Sha256
    authority_revision: int
    code: CodeIdentity
    repository: str
    visibility: Literal["private"]


class BackupReceipt(Record):
    id: UUID
    intent_id: UUID
    dump_artifact_id: UUID
    dump_sha256: Sha256
    hf_commit: str = Field(pattern=r"^[0-9a-f]{40,64}$")
    snapshot_identity: str = Field(pattern=r".*\S.*")
    restored_at: AwareDatetime
    private_verified_at: AwareDatetime
    verified_by: str
    table_counts: tuple[TableCount, ...] = Field(min_length=1)
    invariants: tuple[RestoredInvariant, ...] = Field(min_length=1)


class RestoreManifest(Record):
    contract_version: Literal[1]
    intent: BackupIntent
    receipt: BackupReceipt
    release_id: UUID | None
    code: CodeIdentity
    schema_sha256: Sha256
