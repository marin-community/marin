# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Typed current lifecycle and immutable evidence for Atlas ingestion."""

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from taskcompendium.identity import canonical_sha256

SourceStatus = Literal["Available", "Pending", "Excluded", "Deprecated"]


@dataclass(frozen=True)
class SourceRegistryRow:
    """Current lifecycle, with the complete evidence declaration retained in metadata."""

    source_id: str
    display_name: str
    status: SourceStatus
    upstream_repo: str | None = None
    upstream_revision: str | None = None
    converter_module: str | None = None
    intended_use: str | None = None
    stage: str | None = None
    owner: str | None = None
    data_restriction: str = "open"
    content_withheld: bool = False
    method_tags: list[str] = field(default_factory=list)
    exclusion_claims: list[dict[str, Any]] = field(default_factory=list)
    pending_claims: list[dict[str, Any]] = field(default_factory=list)
    consumer_findings: list[str] = field(default_factory=list)
    replacement_source_id: str | None = None
    notes: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_declaration(cls, declaration: dict) -> "SourceRegistryRow":
        return cls(
            source_id=declaration["id"],
            display_name=declaration.get("display_name") or declaration["id"],
            status=declaration["status"],
            upstream_repo=declaration.get("dataset_id"),
            upstream_revision=declaration.get("dataset_revision"),
            converter_module=declaration.get("converter_module"),
            intended_use=declaration.get("intended_use"),
            stage=declaration.get("stage"),
            owner=declaration.get("owner"),
            data_restriction=declaration.get("data_restriction", "open"),
            content_withheld=declaration.get("content_withheld", False),
            method_tags=declaration.get("method_tags") or [],
            exclusion_claims=declaration.get("exclusion_claims") or [],
            pending_claims=declaration.get("pending_claims") or [],
            consumer_findings=declaration.get("consumer_findings") or [],
            replacement_source_id=declaration.get("replacement_source_id"),
            notes=declaration.get("notes", ""),
            metadata={"declaration": declaration},
        )

    def declaration(self) -> dict:
        return {
            **self.metadata.get("declaration", {}),
            "id": self.source_id,
            "display_name": self.display_name,
            "status": self.status,
            "stage": self.stage,
            "dataset_id": self.upstream_repo,
            "dataset_revision": self.upstream_revision,
            "converter_module": self.converter_module,
            "intended_use": self.intended_use,
            "owner": self.owner,
            "data_restriction": self.data_restriction,
            "content_withheld": self.content_withheld,
            "method_tags": self.method_tags,
            "exclusion_claims": self.exclusion_claims,
            "pending_claims": self.pending_claims,
            "consumer_findings": self.consumer_findings,
            "replacement_source_id": self.replacement_source_id,
            "notes": self.notes,
        }

    def pin_sha256(self) -> str:
        if self.upstream_repo is None or self.upstream_revision is None:
            raise ValueError(f"{self.source_id} has no immutable dataset pin")
        return canonical_sha256({"dataset_id": self.upstream_repo, "dataset_revision": self.upstream_revision})


@dataclass(frozen=True)
class StageReceiptRow:
    """Evidence keyed by source, population pin, stage and implementation version."""

    source_id: str
    pin_sha256: str
    stage: str
    impl_version: str
    receipt_sha256: str
    receipt_uri: str
    passed: bool
    payload: dict[str, Any]


@dataclass(frozen=True)
class PopulationPin:
    """Dataset identity shared by executions that measure the same upstream population."""

    dataset_id: str
    dataset_revision: str

    def digest(self) -> str:
        return canonical_sha256(asdict(self))
