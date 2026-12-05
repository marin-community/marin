# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Lossless legacy metadata inventory; never dereference corpus or receipt payload URIs."""

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any

from finestore.rl.curation import CarriedAdmission, ConsumerDecision
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.atlas_db_models import SourceRegistryRow, StageReceiptRow
from experiments.post_training.task_curation.exclusion_registry import parse_claim_row
from experiments.post_training.task_curation.registry import RegistryReference, read_registry_document


@dataclass(frozen=True)
class LegacyInventory:
    sources: list[SourceRegistryRow]
    receipts: list[StageReceiptRow]
    documents: int
    entries: int

    def counts(self) -> dict[str, int]:
        return {
            "sources": len(self.sources),
            "receipts": len(self.receipts),
            "documents": self.documents,
            "entries": self.entries,
        }


@cache
def _registry_document(reference_json: str) -> dict[str, Any]:
    return read_registry_document(RegistryReference.model_validate_json(reference_json))


def resolved_document(document: dict) -> dict:
    """Resolve only SHA-pinned registry JSON; preserve indexes and their resolved shards."""
    if set(document) == {"repo", "revision", "path", "sha256"}:
        reference = RegistryReference.model_validate(document)
        return _registry_document(reference.model_dump_json())
    if "references" in document and all(isinstance(row, dict) for row in document["references"]):
        return {**document, "resolved_references": [resolved_document(row) for row in document["references"]]}
    return document


def legacy_entries(document: dict) -> Iterator[tuple[str, str, Any]]:
    """Yield every indexed row, including multiple pinned generations of a subject."""
    if "resolved_references" in document:
        for index, shard in enumerate(document["resolved_references"]):
            for locator, subject, value in legacy_entries(shard):
                yield f"references/{index}/{locator}", subject, value
        return
    if "source_id" in document:
        yield document["source_id"], document["source_id"], document
        return
    rows = document["claims"] if "claims" in document and "version" in document else document
    for key, value in rows.items():
        yield key, key, value


def current_legacy_source(source: SourceRegistryRow, relative: str, record: Any) -> SourceRegistryRow:
    """Apply explicit local rulings without promoting sources from historical evidence."""
    if relative == "exclusion_claims.json":
        parse_claim_row(source.source_id, record)
        if source.status == "Deprecated" and source.replacement_source_id is not None:
            return source
        claims = [*source.exclusion_claims, *(claim for claim in record if claim not in source.exclusion_claims)]
        return replace(source, status="Excluded", stage=None, pending_claims=[], exclusion_claims=claims)
    fields = {"carried_admissions.json": "carried_admission", "consumer_decisions.json": "consumer_decision"}
    if relative in fields:
        model = CarriedAdmission if relative == "carried_admissions.json" else ConsumerDecision
        decision = model.model_validate(record)
        if decision.source_id != source.source_id:
            raise ValueError(f"Legacy decision names another source: {relative}/{source.source_id}")
        declaration = {**source.declaration(), fields[relative]: record}
        return replace(source, metadata={**source.metadata, "declaration": declaration})
    return source


def legacy_inventory(datasets_root: Path, starting: dict[str, dict]) -> LegacyInventory:
    """Inventory every JSON document, its resolved rows and the effective catalog state.

    Document archive rows use a reserved source namespace and passed=False; they are
    audit records, never passing ingestion evidence. This also retains empty shards,
    index headers and decisions whose subjects are no longer in the current catalog.
    """
    sources = {key: SourceRegistryRow.from_declaration(starting[key]) for key in sorted(starting)}
    if any(key != source.source_id for key, source in sources.items()):
        raise ValueError("Lifecycle snapshot keys differ from their source IDs")
    receipts: list[StageReceiptRow] = []
    paths = sorted(datasets_root.rglob("*.json"))
    retired = datasets_root.parent / "retired-inventory-only.json"
    if retired.exists():
        paths.append(retired)
    entries = 0
    for path in paths:
        relative = (
            path.relative_to(datasets_root).as_posix() if path.is_relative_to(datasets_root) else "../" + path.name
        )
        raw = path.read_bytes()
        original = json.loads(raw)
        if not isinstance(original, dict):
            raise ValueError(f"Expected object in legacy truth store {path}")
        resolved = resolved_document(original)
        digest = hashlib.sha256(raw).hexdigest()
        archive_id = f"legacy-document:{relative}"
        receipts.append(
            StageReceiptRow(
                source_id=archive_id,
                pin_sha256=canonical_sha256(relative),
                stage="legacy-document",
                impl_version="v1",
                receipt_sha256=digest,
                receipt_uri=f"atlas-db://legacy-documents/{canonical_sha256(relative)}",
                passed=False,
                payload={"path": relative, "raw_json": raw.decode(), "resolved": resolved},
            )
        )
        # The complete resolved payload is archived above. Index individual source
        # records as well so claims, retirements and family decisions are queryable.
        for locator, key, value in legacy_entries(resolved):
            entries += 1
            source = sources.get(key)
            if source is None and relative == "exclusion_claims.json":
                source = SourceRegistryRow(source_id=key, display_name=key, status="Excluded")
            if source is not None:
                source = current_legacy_source(source, relative, value)
                sources[key] = source
            population = value if isinstance(value, dict) else {}
            pin = canonical_sha256(
                {
                    "dataset_id": population.get("dataset_id", source.upstream_repo if source else None),
                    "dataset_revision": population.get("dataset_revision", source.upstream_revision if source else None),
                }
            )
            receipts.append(
                StageReceiptRow(
                    source_id=key if source else f"legacy-entry:{relative}:{locator}",
                    pin_sha256=pin,
                    stage="legacy/" + relative.split("/")[0],
                    impl_version=canonical_sha256({"path": relative, "key": locator}),
                    receipt_sha256=canonical_sha256(value),
                    receipt_uri=f"atlas-db://legacy-documents/{canonical_sha256(relative)}",
                    passed=False,
                    payload={"legacy_path": relative, "legacy_key": locator, "record": value},
                )
            )
    return LegacyInventory([sources[key] for key in sorted(sources)], receipts, len(paths), entries)
