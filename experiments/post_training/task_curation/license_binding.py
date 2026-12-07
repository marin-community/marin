# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind reviewed, exact-pin license receipts to source declarations.

The registry lives in a private Hugging Face dataset, not in committed JSON: a
committed reference index pins the revision and every shard's bytes, and appending a
receipt creates a new dataset revision plus an index bump for the next landing.
"""

import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path

from finestore.rl.licenses import LICENSE_REGISTRY_ISSUE, LicenseReceipt
from pydantic import ValidationError

from experiments.post_training.task_curation.receipt_shards import (
    read_receipt_shards,
    receipts_from_documents,
    receipts_from_references,
)
from experiments.post_training.task_curation.reference_data import (
    DataReferenceIndex,
    commit_reference_documents,
    load_referenced_json,
)
from experiments.post_training.task_curation.source import CatalogConfig, RlDataSource
from infra.marina.apps.rl_data_catalog.server.source_identity import canonical_source_id

LICENSE_RECEIPT_INDEX = Path(__file__).with_name("datasets") / "license_receipts" / "index.json"
LICENSE_RECEIPT_REPO = "open-athena/marin-license-receipts"
BANNED_SOURCES_ISSUE = LICENSE_REGISTRY_ISSUE


def read_license_receipts(path: Path) -> dict[str, LicenseReceipt]:
    """Reviewed receipts from a staging directory, a staged receipts file, or the committed index.

    ``license_check --receipts-output`` writes a single ``{source_id: receipt}`` file;
    the reference index pins the private dataset revision; a directory holds
    ``part-*.json`` receipt shards. All three resolve to the same validated map.
    """
    if path.is_dir():
        receipts = read_receipt_shards(
            path,
            LicenseReceipt,
            "license receipt",
            load_json=lambda shard: json.loads(shard.read_text()),
        )
    else:
        document = json.loads(path.read_text())
        try:
            DataReferenceIndex.model_validate(document)
        except ValidationError:
            # A single staged receipts document, as license_check --receipts-output writes.
            receipts = receipts_from_documents({path.name: document}, LicenseReceipt, "license receipt")
        else:
            # The index-ordered registry read: a source re-pinned by a newer reference
            # (the licence-resolution repair path) resolves to that newest receipt.
            receipts = receipts_from_references(load_referenced_json(path), LicenseReceipt, "license receipt")
    if any(key != receipt.source_id for key, receipt in receipts.items()):
        raise ValueError("License registry key differs from the receipt source identity")
    return receipts


class AppendWouldRewriteSharedShard(ValueError):
    """An append that would rewrite a shared shard; the receipts owners own re-pinning."""


VARIANT_FAMILY = "rebind"
"""The variant shard family: single-source documents that re-pin a source whose
earlier receipt lives in a shared shard, without rewriting that shard."""


def variant_document_path(receipt: LicenseReceipt) -> str:
    """The content-addressed variant document path for one re-pinned receipt."""
    payload = json.dumps(receipt.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
    return f"{VARIANT_FAMILY}/{hashlib.sha256(payload.encode()).hexdigest()}.json"


def append_variant_license_receipt(index_path: Path, receipt: LicenseReceipt, *, message: str) -> str:
    """Re-pin one source's receipt through a variant shard, append-only.

    The receipt lands in a NEW content-addressed variant document and the committed
    index gains its reference LAST: the newest-reference reader then resolves the
    source to the re-pinned receipt while every shared shard keeps its exact bytes
    (the superseded receipt stays as lineage). An identical re-append is refused.
    """
    key = canonical_source_id(receipt.source_id)
    if key != receipt.source_id:
        raise ValueError("License registry key differs from the receipt source identity")
    index = json.loads(index_path.read_text())
    path = variant_document_path(receipt)
    if any(ref["path"] == path for ref in index["references"]):
        raise ValueError(f"The variant document {path} is already referenced; a duplicate re-append is refused")
    row = json.dumps({key: receipt.model_dump(mode="json")}, indent=2, sort_keys=True) + "\n"
    return commit_reference_documents(index_path, {path: row.encode()}, message=message)


def append_license_receipt(index_path: Path, receipt: LicenseReceipt, *, message: str) -> str:
    """Register one reviewed receipt in the referenced registry and bump the committed index.

    The write is append-only: the receipt lands in a NEW part file in the original shard
    family and every existing shard keeps its exact bytes. The variant family
    (``rebind/*.json``) is excluded from the strict part-family validation and the part
    numbering — it re-pins sources whose earlier receipts live in shared shards, and the
    newest-reference reader resolves those sources to their re-pins. A source whose
    resolved receipt already exists (in a shared shard or a variant re-pin) is refused
    with a typed error: the ordinary append registers new sources only, and re-pinning
    routes through the variant family.
    """
    key = canonical_source_id(receipt.source_id)
    if key != receipt.source_id:
        raise ValueError("License registry key differs from the receipt source identity")
    documents = load_referenced_json(index_path)
    original = {
        name: document
        for name, document in documents.items()
        if Path(name).parent != Path(VARIANT_FAMILY) and re.fullmatch(r"part-\d+\.json", Path(name).name)
    }
    # The strict duplicate refusal applies within the original part family; the variant
    # family re-pins sources deliberately (the newest-reference reader resolves them).
    receipts_from_documents(original, LicenseReceipt, "license receipt")
    resolved = receipts_from_references(documents, LicenseReceipt, "license receipt")
    row = json.dumps({key: receipt.model_dump(mode="json")}, indent=2, sort_keys=True) + "\n"
    if key in resolved:
        held = next(name for name, document in documents.items() if key in document)
        raise AppendWouldRewriteSharedShard(
            f"{key} already holds a receipt in {held}; appending its new pin would duplicate the source "
            "identity across references. Land the re-pin in a variant shard family instead."
        )
    directories = {Path(name).parent for name in original}
    if len(directories) > 1:
        raise ValueError("License receipt shards span multiple directories; select one complete shard family")
    directory = next(iter(directories), Path("."))
    numbered = [
        int(match.group(1)) for name in original if (match := re.fullmatch(r"part-(\d+)\.json", Path(name).name))
    ]
    part = max(numbered, default=-1) + 1
    return commit_reference_documents(
        index_path, {str(directory / f"part-{part:03d}.json"): row.encode()}, message=message
    )


def bind_license_lineage(
    receipts: dict[str, LicenseReceipt], source_id: str, parent_source_id: str
) -> dict[str, LicenseReceipt]:
    """Apply one declared license lineage: the parent's reviewed receipt re-keyed to
    the declared source identity (the same licensed upstream; a license never changes
    after ingest).

    Fails closed: a missing parent receipt refuses the lineage, and a source that
    already has its own reviewed receipt refuses the derivation — drop the lineage
    from the config once the receipt exists in the registry.
    """
    parent = receipts.get(parent_source_id)
    if parent is None:
        raise ValueError(f"the license lineage's parent receipt is missing: {source_id} <- {parent_source_id}")
    if source_id in receipts:
        raise ValueError(
            f"the license lineage shadows a reviewed receipt in the registry: {source_id}; "
            "drop the lineage from its ingest config"
        )
    return {**receipts, source_id: parent.model_copy(update={"source_id": source_id})}


def bind_license_receipt[ConfigT: CatalogConfig](
    source: RlDataSource[ConfigT], receipt: LicenseReceipt | None
) -> RlDataSource[ConfigT]:
    """Bind the source's ingest licence record; every revision of the source inherits it.

    The lookup is by source_id (ruling 2026-11-27): the record's own pin is the ingest
    pin, and a declaration at any later revision binds the same record without a pin
    match — a licence never changes after ingest. A record that belongs to another
    source never binds, and the gate fails closed on the missing evidence.
    """
    if receipt is not None and receipt.source_id != source.info.id:
        return replace(source, info=replace(source.info, license_receipt=None))
    return replace(source, info=replace(source.info, license_receipt=receipt))


def licensed_source[ConfigT: CatalogConfig](source: RlDataSource[ConfigT]) -> RlDataSource[ConfigT]:
    """Load the canonical reviewed receipt, then enforce permission before any graph work."""
    if source.info.license_receipt is None:
        receipts = read_license_receipts(LICENSE_RECEIPT_INDEX)
        source = bind_license_receipt(source, receipts.get(source.info.id))
    source.require_license()
    return source
