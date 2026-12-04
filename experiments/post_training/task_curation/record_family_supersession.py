# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Record a common-input repair's exact archived output and receipt family pins."""

import argparse
from pathlib import Path

from experiments.post_training.task_curation.declaration_audit import DeclaredPin, canonical_layer
from experiments.post_training.task_curation.exclusion_registry import receipt_anchor
from experiments.post_training.task_curation.family_supersession import (
    RETAINED_DIRECTORY,
    FamilySupersession,
    SupersededPin,
    append_supersession,
    committed_references,
)
from experiments.post_training.task_curation.ingest_registration import REGISTRATION_DIRECTORY, IngestAdmission
from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestMode
from experiments.post_training.task_curation.registry import RegistryReference, read_registry_document
from experiments.post_training.task_curation.remediation_binding import RetainedReleaseReceipt


def source_reference(checkout: Path, directory: Path, source_id: str) -> RegistryReference:
    matches = [
        ref for ref in committed_references(checkout, directory).values() if source_id in read_registry_document(ref)
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one committed receipt pointer for {source_id} in {directory}")
    return matches[0]


def record_source_supersession(checkout: Path, source_id: str, ruling_message_id: str) -> Path:
    """The offline command: resolve the committed admission pointer and verify
    the canonical layer selects the repair output before recording."""
    admission_ref = source_reference(
        checkout, REGISTRATION_DIRECTORY.relative_to(Path(__file__).resolve().parents[3]), source_id
    )
    admission = IngestAdmission.model_validate(read_registry_document(admission_ref)[source_id])
    retained_ref = source_reference(checkout, RETAINED_DIRECTORY, source_id)
    old = RetainedReleaseReceipt.model_validate(read_registry_document(retained_ref)[source_id])
    layer, families, _, _ = canonical_layer()
    selected = layer.selected.get(source_id)
    if selected is None or (selected.repo, selected.revision) != (
        admission.retained.publication.repo,
        admission.retained.publication.revision,
    ):
        raise ValueError("Common-input supersession requires the validated repair output to be selected")
    return _append_supersession(
        checkout, source_id, ruling_message_id, admission_ref, retained_ref, admission, old, families
    )


def fold_family_supersession(checkout: Path, source_id: str, admission_ref: RegistryReference) -> Path | None:
    """Fold the family-supersession record into the admission's own landing
    commit when the retained-receipt family holds an older row for the source;
    ``None`` when the source has no committed family row (a first-time
    qualification supersedes nothing). The landing guarantees the selection:
    the admission and the record share one commit."""
    admission = IngestAdmission.model_validate(read_registry_document(admission_ref)[source_id])
    if admission.policy.mode not in (IngestMode.REPAIR, IngestMode.IMPROVE):
        return None
    # The record anchors the admission receipt: the first 32 hex of the
    # pointer's digest identifies the authorizing receipt.
    ruling_message_id = receipt_anchor(admission_ref)
    matches = [
        reference
        for reference in committed_references(checkout, RETAINED_DIRECTORY).values()
        if source_id in read_registry_document(reference)
    ]
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError(f"Expected one committed receipt pointer for {source_id} in {RETAINED_DIRECTORY}")
    retained_ref = matches[0]
    old = RetainedReleaseReceipt.model_validate(read_registry_document(retained_ref)[source_id])
    _, families, _, _ = canonical_layer()
    return _append_supersession(
        checkout, source_id, ruling_message_id, admission_ref, retained_ref, admission, old, families
    )


def _append_supersession(
    checkout: Path,
    source_id: str,
    ruling_message_id: str,
    admission_ref: RegistryReference,
    retained_ref: RegistryReference,
    admission: IngestAdmission,
    old: RetainedReleaseReceipt,
    families: dict[str, dict[str, DeclaredPin]],
) -> Path:
    """Build the record from the resolved inputs and append it content-addressed."""
    publication, upstream = admission.retained.publication, admission.policy.upstream
    pins = [
        SupersededPin(
            family="retained release receipts",
            dataset_id=old.publication.repo,
            dataset_revision=old.publication.revision,
        )
    ]
    for family, rows in sorted(families.items()):
        pin = rows.get(source_id)
        if pin is not None and (pin.dataset_id, pin.dataset_revision) == (
            old.publication.repo,
            old.publication.revision,
        ):
            pins.append(
                SupersededPin.model_validate(
                    {
                        "family": family,
                        "dataset_id": pin.dataset_id,
                        "dataset_revision": pin.dataset_revision,
                        "converter_version": pin.converter_version,
                    }
                )
            )
    record = FamilySupersession(
        source_id=source_id,
        ruling_message_id=ruling_message_id,
        repair_admission=admission_ref,
        retained_receipt=retained_ref,
        predecessor_repository=upstream.repository,
        predecessor_revision=upstream.revision,
        old_output_repository=old.publication.repo,
        old_output_revision=old.publication.revision,
        repair_output_repository=publication.repo,
        repair_output_revision=publication.revision,
        archived_pins=tuple(pins),
    )
    return append_supersession(checkout, record)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--ruling-message-id", required=True)
    args = parser.parse_args()
    checkout = Path(__file__).resolve().parents[3]
    print(record_source_supersession(checkout, args.source_id, args.ruling_message_id))


if __name__ == "__main__":
    main()
