# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Immutable decisions archiving exact receipt pins after a common-input repair."""

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from experiments.post_training.task_curation.ingest_registration import IngestAdmission
from experiments.post_training.task_curation.ingest_stages.ingest_config import IngestMode
from experiments.post_training.task_curation.registry import RegistryReference, read_registry_document
from experiments.post_training.task_curation.remediation_binding import RetainedReleaseReceipt

RECORD_DIRECTORY = Path("experiments/post_training/task_curation/datasets/family_supersessions")
RETAINED_DIRECTORY = Path("experiments/post_training/task_curation/datasets/retained_release_receipts")
ReceiptFamily = Literal[
    "retained release receipts", "census receipts", "within-source dedup", "lexical receipts", "grading census receipts"
]


class SupersededPin(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    family: ReceiptFamily
    dataset_id: str
    dataset_revision: str
    converter_version: str | None = None


class FamilySupersession(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-common-input-family-supersession-v1"] = "atlas-common-input-family-supersession-v1"
    source_id: str
    ruling_message_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    repair_admission: RegistryReference
    retained_receipt: RegistryReference
    predecessor_repository: str
    predecessor_revision: str
    old_output_repository: str
    old_output_revision: str
    repair_output_repository: str
    repair_output_revision: str
    archived_pins: tuple[SupersededPin, ...]

    @model_validator(mode="after")
    def exact_archived_output(self):
        families = [pin.family for pin in self.archived_pins]
        if len(set(families)) != len(families) or "retained release receipts" not in families:
            raise ValueError("Supersession must name each archived family once, including the old retained output")
        if any(
            (pin.dataset_id, pin.dataset_revision) != (self.old_output_repository, self.old_output_revision)
            for pin in self.archived_pins
        ):
            raise ValueError("Supersession can archive only pins at its exact old output")
        return self

    def encoded(self) -> bytes:
        return (json.dumps(self.model_dump(mode="json"), indent=2, sort_keys=True) + "\n").encode()

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.encoded()).hexdigest()


def committed_references(checkout: Path, directory: Path) -> dict[str, RegistryReference]:
    """Read pointer bytes from HEAD, ignoring edited and untracked files."""
    paths = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", "HEAD", "--", directory.as_posix()], cwd=checkout, text=True
    ).splitlines()
    return {
        path: RegistryReference.model_validate_json(
            subprocess.check_output(["git", "show", f"HEAD:{path}"], cwd=checkout)
        )
        for path in paths
        if path.endswith(".json")
    }


def validate_supersession(record: FamilySupersession) -> None:
    """Verify both full receipts, their source identities and their sealed common input.

    A repair admission and a first-time ingest admission both qualify: an ingest
    admission supersedes a previously bound retained release of the same source, and
    the committed receipt pointer in the retained-release family is the proof it was
    bound. Both modes gate on the exact source identity and the sealed common input.
    """
    admission = IngestAdmission.model_validate(read_registry_document(record.repair_admission)[record.source_id])
    old = RetainedReleaseReceipt.model_validate(read_registry_document(record.retained_receipt)[record.source_id])
    publication = admission.retained.publication
    upstream = admission.policy.upstream
    predecessor = (record.predecessor_repository, record.predecessor_revision)
    if (
        admission.policy.mode not in (IngestMode.REPAIR, IngestMode.INGEST, IngestMode.IMPROVE)
        or {admission.source_id, admission.policy.source_id, admission.retained.source_id, old.source_id}
        != {record.source_id}
        or (upstream.repository, upstream.revision) != predecessor
        or (publication.plan.source_dataset_id, publication.plan.source_revision) != predecessor
        or (old.publication.repo, old.publication.revision) != (record.old_output_repository, record.old_output_revision)
        or (publication.repo, publication.revision) != (record.repair_output_repository, record.repair_output_revision)
    ):
        raise ValueError("Family supersession differs from the full source, input or output receipt lineage")
    # The OLD release's plan provenance ties to the predecessor only for a
    # COMMON-INPUT repair (the old release's plan names the same dataset as the
    # new upstream, so a forged same-dataset revision still rejects). A taskspec
    # requalification is a REPIN — the admission's upstream moves to the
    # repinned dataset, so the superseded release's plan points at the original
    # cohort by design (the junit-v6 repin measured the 20261112 cohort against
    # the 20261124g taskspec pin). The old receipt's identity is pinned to the
    # record's source by the set check above either way.
    if (
        old.publication.plan.source_dataset_id == upstream.repository
        and (
            old.publication.plan.source_dataset_id,
            old.publication.plan.source_revision,
        )
        != predecessor
    ):
        raise ValueError("Family supersession differs from the full source, input or output receipt lineage")


def committed_supersessions(checkout: Path) -> tuple[FamilySupersession, ...]:
    paths = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", "HEAD", "--", RECORD_DIRECTORY.as_posix()], cwd=checkout, text=True
    ).splitlines()
    records = []
    for name in paths:
        raw = subprocess.check_output(["git", "show", f"HEAD:{name}"], cwd=checkout)
        record = FamilySupersession.model_validate_json(raw)
        if Path(name).name != record.digest + ".json" or raw != record.encoded():
            raise ValueError("Family supersession record differs from its immutable content address")
        validate_supersession(record)
        records.append(record)
    return tuple(records)


def append_supersession(checkout: Path, record: FamilySupersession) -> Path:
    """Append a verified content-addressed decision without touching receipt shards."""
    validate_supersession(record)
    path = checkout / RECORD_DIRECTORY / (record.digest + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != record.encoded():
            raise ValueError("Existing supersession bytes differ; append cannot rewrite a record")
        return path
    with path.open("xb") as stream:
        stream.write(record.encoded())
    return path
