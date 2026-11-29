# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Compose immutable qualification passes without replacing their source plans."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.identity import canonical_sha256

from experiments.post_training.task_curation.release_stages.exposure_probe import seal
from experiments.post_training.task_curation.release_stages.manifest import ArtifactRef, read_ref
from experiments.post_training.task_curation.release_stages.reverification_index import (
    ReverificationIndex,
    collect_index,
)
from experiments.post_training.task_curation.release_stages.reverification_plan import ReverificationPlan

MAX_CATALOG_DEPTH = 64


class QualificationCatalog(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["atlas-definition-qualification-catalog-v1"] = "atlas-definition-qualification-catalog-v1"
    previous: ArtifactRef
    addition: ArtifactRef


@dataclass(frozen=True)
class QualificationPass:
    reference: ArtifactRef
    index: ReverificationIndex
    plan: ReverificationPlan

    @property
    def source_ids(self) -> set[str]:
        return (
            {source.source_id for source in self.plan.sources}
            | set(self.index.demotions)
            | set(self.index.planned_pending)
            | set(self.index.excluded)
        )


@dataclass(frozen=True)
class Qualifications:
    authority: ArtifactRef
    passes: tuple[QualificationPass, ...]

    @property
    def owners(self) -> dict[str, QualificationPass]:
        return {source_id: entry for entry in self.passes for source_id in entry.source_ids}


def read_qualification_index(reference: ArtifactRef) -> QualificationPass:
    """Reconstruct a complete successful pass from its original paired evidence."""
    index = ReverificationIndex.model_validate(read_ref(reference))
    if index.blocked or collect_index(index.plan, index.preparation, index.controls, index.corrections) != index:
        raise ValueError("Definition qualifications are blocked or differ from their paired evidence")
    return QualificationPass(reference, index, ReverificationPlan.model_validate(read_ref(index.plan)))


def read_qualifications(reference: ArtifactRef) -> Qualifications:
    """Validate the append-only chain and select each source's latest participating pass."""
    chain, additions, visited = reference, [], set()
    for _ in range(MAX_CATALOG_DEPTH):
        identity = (chain.uri, chain.sha256)
        if identity in visited:
            raise ValueError("Qualification catalog repeats an authority reference")
        visited.add(identity)
        document = read_ref(chain)
        if document.get("kind") == "atlas-definition-qualification-index-v1":
            entries = [read_qualification_index(chain)]
            break
        catalog = QualificationCatalog.model_validate(document)
        additions.append(catalog.addition)
        chain = catalog.previous
    else:
        raise ValueError("Qualification catalog exceeds the bounded history depth")
    for addition in reversed(additions):
        if any(addition == entry.reference for entry in entries):
            raise ValueError("Qualification catalog repeats a completed pass")
        entries.append(read_qualification_index(addition))
    return Qualifications(reference, tuple(entries))


def publish_catalog(previous: ArtifactRef, addition: ArtifactRef, output_root: str) -> ArtifactRef:
    """Append one fully verified pass; retain every previous index and plan unchanged."""
    existing = read_qualifications(previous)
    if any(addition == entry.reference for entry in existing.passes):
        raise ValueError("Qualification pass is already in this catalog")
    read_qualification_index(addition)
    document = QualificationCatalog(previous=previous, addition=addition).model_dump(mode="json")
    return seal(str(StoragePath(output_root) / (canonical_sha256(document) + ".json")), document)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-ref", type=Path, required=True)
    parser.add_argument("--addition-ref", type=Path, required=True)
    parser.add_argument("--artifact-root", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    configure_coreweave_s3()
    previous = ArtifactRef.model_validate_json(args.previous_ref.read_text())
    addition = ArtifactRef.model_validate_json(args.addition_ref.read_text())
    if args.write:
        # The submission module imports the build gate, which consumes this catalog.
        from experiments.post_training.task_curation.release_stages.reverification_jobs import (  # noqa: PLC0415
            require_clean_landed_checkout,
        )

        require_clean_landed_checkout()
        reference = publish_catalog(previous, addition, args.artifact_root)
        args.output.write_text(reference.model_dump_json() + "\n")
        return
    existing = read_qualifications(previous)
    new = read_qualification_index(addition)
    if any(entry.reference == addition for entry in existing.passes):
        raise ValueError("Qualification pass is already in this catalog")
    candidate = QualificationCatalog(previous=previous, addition=addition)
    args.output.write_text(candidate.model_dump_json(indent=2) + "\n")
    print(f"Read-only: {len(existing.passes)} existing passes; {len(new.source_ids)} sources in the addition")


if __name__ == "__main__":
    main()
