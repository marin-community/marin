# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""FACET-Terminal-Tasks-6k at its model-repaired canonical TaskSpec pin.

The pinned cohort is read as canonical TaskSpec rows. The converter ingests each
published task unchanged under its staged row identity, so re-pinning a repaired
FACET-Terminal release means moving the source pin and the README digest below to
the new release together.

The repair campaign that produced this release ran from tooling kept outside this
repository, so there is no in-repo builder to point at. The published release
carries the provenance instead: its receipt at
``s3://marin-rno2a/marin/users/benfeuer/facet-repair/atlas_release_v2/receipt.json``
records the row count, the withheld-row check and the per-row TaskSpec hashes
that the publish and audit steps re-verify, and the per-row v2 delta behind those
rows stays at ``s3://marin-rno2a/marin/users/benfeuer/facet-repair/dataset/v2/``.
"""

from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import IntendedUse, RawRow

from experiments.post_training.task_curation.environment_fidelity import missing_environment
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.prebuilt import require_recorded_hash
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

UPSTREAM = "FACET-Terminal/FACET-Terminal-Tasks-6k"
UPSTREAM_REVISION = "b2d02645932e3989c8332a41e57d0f0855de7002"
PREPARED_REPO = "open-athena/facet-terminal-tasks-6k-model-repair-20261225-v2"
PREPARED_REVISION = "fc3998aeb993ea39ef7ecb498127b753654793f4"
CONVERTER_VERSION = "2026.12.25.3"
REPAIR_PROTOCOL = "facet-terminal-model-repair-v1"
SOURCE_ID = "FACET-Terminal:FACET-Terminal/FACET-Terminal-Tasks-6k"
UPSTREAM_LICENSE_SHA256 = "92b4cfc6e736d9f1567eb2d7a2fa67095fba0fbd5f532bc9c01b03abfc3ebdde"
UPSTREAM_LICENSE_QUOTE = 'Licensed under the Apache License, Version 2.0 (the "License");'
LICENSE_IDS = ("apache-2.0",)
README_SHA256 = "47ce2e76e399bad230ac09e4008abc4fd9f8d1ff5aca86475912df420601a71e"


def license_receipt() -> LicenseReceipt:
    """The upstream Apache-2.0 licence document and the repaired release card at the pin."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=PREPARED_REPO,
        revision=PREPARED_REVISION,
        resolved_at="2026-12-26T02:25:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{UPSTREAM}/blob/{UPSTREAM_REVISION}/LICENSE",
                kind="licence_file",
                sha256=UPSTREAM_LICENSE_SHA256,
                license_ids=list(LICENSE_IDS),
                quoted_lines=[UPSTREAM_LICENSE_QUOTE],
            ),
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{PREPARED_REPO}/blob/{PREPARED_REVISION}/README.md",
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=list(LICENSE_IDS),
                quoted_lines=["license: apache-2.0"],
            ),
        ],
        bundled_third_party=False,
        # The v1 campaign repaired the task text with a model, and the v2 delta rewrites 24 more
        # instructions, so the published rows carry model-generated content.
        model_generated_outputs=True,
    )


def convert(row: RawRow, _context: ConversionContext) -> TaskSpec:
    """Read one published task spec unchanged under its staged row identity."""
    document = row.data.get("task_spec")
    if not isinstance(document, str):
        raise ValueError("FACET prepared row has no task_spec document")
    published = TaskSpec.model_validate_json(document)
    require_recorded_hash(document, str(row.data.get("task_sha256")), published.id)
    unavailable = missing_environment(published)
    if unavailable is not None:
        raise ValueError(f"FACET prepared row has no usable environment: {unavailable}")
    return published.model_copy(update={"id": row.id, "source": row.source})


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            config=CurationRecipe(
                name="facet-terminal-tasks-6k",
                version=CONVERTER_VERSION,
                intended_use=IntendedUse.TRAIN,
                source=HfSource(PREPARED_REPO, PREPARED_REVISION, ("tasks.parquet",), SourceFormat.PARQUET),
                convert=convert,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.FACET_TERMINAL,
                upstream_dataset=UPSTREAM,
                upstream_name="FACET-Terminal-Tasks-6k",
                upstream_url=f"https://huggingface.co/datasets/{UPSTREAM}/tree/{UPSTREAM_REVISION}",
                build_path=(
                    "Repaired FACET-Terminal canonical TaskSpec release "
                    f"({REPAIR_PROTOCOL}) with the v2 prompt-fixed delta applied by POOL_TASK_KEY, on the native "
                    "canonical TaskSpec schema with inline docker_build environments, with existing Atlas "
                    "QC-excluded and QC-BAD rows withheld"
                ),
                family="terminal",
                tags=("license:apache-2.0", "facet-terminal", "terminal", "pristine-image", "root-delivery"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                license_receipt=license_receipt(),
                notes=(
                    "Model-repaired FACET-Terminal-Tasks-6k canonical release (5,968 rows, canonical TaskSpec "
                    "schema 0.31 with inline docker_build environments): campaign scope 6,010 rows, 5,730 "
                    "changed tasks with 100% oracle pass, 290/290 empty-submission rejections, 201 reverted "
                    "to exact upstream TaskSpec, 31 unbuildable-image tasks unchanged upstream. 42 rows "
                    "marked by existing Atlas QC exclusions or exact QC BAD verdicts are withheld "
                    "(bad_reintroduced == 0), leaving 5,968 published rows. The v2 release replaces 24 rows "
                    "with prompt-fixed TaskSpecs applied by POOL_TASK_KEY (oracle 24/24 pass, empty 24/24 "
                    "fail, environments byte-identical), so 5,944 rows stay byte-identical to v1 and no "
                    "withheld row returns. The converter ingests each published TaskSpec unchanged under its "
                    "staged row identity and verifies its recorded SHA-256 and environment."
                ),
            ),
        )
    ]
