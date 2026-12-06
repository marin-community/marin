# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""FACET-Terminal-Tasks-6k at its contract-repaired prepared-image pin."""

# Build provenance: no builder for this prepared-image cohort is checked into this repository. The
# Atlas prepared-image campaign assembled and repaired the cohort outside it; the pinned published
# release below is the only artifact this catalog can name.

from finestore.rl.status_taxonomy import DataRestriction

from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_prebuilt
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

UPSTREAM = "FACET-Terminal/FACET-Terminal-Tasks-6k"
UPSTREAM_REVISION = "b2d02645932e3989c8332a41e57d0f0855de7002"
PREPARED_REPO = "open-athena/facet-terminal-tasks-6k-prepared-images-20261124-contract-v1"
PREPARED_REVISION = "71fe5ec64454b53350ec9a8d281ce39627ab67db"
CONVERTER_VERSION = "2026.11.24.facet-contract-repair.1"
COUNT = 6010
REPAIR_PROTOCOL = "facet-terminal-contract-v1"


def sources() -> list[RlDataSource[PrebuiltCohort]]:
    return [
        RlDataSource(
            pipeline=import_prebuilt,
            config=PrebuiltCohort(
                name="facet-terminal-tasks-6k",
                version=CONVERTER_VERSION,
                repo=PREPARED_REPO,
                revision=PREPARED_REVISION,
                expected_rows=COUNT,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.FACET_TERMINAL,
                upstream_dataset=UPSTREAM,
                upstream_name="FACET-Terminal-Tasks-6k",
                upstream_url=f"https://huggingface.co/datasets/{UPSTREAM}/tree/{UPSTREAM_REVISION}",
                build_path=(
                    "Prepared native-image pin with the versioned SHARED-contract repair "
                    f"({REPAIR_PROTOCOL}): RootDeliveryContracts derived from each package's pinned "
                    "private verifier files"
                ),
                family="terminal",
                tags=("license:apache-2.0", "facet-terminal", "terminal", "pristine-image", "root-delivery"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                notes=(
                    "Contract-repaired prepared-image pin of FACET-Terminal-Tasks-6k (6,010 canonical TaskSpecs "
                    "pinned to ghcr.io/marin-community/atlas-facet runtime images by digest)."
                ),
            ),
        )
    ]
