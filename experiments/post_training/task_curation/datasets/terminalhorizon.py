# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""TerminalHorizon's 1,535 long-horizon terminal task environments in Harbor package format.

The eight data/tasks-*.tar.gz shards hold one task directory per top-level package. Each package
is lowered with the Harbor importer into a TaskSpec carrying its instruction, environment, verifier
and solution.
"""

from functools import partial

from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.pipeline.inputs import SourceFormat
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.datasets.harbor_cohorts import (
    REGISTRY_HOSTS,
    VERSION,
    convert_package,
)
from experiments.post_training.task_curation.harbor_packages import staged_tar_package_rows
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

DATASET = "TerminalHorizon-Environment"
REPO = "shunzou05/TerminalHorizon-Environment"
REVISION = "738be330117f1ea26309803ddaa592bae2a661c4"
SUBSET = "train"
SOURCE_ID = source_identifier(SourceOrigin.SHUNZOU05, DATASET, SUBSET, None)
README_SHA256 = "0083fc096f15ac281cca3074920a7c460a6dca7bf8fde723b7f5ddb3ebdeb004"


def license_receipt() -> LicenseReceipt:
    """The dataset card's Apache-2.0 license at the pinned revision."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at="2026-12-24T15:40:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md",
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=["apache-2.0"],
                quoted_lines=["license: apache-2.0"],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.SHUNZOU05,
                upstream_dataset=DATASET,
                upstream_name="TerminalHorizon Environments",
                subset=SUBSET,
                build_path="TerminalHorizon Harbor package intake",
                family="terminal",
                tags=("agentic", "harbor", "terminal", "license:apache-2.0"),
                task_format=TaskFormat.HARBOR,
                license_receipt=license_receipt(),
                notes=(
                    "1,535 Harbor task packages from the eight data/tasks-*.tar.gz shards, each lowered with "
                    "its own instruction, environment, verifier and solution."
                ),
            ),
            config=CurationRecipe(
                name="terminalhorizon-environments-train",
                source=HfSource(
                    REPO,
                    REVISION,
                    ("data/tasks-*.tar.gz",),
                    SourceFormat.GENERATED,
                    read=partial(staged_tar_package_rows, depth=0),
                ),
                convert=convert_package,
                version=VERSION,
                intended_use=IntendedUse.TRAIN,
                web_hosts=REGISTRY_HOSTS,
            ),
        )
    ]
