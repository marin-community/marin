# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""POLARIS-Project/Polaris-Dataset-53K canonical TaskSpec release."""

from dataclasses import replace

from finestore.rl.status_taxonomy import DataRestriction

from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_canonical_prebuilt
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

POLARIS_REPO = "open-athena/polaris-project-polaris-dataset-53k-contracts-v7-drops-20261207-v1"
POLARIS_REVISION = "23fab1d4c64766868cf93022566d7f90c61e57d4"
POLARIS_VERSION = "2026.12.07.1"
POLARIS_EXPECTED_ROWS = 48657
POLARIS_BUILD_PATH = "Campaign Release"


def sources() -> list[RlDataSource]:
    """Declare the reviewed POLARIS-Dataset-53K drop release."""
    config = PrebuiltCohort(
        name="polaris-dataset-53k",
        version=POLARIS_VERSION,
        repo=POLARIS_REPO,
        revision=POLARIS_REVISION,
        expected_rows=POLARIS_EXPECTED_ROWS,
    )
    info = SourceInfo(
        data_restriction=DataRestriction.OPEN,
        upstream_dataset="Polaris-Dataset-53K",
        upstream_name="POLARIS Dataset 53K",
        subset=None,
        build_path=POLARIS_BUILD_PATH,
        origin=SourceOrigin.POLARIS_PROJECT,
        upstream_url="https://huggingface.co/datasets/POLARIS-Project/Polaris-Dataset-53K",
        family="math-answer",
        tags=("rlvr", "math", "campaign-release", "converted"),
        task_format=TaskFormat.TASKCOMPENDIUM,
        notes=(
            "48,657 POLARIS-Project/Polaris-Dataset-53K math tasks: the 2026-12-04 contracts v7 "
            "canonical TaskSpec release with the reviewed Polaris task drops applied "
            "(2026-12-07 drops release). The drop lists live under "
            "s3://marin-us-east-02a/marin/rl-data/inputs/big-mochi-drops-polaris-v3, and "
            "scripts/big_mochi_polaris_drops.py records every reviewed drop with its source row, "
            "reason and evidence."
        ),
    )
    return [
        RlDataSource(
            pipeline=import_canonical_prebuilt,
            config=config,
            info=replace(info, dataset=config.dataset),
        )
    ]
