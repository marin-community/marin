# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""FWeindel/validated-tasks source declarations (endless, pymethods2test_v1, mimo_v1)."""

# Build provenance: the unmerged atlas-env-audit branch at 71f91c2cd0 builds and publishes the pinned
# MiMo cohort: datasets/mimo/images.py builds and pins the per-task images, and
# datasets/mimo/publish.py verifies and uploads the repaired release.

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_prebuilt
from experiments.post_training.task_curation.source import (
    RlDataSource,
    SourceInfo,
    SourceOrigin,
    SourceReference,
    TaskFormat,
)

DATASET = "FWeindel/validated-tasks"
TASK_REVISION = "317659ac88c8b706d318020c5fc3813a931fb6ec"
MIMO_PREPARED_REPO = "open-athena/fweindel-validated-tasks-mimo-v1-local-images-20261122-b-v1"
MIMO_PREPARED_REVISION = "9efbd74114d232e5d3607af847c75418a1a798d8"
MIMO_CONVERTER_VERSION = "2026.11.22.native-prepared-images.1"
MIMO_COUNT = 2509


def sources() -> list[RlDataSource]:
    return [
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.FWEINDEL,
                upstream_dataset="validated-tasks",
                upstream_name="EndlessTerminals native tasks",
                upstream_url=f"https://huggingface.co/datasets/{DATASET}/tree/{TASK_REVISION}",
                subset="endless",
                intended_use=IntendedUse.TRAIN,
                family="terminal",
                task_format=TaskFormat.TASKCOMPENDIUM,
                build_path=(
                    "Combined original-pair cohort at the upstream pin; pristine per-folder image runtimes preserved"
                ),
                tags=("endless", "terminal", "pristine-sif", "cohort:original-pair"),
                dataset=SourceReference(
                    DATASET,
                    TASK_REVISION,
                    f"https://huggingface.co/datasets/{DATASET}/tree/{TASK_REVISION}",
                ),
                notes=(
                    "Verified original-pair cohort (endless_v2 + endless_v3, 2,069 tasks) at the upstream "
                    "FWeindel/validated-tasks pin; pristine SIF images preserved."
                ),
            )
        ),
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.FWEINDEL,
                upstream_dataset="validated-tasks",
                upstream_name="PyMethods2Test native tasks",
                upstream_url=f"https://huggingface.co/datasets/{DATASET}/tree/{TASK_REVISION}/pymethods2test_v1",
                subset="pymethods2test_v1",
                intended_use=IntendedUse.TRAIN,
                family="unit-test-gen",
                task_format=TaskFormat.TASKCOMPENDIUM,
                build_path=(
                    "Original native Harbor package bytes bound to digest-pinned prepared images and "
                    "SHARED root-delivery verifier contracts"
                ),
                tags=("pymethods2test", "language:python", "root-delivery"),
                dataset=SourceReference(
                    DATASET,
                    TASK_REVISION,
                    f"https://huggingface.co/datasets/{DATASET}/tree/{TASK_REVISION}/pymethods2test_v1",
                ),
                notes=(
                    "Complete raw validated PyMethods2Test population (4,990 rows) at the FWeindel/validated-tasks "
                    "pin; native Harbor packages sharing three prepared Apptainer environment classes."
                ),
            )
        ),
        RlDataSource(
            pipeline=import_prebuilt,
            config=PrebuiltCohort(
                name="mimo-v1",
                version=MIMO_CONVERTER_VERSION,
                repo=MIMO_PREPARED_REPO,
                revision=MIMO_PREPARED_REVISION,
                expected_rows=MIMO_COUNT,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.FWEINDEL,
                upstream_dataset="validated-tasks",
                upstream_name="FWeindel validated-tasks",
                upstream_url=f"https://huggingface.co/datasets/{DATASET}/tree/{TASK_REVISION}/mimo_v1",
                subset="mimo_v1",
                family="competitive-programming",
                task_format=TaskFormat.TASKCOMPENDIUM,
                build_path="Prepared native-image cohort with local-image pin",
                tags=("mimo", "pristine-image", "local-image"),
                notes=(
                    "Privately pinned MiMo code population (2,509 tasks) converted from "
                    "FWeindel/validated-tasks mimo_v1 with prepared local images."
                ),
            ),
        ),
    ]
