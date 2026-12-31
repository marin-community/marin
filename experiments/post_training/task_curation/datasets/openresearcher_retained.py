# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The served OpenResearcher training population, imported at its retained pin.

The Atlas serves a retained TaskSpec subset of OpenResearcher/OpenResearcher-Dataset
(283 of the grounded research tasks). Every row binds the ``machine-tool:v1`` requirement
that `datasets/openresearcher/contract.py` pins and the runtime in `datasets/openresearcher/`
serves, so the import rejects a cohort whose requirement or advertised tools differ from
that pin. The published retained cohort is the served payload, so the declaration imports
that cohort rather than re-running the grounded research intake.
"""

from functools import partial

from finestore.rl.curation import OversightEvidence, OversightLevel
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.models import TaskSpec

from experiments.post_training.task_curation.datasets.openresearcher.contract import (
    OPENRESEARCHER_STATE,
    openresearcher_requirement,
    openresearcher_tools,
)
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_canonical_prebuilt
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

SOURCE_ID = "OpenResearcher:OpenResearcher-Dataset"
UPSTREAM_URL = (
    "https://huggingface.co/datasets/OpenResearcher/OpenResearcher-Dataset/tree/"
    "1edca18c5d7c9c105762da4f3c5c2b83855b3c6e"
)
COHORT = PrebuiltCohort(
    name="openresearcher-train-retained",
    version="2026.11.13.1",
    repo="open-athena/openresearcher-openresearcher-dataset-8d7d09e1-retained-20261121-bootstrap-v1",
    revision="8d5a48bf4994f861c903cc90f34e1530c25ea052",
    expected_rows=283,
)
DAYTONA_COUNT_BASIS = (
    "Complete 283-TaskSpec census from "
    "open-athena/openresearcher-openresearcher-dataset-8d7d09e1-retained-20261121-bootstrap-v1"
    "@8d5a48bf4994f861c903cc90f34e1530c25ea052; native Harbor task.toml or published runtime allocations; "
    "actor only on Daytona, grader roles separate; no provider calls; "
    "s3://marin-us-east-02a/marin/rl-data/atlas/consumer/20261121/openresearcher-bootstrap-v2/"
    "retained-census/8d7d09e17e8f7692ed07/population"
)
NOTES = (
    "remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight "
    "and quality evidence apply through this subset lineage: "
    "s3://marin-us-east-02a/marin/rl-data/atlas/consumer/20261121/openresearcher-bootstrap-v2/publications/"
    "8d7d09e17e8f7692ed07/result.json. Consumer advisory: CONSUMER_POPULATION_MISMATCH"
)


def retrieval_task(document: str) -> TaskSpec:
    """Read one published row and require the pinned retrieval requirement and tools."""
    task = TaskSpec.model_validate_json(document)
    requirement = task.environment_requirements.tool_providers.get("retrieval")
    if requirement is None:
        raise ValueError(f"{task.id}: the retained research task declares no retrieval provider")
    if requirement != openresearcher_requirement(OPENRESEARCHER_STATE):
        raise ValueError(f"{task.id}: the retrieval provider differs from the pinned machine-tool contract")
    if task.interaction_tools != openresearcher_tools(OPENRESEARCHER_STATE):
        raise ValueError(f"{task.id}: the advertised tools differ from the pinned retrieval contract")
    return task


def source() -> RlDataSource[PrebuiltCohort]:
    info = SourceInfo(
        origin=SourceOrigin.OPENRESEARCHER,
        upstream_dataset="OpenResearcher-Dataset",
        upstream_name="OpenResearcher TRAIN",
        build_path="Grounded offline research intake",
        data_restriction=DataRestriction.OPEN,
        upstream_url=UPSTREAM_URL,
        family="offline-search",
        tags=("license:mit", "corpus-license:odc-by"),
        task_format=TaskFormat.TASKCOMPENDIUM,
        daytona_snapshot_count=1,
        daytona_execution_failures=0,
        daytona_count_basis=DAYTONA_COUNT_BASIS,
        oversight=OversightEvidence(
            level=OversightLevel.SAMPLE,
            verification=(
                "Evidence-derived from the current-pin SAMPLE content Result receipt; "
                "identical to the Atlas main-table Quality."
            ),
            receipt_uri=(
                "s3://marin-us-east-08a/marin/rl-data/atlas/consumer/20261121/"
                "openresearcher-bootstrap-sample-v1/reviews/73ddf54435d44f08162d/attempts/"
                "f232da7d6f13416bba7bbce201389ded"
            ),
        ),
        notes=NOTES,
    )
    return RlDataSource(
        info=info,
        config=COHORT,
        pipeline=partial(import_canonical_prebuilt, read_task=retrieval_task),
    )


def sources() -> list[RlDataSource[PrebuiltCohort]]:
    return [source()]
