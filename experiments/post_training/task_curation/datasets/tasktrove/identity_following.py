# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""TaskTrove identity-following tasks, repaired to Marin's true identity."""

# Build provenance: the unmerged atlas-env-audit branch at 71f91c2cd0 carries the repair that built
# this release: that branch's datasets/tasktrove/identity_following.py
# (repair_row_data/convert_repaired_identity), identity_following_gates.py, and
# ingest_stages/configs/tasktrove-identity-following-v4-repaired-taskspec-repair.json.

from finestore.rl.curation import DatasetRelease, OracleValidation
from finestore.rl.status_taxonomy import DataRestriction

from experiments.post_training.task_curation.datasets.tasktrove.archives import TASKTROVE_REPO, TASKTROVE_REVISION
from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_prebuilt
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

CONFIG = "laion__nemotron-gym-identity-following-v4"
IMPORTER_REVISION = "identity-repair-20261123-v2"
REPAIRED_RELEASE_REPO = "open-athena/tasktrove-identity-following-repaired-20261123"
REPAIRED_RELEASE_REVISION = "94967dd29123f9d1274a660491b6612fbd6ebd40"
REPAIRED_TASK_COUNT = 21_660


def sources() -> list[RlDataSource[PrebuiltCohort]]:
    return [
        RlDataSource(
            pipeline=import_prebuilt,
            config=PrebuiltCohort(
                name="tasktrove-identity-following",
                version=IMPORTER_REVISION,
                repo=REPAIRED_RELEASE_REPO,
                revision=REPAIRED_RELEASE_REVISION,
                expected_rows=REPAIRED_TASK_COUNT,
            ),
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.TASKTROVE,
                upstream_dataset=CONFIG,
                upstream_name=CONFIG,
                variant="repaired-20261123",
                build_path="TaskTrove identity repair",
                upstream_url=f"https://huggingface.co/datasets/{TASKTROVE_REPO}/tree/{TASKTROVE_REVISION}",
                family="llm-judge-freeform",
                tags=("judge", "rubric", "no-reference", "identity", "repair-release", "converted"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                current_release=DatasetRelease(
                    repo=REPAIRED_RELEASE_REPO,
                    revision=REPAIRED_RELEASE_REVISION,
                    url=f"https://huggingface.co/datasets/{REPAIRED_RELEASE_REPO}/tree/{REPAIRED_RELEASE_REVISION}",
                ),
                oracle_validation=OracleValidation.VERIFIER_EXECUTED,
                notes=(
                    "Repaired full population of TaskTrove:laion__nemotron-gym-identity-following-v4 "
                    "(21,660 tasks): replaces the false NVIDIA persona with Marin's Stanford/Open Athena "
                    "attribution in prompts, rubrics, verifier principles, and archived judge configs."
                ),
            ),
        )
    ]
