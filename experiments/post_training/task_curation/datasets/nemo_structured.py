# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The NeMo structured-outputs TRAIN split published as canonical task specs.

The native TRAIN9437 population converted 9,213 TaskSpecs with the original prompts and
private schema; the cohort is published once and imported here rather than re-converted."""

from dataclasses import replace

from finestore.rl.curation import DatasetRelease
from finestore.rl.status_taxonomy import DataRestriction

from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_canonical_prebuilt
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

COHORT = PrebuiltCohort(
    name="nemo-structured-native-train",
    version="nemo-structured-native-v1-69cff24ff07ee317",
    repo="open-athena/nemo-structured-outputs-train-20261124-b-v1",
    revision="5ded632a368b9a7665f08f94348f46346789e7d7",
    expected_rows=9213,
)


def source() -> RlDataSource[PrebuiltCohort]:
    info = SourceInfo(
        origin=SourceOrigin.NEMOTRON,
        upstream_dataset="Nemotron-RL-instruction_following-structured_outputs",
        upstream_name="NeMo structured outputs",
        build_path="Pinned NeMo native structured-output verifier with unchanged private schema",
        family="instruction_following",
        data_restriction=DataRestriction.OPEN,
        tags=(),
        task_format=TaskFormat.TASKCOMPENDIUM,
        upstream_url=(
            "https://huggingface.co/datasets/nvidia/Nemotron-RL-instruction_following-structured_outputs/tree"
            "/4ed3d0e404c03dd47453217ce498c3511aa90a44"
        ),
        current_release=DatasetRelease(
            repo="open-athena/nemo-structured-outputs-train-20261124-b-v1",
            revision="5ded632a368b9a7665f08f94348f46346789e7d7",
            url=(
                "https://huggingface.co/datasets/open-athena/nemo-structured-outputs-train-20261124-b-v1/tree"
                "/5ded632a368b9a7665f08f94348f46346789e7d7"
            ),
        ),
        daytona_snapshot_count=0,
        daytona_execution_failures=0,
        daytona_count_basis=(
            "Complete 9213-TaskSpec census from "
            "open-athena/nemo-structured-outputs-train-20261124-b-v1@5ded632a368b9a7665f08f94348f46346789e7d7; "
            "native Harbor task.toml or published runtime allocations; actor only on Daytona, grader roles "
            "separate; no provider calls; "
            "s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/nemo-gym-remaining/2026.11.24.1"
            "/structured-private-publication-census-v1/census/population"
        ),
        notes=(
            "The native TRAIN9437 population converts9213 TaskSpecs and records224 native schema failures "
            "outside selection; validation512 is archived and not selected. Original prompts/private "
            "schema/source native verifier are unchanged. No per-task original answer exists; no generated "
            "oracle or empty liveness is required under the maintained no-oracle static-retention policy. "
            "Final-pin static retention preserves all9213. SAMPLE99reviewed/100attempted,12issues/1unavailable "
            "(within5% tolerance); every quality finding stays recorded. Six measured cross-source partial "
            "overlaps are below95% containment in both directions and stay directional advisory notes; no "
            "display fold or source task removal. Actor has no environment; separate native script grader "
            "declares its pinned build context; snapshot-census grader unresolved-build notes are retained, not "
            "relabelled as live execution support."
        ),
    )
    return RlDataSource(
        info=replace(info, dataset=COHORT.dataset),
        config=COHORT,
        pipeline=import_canonical_prebuilt,
    )
