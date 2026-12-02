# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Nemotron prepared-image releases admitted from their native qualification pins.

Each entry pins the immutable revision a qualification campaign published, admitting
the canonical TaskSpec cohort through ``import_taskcompendium_prebuilt`` without
lowering its tasks again. The declarations, pins and qualification notes are carried
from the audit branch, which owns their qualification.
"""

from finestore.rl.curation import DatasetRelease
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_taskcompendium_prebuilt
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat


def _knowledge_mcqa_release() -> RlDataSource[PrebuiltCohort]:
    """The Nemotron-RL-knowledge-mcqa release over its qualified private pin."""
    config = PrebuiltCohort(
        intended_use=IntendedUse.TRAIN,
        name="nemotron-knowledge-mcqa-prepared-native",
        version="2026.11.13.1",
        repo="open-athena/nemotron-knowledge-mcqa-prepared-images-20261125-b-v1",
        revision="e9e0c3b8b273a0d6f7121a2b22220d02a5a836a4",
        expected_rows=612282,
    )
    return RlDataSource(
        pipeline=import_taskcompendium_prebuilt,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.NEMOTRON,
            upstream_dataset="Nemotron-RL-knowledge-mcqa",
            upstream_name="Nemotron-RL-knowledge-mcqa",
            upstream_url="https://huggingface.co/datasets/nvidia/Nemotron-RL-knowledge-mcqa",
            build_path="native-knowledge-mcqa-prepared-20261125",
            current_release=DatasetRelease(
                repo="open-athena/nemotron-knowledge-mcqa-prepared-images-20261125-b-v1",
                revision="e9e0c3b8b273a0d6f7121a2b22220d02a5a836a4",
                url="https://huggingface.co/datasets/open-athena/nemotron-knowledge-mcqa-prepared-images-20261125-b-v1/tree/e9e0c3b8b273a0d6f7121a2b22220d02a5a836a4",
            ),
            family="multiple-choice",
            tags=(
                "mcqa",
                "knowledge",
                "native-grader",
            ),
            task_format=TaskFormat.TASKCOMPENDIUM,
            notes="TRAIN native knowledge MCQA with original private expected answers and source scorer. This prepared-image population preserves source prompts, resources, private grader logic and budgets; inverse restores the original TaskSpecs. Six archived live grader checks remain scoped to the original private revision, with no new physical execution or oracle claim. Exact current-pin static retention is policy-bound. Historical 4,567 native holds, 24 earlier duplicates and 147 lexical removals remain archived and uncounted. Fresh seed-zero V4 SAMPLE reviewed 100/100, found 21 issues, and has 0 unavailable; Result some_issues. Known weaknesses include incorrect answer keys, ambiguous multiple-choice questions and underspecified numerical premises; all individual findings remain verbatim. Evidence: s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/nemo-gym-remaining/2026.11.24.1/knowledge-mcqa-prepared-final-pin-v4-review-v2/result.json and s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/nemo-gym-remaining/2026.11.24.1/knowledge-mcqa-prepared-admission-evidence-v1/result.json. Content quality does not reject this source.",
        ),
    )


def _workplace_release() -> RlDataSource[PrebuiltCohort]:
    """The Nemotron Workplace Assistant release over its qualified private pin."""
    config = PrebuiltCohort(
        intended_use=IntendedUse.TRAIN,
        name="nemotron-workplace-prepared-native",
        version="2026.11.13.1",
        repo="open-athena/nemotron-workplace-prepared-images-20261125-b-v1",
        revision="9c2dd9bac71f0c37dc4a5dd0525c4280636b44cd",
        expected_rows=1064,
    )
    return RlDataSource(
        pipeline=import_taskcompendium_prebuilt,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.NVIDIA,
            upstream_dataset="Nemotron-RL-agent-workplace_assistant",
            upstream_name="Nemotron Workplace Assistant",
            upstream_url="https://huggingface.co/datasets/nvidia/Nemotron-RL-agent-workplace_assistant",
            build_path="Native prepared-image conversion",
            current_release=DatasetRelease(
                repo="open-athena/nemotron-workplace-prepared-images-20261125-b-v1",
                revision="9c2dd9bac71f0c37dc4a5dd0525c4280636b44cd",
                url="https://huggingface.co/datasets/open-athena/nemotron-workplace-prepared-images-20261125-b-v1/tree/9c2dd9bac71f0c37dc4a5dd0525c4280636b44cd",
            ),
            family="tool-use",
            tags=(
                "agentic",
                "tool-use",
                "native-workplace",
            ),
            task_format=TaskFormat.TASKCOMPENDIUM,
            notes="TRAIN native Workplace tool calls, source six-step protocol and separate private grader. All 1,064 retained rows have original native-action oracle=1/empty-actor=0 controls with exact historical owned-ID absence; the source held 177 NoP-positive rows and 14 technical rows remain uncounted. Prepared-image version binds the unchanged declared Docker context to an internal digest; each inverse restores original TaskSpec bytes and preserves private grader, resources and budgets. The explicit native qualification is s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/nemotron-workplace/2026.11.23.1/prepared-final-pin-neighbors-native-binding-v1/native-physical-image-binding.json; it preserves original physical hashes and claims neither new physical Trials nor Harbor receipts nor environment-layer byte identity. Native tool consumer checked every current TaskSpec at e4e00aaa24c46ddc9f63db11e06e55655df73e2c, zero failures. Fresh exact-pin seed-zero SAMPLE: good, 100 reviewed, 6 issues, 0 unavailable; all findings retained. Snapshot/image census and all source deadlines remain as declared.",
        ),
    )


def sources() -> list[RlDataSource[PrebuiltCohort]]:
    return [
        _knowledge_mcqa_release(),
        _workplace_release(),
    ]
