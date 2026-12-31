# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The prepared NeMo knowledge-MCQA TRAIN population, published as canonical task specs.

The prepared-image population preserves the source prompts, resources, private grader logic
and budgets; the cohort is imported at its published pin rather than re-converted."""

from dataclasses import replace

from finestore.rl.curation import DatasetRelease, IndependentQC, OracleValidation, OversightEvidence
from finestore.rl.status_taxonomy import DataRestriction

from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_canonical_prebuilt
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

COHORT = PrebuiltCohort(
    name="nemotron-knowledge-mcqa-prepared-native",
    version="2026.11.13.1",
    repo="open-athena/nemotron-knowledge-mcqa-prepared-images-20261125-b-v1",
    revision="e9e0c3b8b273a0d6f7121a2b22220d02a5a836a4",
    expected_rows=612282,
)


def source() -> RlDataSource[PrebuiltCohort]:
    info = SourceInfo(
        origin=SourceOrigin.NEMOTRON,
        upstream_dataset="Nemotron-RL-knowledge-mcqa",
        upstream_name="Nemotron-RL-knowledge-mcqa",
        build_path="native-knowledge-mcqa-prepared-20261125",
        family="multiple-choice",
        data_restriction=DataRestriction.OPEN,
        tags=("mcqa", "knowledge", "native-grader"),
        task_format=TaskFormat.TASKCOMPENDIUM,
        upstream_url="https://huggingface.co/datasets/nvidia/Nemotron-RL-knowledge-mcqa",
        current_release=DatasetRelease(
            repo="open-athena/nemotron-knowledge-mcqa-prepared-images-20261125-b-v1",
            revision="e9e0c3b8b273a0d6f7121a2b22220d02a5a836a4",
            url=(
                "https://huggingface.co/datasets/open-athena/nemotron-knowledge-mcqa-prepared-images-20261125-b-v1"
                "/tree/e9e0c3b8b273a0d6f7121a2b22220d02a5a836a4"
            ),
        ),
        daytona_snapshot_count=0,
        daytona_execution_failures=0,
        daytona_count_basis=(
            "Complete 612282-TaskSpec census from "
            "open-athena"
            "/nemotron-knowledge-mcqa-prepared-images-20261125-b-v1@e9e0c3b8b273a0d6f7121a2b22220d02a5a836a4; "
            "native Harbor task.toml or published runtime allocations; actor only on Daytona, grader roles "
            "separate; no provider calls; "
            "s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/nemo-gym-remaining/2026.11.24.1"
            "/knowledge-mcqa-prepared-image-publication-census-v1/census/population"
        ),
        oracle_validation=OracleValidation.SKIPPED,
        oversight=OversightEvidence(
            level="sample",
            verification=(
                "Evidence-derived from the current-pin SAMPLE content Result receipt; identical to the Atlas "
                "main-table Quality."
            ),
            receipt_uri=(
                "s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/nemo-gym-remaining/2026.11.24.1"
                "/knowledge-mcqa-prepared-final-pin-v4-review-v2/sample-v4/reviews/8a72d38d92cb01592f0c/attempts"
                "/1f570efdf1ab43658215bbe0a54982b2"
            ),
        ),
        independent_qc=IndependentQC(
            verdict="some_issues",
            method=(
                "SAMPLE content panel: seed 0, 100 selected / 612282 current tasks; pinned GLM-5.3 v3; execution "
                "qualification pending"
            ),
            reviewed=100,
            evidence_url=(
                "s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/nemo-gym-remaining/2026.11.24.1"
                "/knowledge-mcqa-prepared-final-pin-v4-review-v2/sample-v4/reviews/8a72d38d92cb01592f0c/attempts"
                "/1f570efdf1ab43658215bbe0a54982b2"
            ),
            panel_currency="current-pin",
        ),
        notes=(
            "TRAIN native knowledge MCQA with original private expected answers and source scorer. This "
            "prepared-image population preserves source prompts, resources, private grader logic and budgets; "
            "inverse restores the original TaskSpecs. Six archived live grader checks remain scoped to the "
            "original private revision, with no new physical execution or oracle claim. Exact current-pin static "
            "retention is policy-bound. Historical 4,567 native holds, 24 earlier duplicates and 147 lexical "
            "removals remain archived and uncounted. Fresh seed-zero V4 SAMPLE reviewed 100/100, found 21 "
            "issues, and has 0 unavailable; Result some_issues. Known weaknesses include incorrect answer keys, "
            "ambiguous multiple-choice questions and underspecified numerical premises; all individual findings "
            "remain verbatim. Evidence: "
            "s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/nemo-gym-remaining/2026.11.24.1"
            "/knowledge-mcqa-prepared-final-pin-v4-review-v2/result.json and "
            "s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/nemo-gym-remaining/2026.11.24.1"
            "/knowledge-mcqa-prepared-admission-evidence-v1/result.json. Content quality does not reject this "
            "source."
        ),
    )
    return RlDataSource(
        info=replace(info, dataset=COHORT.dataset),
        config=COHORT,
        pipeline=import_canonical_prebuilt,
    )
