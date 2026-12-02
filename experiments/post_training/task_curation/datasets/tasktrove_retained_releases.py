# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""TaskTrove QA retention releases admitted from their published pins.

Each entry pins the immutable retention release a qualification campaign published,
admitted through ``import_retained`` against its recorded tasks.parquet sha256 and
frozen row count. The declarations, pins and qualification notes are carried from
the audit branch, which owns their qualification.
"""

from finestore.rl.curation import DatasetRelease
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.retained_release import RetainedCohort, import_retained
from experiments.post_training.task_curation.source import (
    RlDataSource,
    SourceInfo,
    SourceOrigin,
    SourceReference,
    TaskFormat,
)


def _knowledge_openqa_release() -> RlDataSource[RetainedCohort]:
    """The knowledge-openqa retention release over its published pin."""
    config = RetainedCohort(
        name="knowledge-openqa-qa-retained",
        version="2026.11.13.1",
        release=DatasetRelease(
            repo="open-athena/campaign-release-tasktrove-knowledge-openqa-qa-2b5961f4-retained-20261116-v1",
            revision="9d3fbb17806c98a9d6c4299807ab586f3620cad9",
            url="https://huggingface.co/datasets/open-athena/campaign-release-tasktrove-knowledge-openqa-qa-2b5961f4-retained-20261116-v1/tree/9d3fbb17806c98a9d6c4299807ab586f3620cad9",
        ),
        original_dataset=SourceReference(
            "open-athena/tasktrove-knowledge-openqa-taskcompendium-20261112",
            "f8f83ffcc9779f8314f381a095de2d29525e48dc",
            "https://huggingface.co/datasets/open-athena/tasktrove-knowledge-openqa-taskcompendium-20261112/tree/f8f83ffcc9779f8314f381a095de2d29525e48dc",
        ),
        expected_rows=122314,
        tasks_parquet_sha256="f84abfc814f125617c26d88324f59accfa6da23c12d3751bf3ea9d78c3ea7f3c",
        intended_use=IntendedUse.TRAIN,
        evidence_url="s3://marin-us-east-02a/marin/rl-data/atlas/private-retention/2026.11.16.1/2b5961f4fdc08f3d4218/result.json",
    )
    return RlDataSource(
        pipeline=import_retained,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.TASKTROVE,
            upstream_dataset="tasktrove-knowledge-openqa-qa",
            upstream_name="knowledge-openqa",
            upstream_url="https://huggingface.co/datasets/open-thoughts/TaskTrove/tree/02923004846e4e73862c20962f823a6d05100e7a",
            build_path="Campaign Release",
            current_release=DatasetRelease(
                repo="open-athena/campaign-release-tasktrove-knowledge-openqa-qa-2b5961f4-retained-20261116-v1",
                revision="9d3fbb17806c98a9d6c4299807ab586f3620cad9",
                url="https://huggingface.co/datasets/open-athena/campaign-release-tasktrove-knowledge-openqa-qa-2b5961f4-retained-20261116-v1/tree/9d3fbb17806c98a9d6c4299807ab586f3620cad9",
            ),
            family="qa-short-answer",
            tags=(
                "rlvr",
                "single-turn",
                "campaign-release",
                "converted",
            ),
            task_format=TaskFormat.TASKCOMPENDIUM,
            notes="remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/private-retention/2026.11.16.1/2b5961f4fdc08f3d4218/result.json. Exact gate then reference-based judge. No endpoint is hard-coded in any task spec; the MEDIUM JUDGE_TIERS definition pins model and completion settings. Private release; conversation-only tasks import canonical task specs. The pinned cohort revision was downloaded back and every task hash re-validated.",
        ),
    )


def _math_gym_release() -> RlDataSource[RetainedCohort]:
    """The math_gym retention release over its published pin."""
    config = RetainedCohort(
        name="math_gym-qa-retained",
        version="2026.11.13.1",
        release=DatasetRelease(
            repo="open-athena/campaign-release-tasktrove-math-gym-qa-03ef831a-retained-2026.11.16.1-mathgym",
            revision="2ec57f36b9ca674c30ec7a5fa514bebf242cc97d",
            url="https://huggingface.co/datasets/open-athena/campaign-release-tasktrove-math-gym-qa-03ef831a-retained-2026.11.16.1-mathgym/tree/2ec57f36b9ca674c30ec7a5fa514bebf242cc97d",
        ),
        original_dataset=SourceReference(
            "open-athena/tasktrove-math_gym-taskcompendium-20261112",
            "8b9af73ebed3b62f5a73dacf6c238cf2d82391ef",
            "https://huggingface.co/datasets/open-athena/tasktrove-math_gym-taskcompendium-20261112/tree/8b9af73ebed3b62f5a73dacf6c238cf2d82391ef",
        ),
        expected_rows=3922,
        tasks_parquet_sha256="f821efee87a426a2927b5e22c42a40cf1b7e3ab6051355650de734e488324cf9",
        intended_use=IntendedUse.TRAIN,
        evidence_url="s3://marin-us-east-02a/marin/rl-data/atlas/private-retention/2026.11.16.1-mathgym/03ef831ab6bc99825711/result.json",
    )
    return RlDataSource(
        pipeline=import_retained,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.TASKTROVE,
            upstream_dataset="tasktrove-math_gym-qa",
            upstream_name="math_gym",
            upstream_url="https://huggingface.co/datasets/open-thoughts/TaskTrove/tree/02923004846e4e73862c20962f823a6d05100e7a",
            build_path="Campaign Release",
            current_release=DatasetRelease(
                repo="open-athena/campaign-release-tasktrove-math-gym-qa-03ef831a-retained-2026.11.16.1-mathgym",
                revision="2ec57f36b9ca674c30ec7a5fa514bebf242cc97d",
                url="https://huggingface.co/datasets/open-athena/campaign-release-tasktrove-math-gym-qa-03ef831a-retained-2026.11.16.1-mathgym/tree/2ec57f36b9ca674c30ec7a5fa514bebf242cc97d",
            ),
            family="math-answer",
            tags=(
                "rlvr",
                "single-turn",
                "campaign-release",
                "converted",
            ),
            task_format=TaskFormat.TASKCOMPENDIUM,
            notes="remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/private-retention/2026.11.16.1-mathgym/03ef831ab6bc99825711/result.json. Strict trailing boxed compare with no oracle. 155 rows whose typed references the production math-verify parser rejects are excluded at admission. Private release; conversation-only tasks import canonical task specs. The pinned cohort revision was downloaded back and every task hash re-validated. Content-quality finding 2026-11-18 (SAMPLE receipt fb053f6439\u2026, pinned GLM-5.3 v3, seed-0 panel at the r23 pin): 91 of 3,941 current-population rows (2.3%) carry LaTeX-wrapped expected-answer strings (\\(\\displaystyle \u2026\\)) in grader parameters.expected with math_type=scalar, which the scalar comparison path cannot parse; the SAMPLE review flags 1 of its 8 issues naming that symptom (tasktrove-math_gym-bb15c01fe058e37e\u2026). Grader and scorer stay unchanged (faithful environment). A private remediated version normalizing ONLY those expected-answer strings remains available as data repair if ruled material; it would need its own SAMPLE QA and admission, and this original stays as is.",
        ),
    )


def _math_openreasoning_release() -> RlDataSource[RetainedCohort]:
    """The math_openreasoning retention release over its published pin."""
    config = RetainedCohort(
        name="TaskTrove:tasktrove-math_openreasoning-qa-retained",
        version="2026.11.13.1",
        release=DatasetRelease(
            repo="open-athena/campaign-release-tasktrove-math-openr-bf21914e-retained-e056b6e13b7e8811abdae244dd7b42f595a2eed2",
            revision="0f57351d352f1aa7a7dfe3411108ff13f3dcef12",
            url="https://huggingface.co/datasets/open-athena/campaign-release-tasktrove-math-openr-bf21914e-retained-e056b6e13b7e8811abdae244dd7b42f595a2eed2/tree/0f57351d352f1aa7a7dfe3411108ff13f3dcef12",
        ),
        original_dataset=SourceReference(
            "open-athena/tasktrove-math_openreasoning-taskcompendium-20261112",
            "af81284226c98852a60e0946ec084867e22875e1",
            "https://huggingface.co/datasets/open-athena/tasktrove-math_openreasoning-taskcompendium-20261112/tree/af81284226c98852a60e0946ec084867e22875e1",
        ),
        expected_rows=42606,
        tasks_parquet_sha256="aedd3e3436ae8192b800fd00976f9c4986b5d4384977f9ab47be61d5de7a3d6e",
        intended_use=IntendedUse.TRAIN,
        evidence_url="s3://marin-us-east-02a/marin/rl-data/atlas/ingest/f3f47601bd6e6369cb4b37669aa083e4b9e8cc5c5b4dca1b1a4c79315066c2f0/e056b6e13b7e8811abdae244dd7b42f595a2eed2/atlas-ingest/faddd3e641170c06576bc0b261efda9ebd6728e8bc5c862798560d7f438e27ee/declare/2026.11.29.2121/attempts/c4808ee8593548e29d331580e628868a/publication/bf21914ea9425c3754f8/result.json",
    )
    return RlDataSource(
        pipeline=import_retained,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.TASKTROVE,
            upstream_dataset="tasktrove-math_openreasoning-qa",
            upstream_name="math_openreasoning",
            upstream_url="https://huggingface.co/datasets/open-athena/tasktrove-math_openreasoning-taskcompendium-20261112/tree/af81284226c98852a60e0946ec084867e22875e1",
            build_path="Campaign Release",
            current_release=DatasetRelease(
                repo="open-athena/campaign-release-tasktrove-math-openr-bf21914e-retained-e056b6e13b7e8811abdae244dd7b42f595a2eed2",
                revision="0f57351d352f1aa7a7dfe3411108ff13f3dcef12",
                url="https://huggingface.co/datasets/open-athena/campaign-release-tasktrove-math-openr-bf21914e-retained-e056b6e13b7e8811abdae244dd7b42f595a2eed2/tree/0f57351d352f1aa7a7dfe3411108ff13f3dcef12",
            ),
            family="math-answer",
            tags=(
                "rlvr",
                "single-turn",
                "campaign-release",
                "converted",
            ),
            task_format=TaskFormat.TASKCOMPENDIUM,
            notes="remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/ingest/f3f47601bd6e6369cb4b37669aa083e4b9e8cc5c5b4dca1b1a4c79315066c2f0/e056b6e13b7e8811abdae244dd7b42f595a2eed2/atlas-ingest/faddd3e641170c06576bc0b261efda9ebd6728e8bc5c862798560d7f438e27ee/declare/2026.11.29.2121/attempts/c4808ee8593548e29d331580e628868a/publication/bf21914ea9425c3754f8/result.json. Open-reasoning problems with a rigorous scalar/interval/set/tuple/equation verifier and oracle. 15 rows whose typed references the production math-verify parser rejects are excluded at admission. QA (RL Data Atlas): blinded review flagged 2 sampled rows as underdetermined; both were compared against the raw archive and the converted statements match the upstream instructions verbatim, so the defects are in the source data, not the conversion. 2 of the 20-case blinded panel; exactly the inclusive 10% boundary. Private release; conversation-only tasks import canonical task specs. The pinned cohort revision was downloaded back and every task hash re-validated.",
        ),
    )


def _math_oracle_release() -> RlDataSource[RetainedCohort]:
    """The math_oracle retention release over its published pin."""
    config = RetainedCohort(
        name="TaskTrove:tasktrove-math_oracle-qa-retained",
        version="2026.11.13.1",
        release=DatasetRelease(
            repo="open-athena/campaign-release-tasktrove-math-oracl-940292d1-retained-900b84301d66d8cd2592d4ceab02958d9991a0e7",
            revision="179e79fa55064cb92da56c1c0e1bf1220add141e",
            url="https://huggingface.co/datasets/open-athena/campaign-release-tasktrove-math-oracl-940292d1-retained-900b84301d66d8cd2592d4ceab02958d9991a0e7/tree/179e79fa55064cb92da56c1c0e1bf1220add141e",
        ),
        original_dataset=SourceReference(
            "open-athena/tasktrove-math_oracle-taskcompendium-20261112",
            "1ac3735fcbd85bb059053b37d1c5891622e4fc5a",
            "https://huggingface.co/datasets/open-athena/tasktrove-math_oracle-taskcompendium-20261112/tree/1ac3735fcbd85bb059053b37d1c5891622e4fc5a",
        ),
        expected_rows=57403,
        tasks_parquet_sha256="cd68d6a842fbeb4914df844513e3db4997aec29a36f9e8376930cd00ebe2a7d4",
        intended_use=IntendedUse.TRAIN,
        evidence_url="s3://marin-us-east-02a/marin/rl-data/atlas/ingest/97f823637467f84d2e1176b5cd13951169edd94c9a80f428aabf170bb2737064/900b84301d66d8cd2592d4ceab02958d9991a0e7/atlas-ingest/5fe110e765738f39ae6f2f149bc37addc1ff50c33180dd3bc8474742fec06c41/declare/2026.11.30.0120/attempts/ccdd85d8247b4331a740f496e3110012/publication/940292d1b2df69913683/result.json",
    )
    return RlDataSource(
        pipeline=import_retained,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.TASKTROVE,
            upstream_dataset="tasktrove-math_oracle-qa",
            upstream_name="math_oracle",
            upstream_url="https://huggingface.co/datasets/open-athena/tasktrove-math_oracle-taskcompendium-20261112/tree/1ac3735fcbd85bb059053b37d1c5891622e4fc5a",
            build_path="Campaign Release",
            current_release=DatasetRelease(
                repo="open-athena/campaign-release-tasktrove-math-oracl-940292d1-retained-900b84301d66d8cd2592d4ceab02958d9991a0e7",
                revision="179e79fa55064cb92da56c1c0e1bf1220add141e",
                url="https://huggingface.co/datasets/open-athena/campaign-release-tasktrove-math-oracl-940292d1-retained-900b84301d66d8cd2592d4ceab02958d9991a0e7/tree/179e79fa55064cb92da56c1c0e1bf1220add141e",
            ),
            family="math-answer",
            tags=(
                "rlvr",
                "single-turn",
                "campaign-release",
                "converted",
            ),
            task_format=TaskFormat.TASKCOMPENDIUM,
            notes="remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/ingest/97f823637467f84d2e1176b5cd13951169edd94c9a80f428aabf170bb2737064/900b84301d66d8cd2592d4ceab02958d9991a0e7/atlas-ingest/5fe110e765738f39ae6f2f149bc37addc1ff50c33180dd3bc8474742fec06c41/declare/2026.11.30.0120/attempts/ccdd85d8247b4331a740f496e3110012/publication/940292d1b2df69913683/result.json. 5,000-scale scalar sympy compare with hidden gold references. 353 rows whose typed references the production math-verify parser rejects are excluded at admission. Private release; conversation-only tasks import canonical task specs. The pinned cohort revision was downloaded back and every task hash re-validated.",
        ),
    )


def _math_prism_release() -> RlDataSource[RetainedCohort]:
    """The math_prism retention release over its published pin."""
    config = RetainedCohort(
        name="TaskTrove:tasktrove-math_prism-qa-retained",
        version="2026.11.13.1",
        release=DatasetRelease(
            repo="open-athena/campaign-release-tasktrove-math-prism-fa5e766d-retained-32da9ce43a5598faf47d9f82b5a455a9392667f0",
            revision="ca925d3d1178bb5ba97f90bed6f759e7f7a9ef5f",
            url="https://huggingface.co/datasets/open-athena/campaign-release-tasktrove-math-prism-fa5e766d-retained-32da9ce43a5598faf47d9f82b5a455a9392667f0/tree/ca925d3d1178bb5ba97f90bed6f759e7f7a9ef5f",
        ),
        original_dataset=SourceReference(
            "open-athena/tasktrove-math_prism-taskcompendium-20261112",
            "ddb6f6cc8dbb09638d496739ab204b3ba5c6c37e",
            "https://huggingface.co/datasets/open-athena/tasktrove-math_prism-taskcompendium-20261112/tree/ddb6f6cc8dbb09638d496739ab204b3ba5c6c37e",
        ),
        expected_rows=2220,
        tasks_parquet_sha256="32114ed99c47eea1a76cbb0b1ad885dc0a18efdbc5a4062200e4f56600908d58",
        intended_use=IntendedUse.TRAIN,
        evidence_url="s3://marin-us-east-02a/marin/rl-data/atlas/ingest/b6918c9799c06b1e64b223499b5d4389b81fbff5c3ab2503bfaf4203fc2fbe01/32da9ce43a5598faf47d9f82b5a455a9392667f0/atlas-ingest/2eae39924e9f5c7166d0258a22b2e1db6a1c4f66c1cb2ae539b35b7028cbd568/declare/2026.11.30.0400/attempts/4a454e3e054a41dbb6be431a276715c2/publication/fa5e766dc31f2cbc4d54/result.json",
    )
    return RlDataSource(
        pipeline=import_retained,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.TASKTROVE,
            upstream_dataset="tasktrove-math_prism-qa",
            upstream_name="math_prism",
            upstream_url="https://huggingface.co/datasets/open-athena/tasktrove-math_prism-taskcompendium-20261112/tree/ddb6f6cc8dbb09638d496739ab204b3ba5c6c37e",
            build_path="Campaign Release",
            current_release=DatasetRelease(
                repo="open-athena/campaign-release-tasktrove-math-prism-fa5e766d-retained-32da9ce43a5598faf47d9f82b5a455a9392667f0",
                revision="ca925d3d1178bb5ba97f90bed6f759e7f7a9ef5f",
                url="https://huggingface.co/datasets/open-athena/campaign-release-tasktrove-math-prism-fa5e766d-retained-32da9ce43a5598faf47d9f82b5a455a9392667f0/tree/ca925d3d1178bb5ba97f90bed6f759e7f7a9ef5f",
            ),
            family="math-answer",
            tags=(
                "rlvr",
                "single-turn",
                "campaign-release",
                "converted",
            ),
            task_format=TaskFormat.TASKCOMPENDIUM,
            notes="remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/ingest/b6918c9799c06b1e64b223499b5d4389b81fbff5c3ab2503bfaf4203fc2fbe01/32da9ce43a5598faf47d9f82b5a455a9392667f0/atlas-ingest/2eae39924e9f5c7166d0258a22b2e1db6a1c4f66c1cb2ae539b35b7028cbd568/declare/2026.11.30.0400/attempts/4a454e3e054a41dbb6be431a276715c2/publication/fa5e766dc31f2cbc4d54/result.json. Symbolic exact compare with hidden gold references. Final v2 content QC reports 286 issues among 2,213 conclusive reviews (12.9236%, SOME_ISSUES); seven valid uncertain observations and one unreviewed task are excluded from that denominator. tasktrove-math_prism-2c73de38c5427048ffb943add4fee2759b8f63f8fb172c4a39f28ee94e97e0c0: QC unreviewed: review exceeded 16,384 tokens. All 2,221 tasks remain in the private release. The 2,220 valid primary reviews are preserved byte for byte. Content coverage remains incomplete. The pinned cohort revision was downloaded back and every task hash re-validated.",
        ),
    )


def _puzzles_release() -> RlDataSource[RetainedCohort]:
    """The tasktrove-puzzles-qa retention release over its published pin."""
    config = RetainedCohort(
        name="tasktrove-puzzles-qa-retained",
        version="2026.11.13.1",
        release=DatasetRelease(
            repo="open-athena/tasktrove-tasktrove-puzzles-qa-ab46b3ff-retained-20261116-v1",
            revision="4b557369b6c2db6b0dd00b56c13c8e43ea2fefdb",
            url="https://huggingface.co/datasets/open-athena/tasktrove-tasktrove-puzzles-qa-ab46b3ff-retained-20261116-v1/tree/4b557369b6c2db6b0dd00b56c13c8e43ea2fefdb",
        ),
        original_dataset=SourceReference(
            "open-athena/tasktrove-puzzles-taskcompendium-20261114",
            "adfcbd4a8ddefc9e69febc91931c08ba03372bad",
            "https://huggingface.co/datasets/open-athena/tasktrove-puzzles-taskcompendium-20261114/tree/adfcbd4a8ddefc9e69febc91931c08ba03372bad",
        ),
        expected_rows=6921,
        tasks_parquet_sha256="a7bbc7ed30817bb6075ffcd0c8ffd488ad42cf0e6bfb343e4a74777c8bda2610",
        intended_use=IntendedUse.TRAIN,
        evidence_url="s3://marin-us-east-02a/marin/rl-data/atlas/private-retention/2026.11.16.1/ab46b3ff4a2ac6a14bd7/result.json",
    )
    return RlDataSource(
        pipeline=import_retained,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.TASKTROVE,
            upstream_dataset="tasktrove-puzzles-qa",
            upstream_name="tasktrove-puzzles-qa",
            upstream_url="https://huggingface.co/datasets/open-thoughts/TaskTrove/tree/02923004846e4e73862c20962f823a6d05100e7a",
            build_path="Campaign Release",
            current_release=DatasetRelease(
                repo="open-athena/tasktrove-tasktrove-puzzles-qa-ab46b3ff-retained-20261116-v1",
                revision="4b557369b6c2db6b0dd00b56c13c8e43ea2fefdb",
                url="https://huggingface.co/datasets/open-athena/tasktrove-tasktrove-puzzles-qa-ab46b3ff-retained-20261116-v1/tree/4b557369b6c2db6b0dd00b56c13c8e43ea2fefdb",
            ),
            family="math-answer",
            tags=(
                "rlvr",
                "single-turn",
                "qa-format-repair",
                "campaign-release",
                "converted",
            ),
            task_format=TaskFormat.TASKCOMPENDIUM,
            notes="remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/private-retention/2026.11.16.1/ab46b3ff4a2ac6a14bd7/result.json. QA-format repair of TaskTrove:laion__all-puzzles-v2: non-agentic one-message conversation tasks graded in process by the source's pinned Verifyit exact/math grader against the reference mechanically extracted from each task's original solution/solve.sh oracle. Grader mode and instruction text unchanged from the canonical conversion. Task labels carry per-task lineage (original_task_id, original_solve_sh_sha256, oracle_extraction). All 6,926 rows converted with zero rejections; 5 exact duplicates collapse under the pipeline dedup key, 6,921 retained. Full-population oracle filter through the production in-process grading path: 6,921/6,921 admitted, zero typed exclusions, empty-submission controls 0.0 on every task. Full-population fidelity against the canonical cohort: 6,921/6,921 content-equal. Lexical 13-gram decontamination: 0 of 6,921 contaminated. SAMPLE content QC recorded 22 issues among 97 conclusive reviews (3 unavailable; 22.68% issue rate, SOME_ISSUES); QC reports issues and never rejects tasks, and source-wide conclusions wait on FULL coverage.",
        ),
    )


def _safety_release() -> RlDataSource[RetainedCohort]:
    """The safety retention release over its published pin."""
    config = RetainedCohort(
        name="safety-qa-retained",
        version="2026.11.13.1",
        release=DatasetRelease(
            repo="open-athena/campaign-release-tasktrove-safety-qa-5f6ab15c-retained-20261116-v1",
            revision="9da661b792767f41ed5b224b281035f62e4fba6a",
            url="https://huggingface.co/datasets/open-athena/campaign-release-tasktrove-safety-qa-5f6ab15c-retained-20261116-v1/tree/9da661b792767f41ed5b224b281035f62e4fba6a",
        ),
        original_dataset=SourceReference(
            "open-athena/tasktrove-safety-taskcompendium-20261112",
            "b4f15e07796b5bea1f311892583ecce129efe0fa",
            "https://huggingface.co/datasets/open-athena/tasktrove-safety-taskcompendium-20261112/tree/b4f15e07796b5bea1f311892583ecce129efe0fa",
        ),
        expected_rows=44939,
        tasks_parquet_sha256="5961227a577a414ba583b6947369825be6f69c86bd70fcc6f86ce1aa32d14f2b",
        intended_use=IntendedUse.TRAIN,
        evidence_url="s3://marin-us-east-02a/marin/rl-data/atlas/private-retention/2026.11.16.1/5f6ab15c19f34603c89a/result.json",
    )
    return RlDataSource(
        pipeline=import_retained,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.TASKTROVE,
            upstream_dataset="tasktrove-safety-qa",
            upstream_name="safety",
            upstream_url="https://huggingface.co/datasets/open-thoughts/TaskTrove/tree/02923004846e4e73862c20962f823a6d05100e7a",
            build_path="Campaign Release",
            current_release=DatasetRelease(
                repo="open-athena/campaign-release-tasktrove-safety-qa-5f6ab15c-retained-20261116-v1",
                revision="9da661b792767f41ed5b224b281035f62e4fba6a",
                url="https://huggingface.co/datasets/open-athena/campaign-release-tasktrove-safety-qa-5f6ab15c-retained-20261116-v1/tree/9da661b792767f41ed5b224b281035f62e4fba6a",
            ),
            family="llm-judge-freeform",
            tags=(
                "rlvr",
                "single-turn",
                "campaign-release",
                "converted",
            ),
            task_format=TaskFormat.TASKCOMPENDIUM,
            notes="remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/private-retention/2026.11.16.1/5f6ab15c19f34603c89a/result.json. Judge-only against a per-prompt two-line safety principle. No endpoint is hard-coded in any task spec; the MEDIUM JUDGE_TIERS definition pins model and completion settings. Private release; conversation-only tasks import canonical task specs. The pinned cohort revision was downloaded back and every task hash re-validated.",
        ),
    )


def _science_openqa_release() -> RlDataSource[RetainedCohort]:
    """The science-openqa retention release over its published pin."""
    config = RetainedCohort(
        name="science-openqa-qa-retained",
        version="2026.11.13.1",
        release=DatasetRelease(
            repo="open-athena/campaign-release-tasktrove-science-openqa-qa-3c4aa6a7-retained-20261116-v1",
            revision="0494a8d2c57f5ccd8d4ae7ef7307c44305df1209",
            url="https://huggingface.co/datasets/open-athena/campaign-release-tasktrove-science-openqa-qa-3c4aa6a7-retained-20261116-v1/tree/0494a8d2c57f5ccd8d4ae7ef7307c44305df1209",
        ),
        original_dataset=SourceReference(
            "open-athena/tasktrove-science-openqa-taskcompendium-20261112",
            "e3b624988578da13c523fcc3e39e65f752a781ff",
            "https://huggingface.co/datasets/open-athena/tasktrove-science-openqa-taskcompendium-20261112/tree/e3b624988578da13c523fcc3e39e65f752a781ff",
        ),
        expected_rows=150644,
        tasks_parquet_sha256="2c06111fa062de83cf3e3187a89a4c21d1657be559f6c5e4b049d3251200b11f",
        intended_use=IntendedUse.TRAIN,
        evidence_url="s3://marin-us-east-02a/marin/rl-data/atlas/private-retention/2026.11.16.1/3c4aa6a78a63218fb919/result.json",
    )
    return RlDataSource(
        pipeline=import_retained,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.TASKTROVE,
            upstream_dataset="tasktrove-science-openqa-qa",
            upstream_name="science-openqa",
            upstream_url="https://huggingface.co/datasets/open-thoughts/TaskTrove/tree/02923004846e4e73862c20962f823a6d05100e7a",
            build_path="Campaign Release",
            current_release=DatasetRelease(
                repo="open-athena/campaign-release-tasktrove-science-openqa-qa-3c4aa6a7-retained-20261116-v1",
                revision="0494a8d2c57f5ccd8d4ae7ef7307c44305df1209",
                url="https://huggingface.co/datasets/open-athena/campaign-release-tasktrove-science-openqa-qa-3c4aa6a7-retained-20261116-v1/tree/0494a8d2c57f5ccd8d4ae7ef7307c44305df1209",
            ),
            family="llm-judge-freeform",
            tags=(
                "rlvr",
                "single-turn",
                "campaign-release",
                "converted",
            ),
            task_format=TaskFormat.TASKCOMPENDIUM,
            notes="remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/private-retention/2026.11.16.1/3c4aa6a78a63218fb919/result.json. Reference answer plus scientific-equivalence judge. The tier is chosen for the source (the archive demonstrably contains operator-algebra equivalence items a MEDIUM judge would mis-grade). No endpoint is hard-coded in any task spec; the HEAVY JUDGE_TIERS definition pins model and completion settings. Private release; conversation-only tasks import canonical task specs. The pinned cohort revision was downloaded back and every task hash re-validated.",
        ),
    )


def sources() -> list[RlDataSource[RetainedCohort]]:
    return [
        _knowledge_openqa_release(),
        _math_gym_release(),
        _math_openreasoning_release(),
        _math_oracle_release(),
        _math_prism_release(),
        _puzzles_release(),
        _safety_release(),
        _science_openqa_release(),
    ]
