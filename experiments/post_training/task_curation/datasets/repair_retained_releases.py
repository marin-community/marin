# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repaired and remediated retention releases admitted from their published pins.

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


def _dcagent2_nl2bash_release() -> RlDataSource[RetainedCohort]:
    """The DCAgent2__nl2bash-tasks-cleaned-oracle-v2 retention release over its published pin."""
    config = RetainedCohort(
        name="TaskTrove:DCAgent2__nl2bash-tasks-cleaned-oracle-v2@repaired-20261118-retained",
        version="2026.11.13.1",
        release=DatasetRelease(
            repo="open-athena/tasktrove-dcagent2-nl2bash-tasks-clea-aed68453-retained-c06507349097331c92a7c7c3cd258bd08bb60288",
            revision="aa1a91f9037ec2429207de69c26ede51c0a49b07",
            url="https://huggingface.co/datasets/open-athena/tasktrove-dcagent2-nl2bash-tasks-clea-aed68453-retained-c06507349097331c92a7c7c3cd258bd08bb60288/tree/aa1a91f9037ec2429207de69c26ede51c0a49b07",
        ),
        original_dataset=SourceReference(
            "open-athena/atlas-repair-nl2bash-20261118-oracle-filter-v1",
            "4cf30f2874864d8549c7adfa7f6516cf414825a5",
            "https://huggingface.co/datasets/open-athena/atlas-repair-nl2bash-20261118-oracle-filter-v1/tree/4cf30f2874864d8549c7adfa7f6516cf414825a5",
        ),
        expected_rows=372,
        tasks_parquet_sha256="3a0948b9bc8793a29ce4e3a029e70811682b880eb1394aeeec2bec914d8e5ddf",
        intended_use=IntendedUse.TRAIN,
        evidence_url="s3://marin-us-east-02a/marin/rl-data/atlas/ingest/b4bbde47c25c2965c0403851723d82d7d8ffc4853ad78ed1755949612ddc8dd3/c06507349097331c92a7c7c3cd258bd08bb60288/atlas-ingest/8457f9368855fec0fff31e148329037a0b17f0327cfa1531abd62540eaf3955d/declare/2026.12.01.1218/attempts/3459213d47124ff7879d84fa453dbee0/publication/aed68453e4c6b7e3e090/result.json",
    )
    return RlDataSource(
        pipeline=import_retained,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.TASKTROVE,
            upstream_dataset="DCAgent2__nl2bash-tasks-cleaned-oracle-v2@repaired-20261118",
            upstream_name="DCAgent2__nl2bash-tasks-cleaned-oracle-v2",
            upstream_url="https://huggingface.co/datasets/open-athena/atlas-repair-nl2bash-20261118-oracle-filter-v1/tree/4cf30f2874864d8549c7adfa7f6516cf414825a5",
            build_path="Repair Lane",
            current_release=DatasetRelease(
                repo="open-athena/tasktrove-dcagent2-nl2bash-tasks-clea-aed68453-retained-c06507349097331c92a7c7c3cd258bd08bb60288",
                revision="aa1a91f9037ec2429207de69c26ede51c0a49b07",
                url="https://huggingface.co/datasets/open-athena/tasktrove-dcagent2-nl2bash-tasks-clea-aed68453-retained-c06507349097331c92a7c7c3cd258bd08bb60288/tree/aa1a91f9037ec2429207de69c26ede51c0a49b07",
            ),
            family="shell-cmd",
            tags=(
                "agentic",
                "language:bash",
                "repair-release",
                "converted",
            ),
            task_format=TaskFormat.TASKCOMPENDIUM,
            notes="remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/ingest/b4bbde47c25c2965c0403851723d82d7d8ffc4853ad78ed1755949612ddc8dd3/c06507349097331c92a7c7c3cd258bd08bb60288/atlas-ingest/8457f9368855fec0fff31e148329037a0b17f0327cfa1531abd62540eaf3955d/declare/2026.12.01.1218/attempts/3459213d47124ff7879d84fa453dbee0/publication/aed68453e4c6b7e3e090/result.json. Qualification retained 372/372. Typed exclusions: {}. Original source and prior retention evidence remain archived in the release receipt. Repaired sub-population of TaskTrove:DCAgent2__nl2bash-tasks-cleaned-oracle-v2: the 372 comparative-review winners rebuilt through the tracked tasktrove-nl2bash recipe v3 at converter 900cb18689, admitted by the full-population oracle campaign with physical nop controls. The tracked source itself is unchanged. Actor census pending: input or converter mismatch: expected ('TaskTrove:DCAgent2__nl2bash-tasks-cleaned-oracle-v2@repaired-20261118', 'open-thoughts/TaskTrove', '02923004846e4e73862c20962f823a6d05100e7a', '3'), measured ('TaskTrove:DCAgent2__nl2bash-tasks-cleaned-oracle-v2@repaired-20261118', 'open-athena/atlas-repair-nl2bash-20261118-oracle-filter-v1', '4cf30f2874864d8549c7adfa7f6516cf414825a5', '3').",
        ),
    )


def _identity_following_release() -> RlDataSource[RetainedCohort]:
    """The laion__nemotron-gym-identity-following-v4 retention release over its published pin."""
    config = RetainedCohort(
        name="TaskTrove:laion__nemotron-gym-identity-following-v4@repaired-20261123-retained",
        version="2026.11.13.1",
        release=DatasetRelease(
            repo="open-athena/tasktrove-laion-nemotron-gym-identity-8b745eb3-retained-4a7d56e06431429df77f62ec6b799d6aa9366505",
            revision="758b3092ec1841ff1e1ba938cb866907220aa129",
            url="https://huggingface.co/datasets/open-athena/tasktrove-laion-nemotron-gym-identity-8b745eb3-retained-4a7d56e06431429df77f62ec6b799d6aa9366505/tree/758b3092ec1841ff1e1ba938cb866907220aa129",
        ),
        original_dataset=SourceReference(
            "open-athena/tasktrove-identity-following-repaired-20261123",
            "94967dd29123f9d1274a660491b6612fbd6ebd40",
            "https://huggingface.co/datasets/open-athena/tasktrove-identity-following-repaired-20261123/tree/94967dd29123f9d1274a660491b6612fbd6ebd40",
        ),
        expected_rows=21660,
        tasks_parquet_sha256="718f6e2d430289e2bd5850cab7bc1d354931b960ade1fe3d2c26a541725dd8ec",
        intended_use=IntendedUse.TRAIN,
        evidence_url="s3://marin-us-east-02a/marin/rl-data/atlas/ingest/3dbf9b5327a3a583e6827f388f6ea9f611593498572ed41002cccbcd540c5551/4a7d56e06431429df77f62ec6b799d6aa9366505/atlas-ingest/29cd7060c3c9da1e7a349724aba063147a9272240b247b8ca2c613a8a5b4c88f/declare/2026.11.30.1016/attempts/2cdea842c64d476abfcc29b98ca1bbc6/publication/8b745eb3e13c3b33f9fe/result.json",
    )
    return RlDataSource(
        pipeline=import_retained,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.TASKTROVE,
            upstream_dataset="laion__nemotron-gym-identity-following-v4@repaired-20261123",
            upstream_name="laion__nemotron-gym-identity-following-v4",
            upstream_url="https://huggingface.co/datasets/open-athena/tasktrove-identity-following-repaired-20261123/tree/94967dd29123f9d1274a660491b6612fbd6ebd40",
            build_path="TaskTrove identity repair",
            current_release=DatasetRelease(
                repo="open-athena/tasktrove-laion-nemotron-gym-identity-8b745eb3-retained-4a7d56e06431429df77f62ec6b799d6aa9366505",
                revision="758b3092ec1841ff1e1ba938cb866907220aa129",
                url="https://huggingface.co/datasets/open-athena/tasktrove-laion-nemotron-gym-identity-8b745eb3-retained-4a7d56e06431429df77f62ec6b799d6aa9366505/tree/758b3092ec1841ff1e1ba938cb866907220aa129",
            ),
            family="llm-judge-freeform",
            tags=(
                "judge",
                "rubric",
                "no-reference",
                "identity",
                "repair-release",
                "converted",
            ),
            task_format=TaskFormat.TASKCOMPENDIUM,
            notes="remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/ingest/3dbf9b5327a3a583e6827f388f6ea9f611593498572ed41002cccbcd540c5551/4a7d56e06431429df77f62ec6b799d6aa9366505/atlas-ingest/29cd7060c3c9da1e7a349724aba063147a9272240b247b8ca2c613a8a5b4c88f/declare/2026.11.30.1016/attempts/2cdea842c64d476abfcc29b98ca1bbc6/publication/8b745eb3e13c3b33f9fe/result.json. Repaired full population of TaskTrove:laion__nemotron-gym-identity-following-v4: every task carried a false 'Marin trained and developed by researchers from NVIDIA' persona in its prompt, embedded rubric, verifier principle and archived judge config; rule identity-repair-20261123-v2 replaces exactly those strings (Stanford and Open Athena attribution) with everything else byte-identical. The parent source stays Excluded (NO_SUPPORTED_BACKEND, ruling 2026-11-17) until this variant's admission receipts bind.",
        ),
    )


def sources() -> list[RlDataSource[RetainedCohort]]:
    return [
        _dcagent2_nl2bash_release(),
        _identity_following_release(),
    ]
