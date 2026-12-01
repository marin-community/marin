# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Software-engineering and math retention releases admitted from their published pins.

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


def _swe_lego_release() -> RlDataSource[RetainedCohort]:
    """The SWE-Lego-Real-Data-Verified retention release over its published pin."""
    config = RetainedCohort(
        name="PrimeIntellect:PrimeIntellect/SWE-Lego-Real-Data-Verified-retained",
        version="2026.11.13.1",
        release=DatasetRelease(
            repo="open-athena/primeintellect-primeintellect-swe-leg-561824bd-retained-cf2cd3428442577125d8dc59cf198f449b17350f",
            revision="900d902807a040727e597973061ab5be8f624661",
            url="https://huggingface.co/datasets/open-athena/primeintellect-primeintellect-swe-leg-561824bd-retained-cf2cd3428442577125d8dc59cf198f449b17350f/tree/900d902807a040727e597973061ab5be8f624661",
        ),
        original_dataset=SourceReference(
            "open-athena/primeintellect-primeintellect-swe-leg-561824bd-retained-79a03757ecdc58af80965bfd2b19977663f15a22",
            "6d560847dbd51aecc020fab064540b61987c5aba",
            "https://huggingface.co/datasets/open-athena/primeintellect-primeintellect-swe-leg-561824bd-retained-79a03757ecdc58af80965bfd2b19977663f15a22/tree/6d560847dbd51aecc020fab064540b61987c5aba",
        ),
        expected_rows=4264,
        tasks_parquet_sha256="0d5e0c421d7459757586ebdff5ffb44fdde20581ddffed6df3242116144f7ad0",
        intended_use=IntendedUse.TRAIN,
        evidence_url="s3://marin-us-east-02a/marin/rl-data/atlas/ingest/4f7564f482a36f39a9da18e2fecdcf36a8a3cf875ba50cdae0fed11d4668bb6d/cf2cd3428442577125d8dc59cf198f449b17350f/atlas-ingest/08587c5cd5084186fb34ffb78b05f0a737f94cccfc95d3ce1b7aa07e28ff1cff/declare/2026.12.01.1119/attempts/c42961e73b1948e7ba21f01808f35247/publication/561824bdbebffb3f53d9/result.json",
    )
    return RlDataSource(
        pipeline=import_retained,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.PRIME_INTELLECT,
            upstream_dataset="PrimeIntellect/SWE-Lego-Real-Data-Verified",
            upstream_name="SWE-Lego-Real-Data-Verified",
            upstream_url="https://huggingface.co/datasets/open-athena/primeintellect-primeintellect-swe-leg-561824bd-retained-79a03757ecdc58af80965bfd2b19977663f15a22/tree/6d560847dbd51aecc020fab064540b61987c5aba",
            build_path="Prime Intellect verified SWE intake",
            current_release=DatasetRelease(
                repo="open-athena/primeintellect-primeintellect-swe-leg-561824bd-retained-cf2cd3428442577125d8dc59cf198f449b17350f",
                revision="900d902807a040727e597973061ab5be8f624661",
                url="https://huggingface.co/datasets/open-athena/primeintellect-primeintellect-swe-leg-561824bd-retained-cf2cd3428442577125d8dc59cf198f449b17350f/tree/900d902807a040727e597973061ab5be8f624661",
            ),
            family="swe-repo",
            tags=("license:apache-2.0",),
            task_format=TaskFormat.TASKCOMPENDIUM,
            count=4264,
            notes="remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/ingest/4f7564f482a36f39a9da18e2fecdcf36a8a3cf875ba50cdae0fed11d4668bb6d/cf2cd3428442577125d8dc59cf198f449b17350f/atlas-ingest/08587c5cd5084186fb34ffb78b05f0a737f94cccfc95d3ce1b7aa07e28ff1cff/declare/2026.12.01.1119/attempts/c42961e73b1948e7ba21f01808f35247/publication/561824bdbebffb3f53d9/result.json. remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/ingest/de36a2ba01757c374cd29f59dbd24e945d22cc539e4e0f5f8b5f7a6955d50684/79a03757ecdc58af80965bfd2b19977663f15a22/atlas-ingest/cc6bb658b186cdc4b554a41f8499cbd2a2c723b6928e1fa764be71ddd1934dc0/declare/2026.12.01.0505/attempts/fde4b8e7dfdf4b78889f73966bd06f9b/publication/561824bdbebffb3f53d9/result.json. Qualification retained 4264/4314. Typed exclusions: {'negative_control_passed': 9, 'oracle_failed': 28, 'resource_calibration:infrastructure': 4, 'resource_calibration:oom': 9}. Original source and prior retention evidence remain archived in the release receipt. remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/ingest-a/2026.11.16.1/swe-v3-retained-publication-v1/561824bdbebffb3f53d9/result.json. Digest-pinned source image and original scoring contract; taskset code b41d8759070715dc102000e06fba0d73ebce9955. Versioned shared-source protection with agent-mutable dependencies. Pending qualification. Admission blocked: admission requires a verified TaskSpec conversion receipt for the admitted revision. Shared-source contract: test-path writes are detected at grading (reward 0), not filesystem-blocked. Tamper-agent QA on the pinned source images scored 0 for every tampering trial (scale-lego-protected-qa report v15: s3://marin-us-east-02a/marin/rl-data/atlas/shared-grader-adapters/2026.11.15.1/scale-lego-protected-qa-report-v15.json, evidence s3://marin-us-east-02a/marin/rl-data/atlas/shared-grader-adapters/2026.11.15.1/scale-lego-protected-qa-v15-daytona/evidence.tar.gz). Shared-source contract: test-path writes are detected at grading (reward 0), not filesystem-blocked. Tamper-agent QA on the pinned source images scored 0 for every tampering trial (scale-lego-protected-qa report v15: s3://marin-us-east-02a/marin/rl-data/atlas/shared-grader-adapters/2026.11.15.1/scale-lego-protected-qa-report-v15.json, evidence s3://marin-us-east-02a/marin/rl-data/atlas/shared-grader-adapters/2026.11.15.1/scale-lego-protected-qa-v15-daytona/evidence.tar.gz).",
        ),
    )


def _scale_swe_release() -> RlDataSource[RetainedCohort]:
    """The Scale-SWE-Verified retention release over its published pin."""
    config = RetainedCohort(
        name="PrimeIntellect:PrimeIntellect/Scale-SWE-Verified-retained",
        version="2026.11.13.1",
        release=DatasetRelease(
            repo="open-athena/primeintellect-primeintellect-scale-s-9aff2d3c-retained-79a03757ecdc58af80965bfd2b19977663f15a22",
            revision="cd66a7fa14c91f819dfe89c5576dc4b4763300a5",
            url="https://huggingface.co/datasets/open-athena/primeintellect-primeintellect-scale-s-9aff2d3c-retained-79a03757ecdc58af80965bfd2b19977663f15a22/tree/cd66a7fa14c91f819dfe89c5576dc4b4763300a5",
        ),
        original_dataset=SourceReference(
            "open-athena/atlas-oracle-9aff2d3c617cfc6eeb3d-20261120swev3of3",
            "eae149f26e655a5ca40139f80d1b95ac4bda2044",
            "https://huggingface.co/datasets/open-athena/atlas-oracle-9aff2d3c617cfc6eeb3d-20261120swev3of3/tree/eae149f26e655a5ca40139f80d1b95ac4bda2044",
        ),
        expected_rows=1929,
        tasks_parquet_sha256="a9af4a338556fbcac4ebf953e36920e75e02c2d9dc38f56dcab29f9b6d938570",
        intended_use=IntendedUse.TRAIN,
        evidence_url="s3://marin-us-east-02a/marin/rl-data/atlas/ingest/bc73ac7f01e348b3ce2698c21e7eda2d0b555fa5b1ca7f333aa418cdd25a4ad3/79a03757ecdc58af80965bfd2b19977663f15a22/atlas-ingest/8617cd78153d29c4dfe6b033800ecba3501bbc2c60c482d47e93bd67edab94d1/declare/2026.12.01.0505/attempts/83f0a5cfd21449559baa2cc5dc5285eb/publication/9aff2d3c617cfc6eeb3d/result.json",
    )
    return RlDataSource(
        pipeline=import_retained,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.PRIME_INTELLECT,
            upstream_dataset="PrimeIntellect/Scale-SWE-Verified",
            upstream_name="Scale-SWE-Verified",
            upstream_url="https://huggingface.co/datasets/open-athena/atlas-oracle-9aff2d3c617cfc6eeb3d-20261120swev3of3/tree/eae149f26e655a5ca40139f80d1b95ac4bda2044",
            build_path="Prime Intellect verified SWE intake",
            current_release=DatasetRelease(
                repo="open-athena/primeintellect-primeintellect-scale-s-9aff2d3c-retained-79a03757ecdc58af80965bfd2b19977663f15a22",
                revision="cd66a7fa14c91f819dfe89c5576dc4b4763300a5",
                url="https://huggingface.co/datasets/open-athena/primeintellect-primeintellect-scale-s-9aff2d3c-retained-79a03757ecdc58af80965bfd2b19977663f15a22/tree/cd66a7fa14c91f819dfe89c5576dc4b4763300a5",
            ),
            family="swe-repo",
            tags=("license:cc-by-4.0",),
            task_format=TaskFormat.TASKCOMPENDIUM,
            count=1929,
            notes="remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/ingest/bc73ac7f01e348b3ce2698c21e7eda2d0b555fa5b1ca7f333aa418cdd25a4ad3/79a03757ecdc58af80965bfd2b19977663f15a22/atlas-ingest/8617cd78153d29c4dfe6b033800ecba3501bbc2c60c482d47e93bd67edab94d1/declare/2026.12.01.0505/attempts/83f0a5cfd21449559baa2cc5dc5285eb/publication/9aff2d3c617cfc6eeb3d/result.json. Qualification retained 1929/17199. Typed exclusions: {'negative_control_passed': 66, 'negative_control_pending': 1, 'oracle_failed': 15142, 'resource_calibration:disk_full': 2, 'resource_calibration:infrastructure': 21, 'resource_calibration:oom': 17, 'resource_calibration:verifier_timeout': 21}. Original source and prior retention evidence remain archived in the release receipt. remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/ingest-a/2026.11.16.1/swe-v3-retained-publication-v1/9aff2d3c617cfc6eeb3d/result.json. Digest-pinned source image and original scoring contract; taskset code b41d8759070715dc102000e06fba0d73ebce9955. Versioned shared-source protection with agent-mutable dependencies. Pending qualification. Admission blocked: admission requires a verified TaskSpec conversion receipt for the admitted revision. Shared-source contract: test-path writes are detected at grading (reward 0), not filesystem-blocked. Tamper-agent QA on the pinned source images scored 0 for every tampering trial (scale-lego-protected-qa report v15: s3://marin-us-east-02a/marin/rl-data/atlas/shared-grader-adapters/2026.11.15.1/scale-lego-protected-qa-report-v15.json, evidence s3://marin-us-east-02a/marin/rl-data/atlas/shared-grader-adapters/2026.11.15.1/scale-lego-protected-qa-v15-daytona/evidence.tar.gz).",
        ),
    )


def _rts_release() -> RlDataSource[RetainedCohort]:
    """The Recursive Task Synthesis validated RTS-1K retention release over its published pin."""
    config = RetainedCohort(
        name="RST:laion/rts-1k-rootless-apptainer-retained",
        version="2026.11.13.1",
        release=DatasetRelease(
            repo="open-athena/rst-laion-rts-1k-rootless-apptainer-1e0af0eb-retained-1db5a8251e483e1ffb94cfcf69f7ca1aa4d9fadd",
            revision="72968e10c64b717520e9e03c82a4f75a69cc95ab",
            url="https://huggingface.co/datasets/open-athena/rst-laion-rts-1k-rootless-apptainer-1e0af0eb-retained-1db5a8251e483e1ffb94cfcf69f7ca1aa4d9fadd/tree/72968e10c64b717520e9e03c82a4f75a69cc95ab",
        ),
        original_dataset=SourceReference(
            "open-athena/rst-laion-rts-1k-rootless-apptainer-1e0af0eb-retained-63af5aa5ea66f72622595b198173ce20ef9e167e",
            "f644f115ceee65b34711025f32110d11cd2010fe",
            "https://huggingface.co/datasets/open-athena/rst-laion-rts-1k-rootless-apptainer-1e0af0eb-retained-63af5aa5ea66f72622595b198173ce20ef9e167e/tree/f644f115ceee65b34711025f32110d11cd2010fe",
        ),
        expected_rows=621,
        tasks_parquet_sha256="c8bdaac4ffda76e143e88f27cf4daa7a09d58011357a4a61c77827e19aa2c157",
        intended_use=IntendedUse.TRAIN,
        evidence_url="s3://marin-us-east-02a/marin/rl-data/atlas/ingest/dfbdfc9a66f5069c3f7bb3d2d36f61a5d853d4e10e7a8a4f1097acba97ae273f/1db5a8251e483e1ffb94cfcf69f7ca1aa4d9fadd/atlas-ingest/61e03452c35a66687292fc6284dfffeab4fde16626229b6e1209196f012a3cb7/declare/2026.12.01.0551/attempts/a3b21d00727745a29edb3d17686bb07a/publication/1e0af0ebe59e0eb380bf/result.json",
    )
    return RlDataSource(
        pipeline=import_retained,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.RST,
            upstream_dataset="laion/rts-1k-rootless-apptainer",
            upstream_name="Recursive Task Synthesis validated RTS-1K",
            upstream_url="https://huggingface.co/datasets/open-athena/rst-laion-rts-1k-rootless-apptainer-1e0af0eb-retained-63af5aa5ea66f72622595b198173ce20ef9e167e/tree/f644f115ceee65b34711025f32110d11cd2010fe",
            build_path="Original-root TaskSpec with grading-time verifier delivery",
            current_release=DatasetRelease(
                repo="open-athena/rst-laion-rts-1k-rootless-apptainer-1e0af0eb-retained-1db5a8251e483e1ffb94cfcf69f7ca1aa4d9fadd",
                revision="72968e10c64b717520e9e03c82a4f75a69cc95ab",
                url="https://huggingface.co/datasets/open-athena/rst-laion-rts-1k-rootless-apptainer-1e0af0eb-retained-1db5a8251e483e1ffb94cfcf69f7ca1aa4d9fadd/tree/72968e10c64b717520e9e03c82a4f75a69cc95ab",
            ),
            family="terminal",
            tags=(
                "license:cc-by-4.0",
                "recursive-task-synthesis",
            ),
            task_format=TaskFormat.TASKCOMPENDIUM,
            count=621,
            notes="remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/ingest/dfbdfc9a66f5069c3f7bb3d2d36f61a5d853d4e10e7a8a4f1097acba97ae273f/1db5a8251e483e1ffb94cfcf69f7ca1aa4d9fadd/atlas-ingest/61e03452c35a66687292fc6284dfffeab4fde16626229b6e1209196f012a3cb7/declare/2026.12.01.0551/attempts/a3b21d00727745a29edb3d17686bb07a/publication/1e0af0ebe59e0eb380bf/result.json. remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/ingest/8a93f94f4f7160575b4dcc5f8460865b51e5db2f8d77517432a61745c8e602c3/63af5aa5ea66f72622595b198173ce20ef9e167e/atlas-ingest/7e97ce5f3eceb2a2ca7548a8a4190285ee7f95ab1cebc67cb9dc2d7318a1d4ff/declare/2026.11.30.2211/attempts/0cda9f10e8494f268f909ec9ede6c3a5/publication/1e0af0ebe59e0eb380bf/result.json. Qualification retained 623/984. Typed exclusions: {'oracle_failed': 237, 'resource_calibration:infrastructure': 124}. Original source and prior retention evidence remain archived in the release receipt. remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/ingest-a/2026.11.16.1/rst-multiswe-retained-publication-v1/1e0af0ebe59e0eb380bf/result.json. 984 source-validated packages retain original root actors, instructions, builds and solutions. The original verifier is host-delivered at grading time and its reward copied for numeric parsing. Mutable Dockerfile bases and build downloads use explicit Daytona EVAL declarative provisioning. Pending current-pin execution qualification and admission.",
        ),
    )


def _renaissance_math_release() -> RlDataSource[RetainedCohort]:
    """The math retention release over its published pin."""
    config = RetainedCohort(
        name="RenaissanceLabsEU:math-retained",
        version="2026.11.13.1",
        release=DatasetRelease(
            repo="open-athena/renaissancelabseu-math-cb2f752f-retained-1689d025133f2fc38fa96142b36ad96de1d41d88",
            revision="31fd00958d7ca610d07294a2e0a891ca9d11e4e0",
            url="https://huggingface.co/datasets/open-athena/renaissancelabseu-math-cb2f752f-retained-1689d025133f2fc38fa96142b36ad96de1d41d88/tree/31fd00958d7ca610d07294a2e0a891ca9d11e4e0",
        ),
        original_dataset=SourceReference(
            "RenaissanceLabsEU/math",
            "7931c0ca2cafcbf4b4faf03e551327d47bdef767",
            "https://huggingface.co/datasets/RenaissanceLabsEU/math/tree/7931c0ca2cafcbf4b4faf03e551327d47bdef767",
        ),
        expected_rows=477,
        tasks_parquet_sha256="90671829439d361132489d1e37356e3acfd582f16adea91c0315d7ba34bb7fab",
        intended_use=IntendedUse.TRAIN,
        evidence_url="s3://marin-us-east-02a/marin/rl-data/atlas/ingest/802f3113e518b9687dd86ff65ab4e112c7bec2e578b6b9c873e19c8847b2899d/1689d025133f2fc38fa96142b36ad96de1d41d88/atlas-ingest/4291ff383d6a35dde0ba55af782c9c13d1d654ad991e7b9ee84972c07d454732/declare/2026.12.01.1328/attempts/66ce1e339b8b4f1c984cc74f3344dcf8/publication/cb2f752fff91b813d89c/result.json",
    )
    return RlDataSource(
        pipeline=import_retained,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.RENAISSANCE_LABS,
            upstream_dataset="math",
            upstream_name="math",
            upstream_url="https://huggingface.co/datasets/RenaissanceLabsEU/math/tree/7931c0ca2cafcbf4b4faf03e551327d47bdef767",
            build_path="atlas-ingest",
            current_release=DatasetRelease(
                repo="open-athena/renaissancelabseu-math-cb2f752f-retained-1689d025133f2fc38fa96142b36ad96de1d41d88",
                revision="31fd00958d7ca610d07294a2e0a891ca9d11e4e0",
                url="https://huggingface.co/datasets/open-athena/renaissancelabseu-math-cb2f752f-retained-1689d025133f2fc38fa96142b36ad96de1d41d88/tree/31fd00958d7ca610d07294a2e0a891ca9d11e4e0",
            ),
            family="math",
            tags=(),
            task_format=TaskFormat.TASKCOMPENDIUM,
            count=477,
            notes="remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/ingest/802f3113e518b9687dd86ff65ab4e112c7bec2e578b6b9c873e19c8847b2899d/1689d025133f2fc38fa96142b36ad96de1d41d88/atlas-ingest/4291ff383d6a35dde0ba55af782c9c13d1d654ad991e7b9ee84972c07d454732/declare/2026.12.01.1328/attempts/66ce1e339b8b4f1c984cc74f3344dcf8/publication/cb2f752fff91b813d89c/result.json. ",
        ),
    )


def sources() -> list[RlDataSource[RetainedCohort]]:
    return [
        _swe_lego_release(),
        _scale_swe_release(),
        _rts_release(),
        _renaissance_math_release(),
    ]
