# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Oracle-filtered FWeindel validated-task releases admitted from their qualified pins.

Each entry pins the immutable Hugging Face revision the FWeindel FACET and FineEnvs
retention campaigns qualified. The releases publish canonical TaskSpec cohorts admitted
through ``import_taskcompendium_prebuilt`` without lowering their tasks again.
"""

from finestore.rl.curation import DatasetRelease
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_taskcompendium_prebuilt
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat


def _facet_v2_release() -> RlDataSource[PrebuiltCohort]:
    """The oracle-filtered facet_v2 retention release over its qualified private pin."""
    config = PrebuiltCohort(
        intended_use=IntendedUse.TRAIN,
        name="facet-v2-retained-oracle-filtered",
        version="2026.11.13.1",
        repo="open-athena/fweindel-facet-v2-oracle-qualified-20261120-b-facet-v1",
        revision="a3c1eeae583f54544e3f50c00255d99623a6ff6f",
        expected_rows=775,
    )
    return RlDataSource(
        pipeline=import_taskcompendium_prebuilt,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.FWEINDEL,
            upstream_dataset="validated-tasks",
            upstream_name="FACET terminal tasks",
            upstream_url="https://huggingface.co/datasets/FWeindel/validated-tasks/tree/317659ac88c8b706d318020c5fc3813a931fb6ec/facet_v2",
            build_path="Pristine SIF filesystem preserved as pinned OCI image; original-root verifier delivery",
            subset="facet_v2",
            current_release=DatasetRelease(
                repo="open-athena/fweindel-facet-v2-oracle-qualified-20261120-b-facet-v1",
                revision="a3c1eeae583f54544e3f50c00255d99623a6ff6f",
                url="https://huggingface.co/datasets/open-athena/fweindel-facet-v2-oracle-qualified-20261120-b-facet-v1/tree/a3c1eeae583f54544e3f50c00255d99623a6ff6f",
            ),
            family="terminal",
            tags=(
                "license:apache-2.0",
                "facet",
            ),
            task_format=TaskFormat.TASKCOMPENDIUM,
            notes="Qualification retained 775/780. Typed exclusions: {'oracle_failed': 4, 'resource_calibration:agent_timeout': 1}. Original source and prior retention evidence remain archived in the release receipt. remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/fweindel-facet/2026.11.17.1/publication-v5/ece97d02686982fe2540/result.json. Original native task and verifier contents; pending current-pin controls and admission.",
        ),
    )


def _facet_v3_release() -> RlDataSource[PrebuiltCohort]:
    """The oracle-filtered facet_v3 retention release over its qualified private pin."""
    config = PrebuiltCohort(
        intended_use=IntendedUse.TRAIN,
        name="facet-v3-retained-oracle-filtered",
        version="2026.11.13.1",
        repo="open-athena/fweindel-facet-v3-oracle-qualified-20261120-b-facet-v1",
        revision="9fa0b04ac27a692a1ac05d150a6e8bd219c96e18",
        expected_rows=722,
    )
    return RlDataSource(
        pipeline=import_taskcompendium_prebuilt,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.FWEINDEL,
            upstream_dataset="validated-tasks",
            upstream_name="FACET terminal tasks",
            upstream_url="https://huggingface.co/datasets/FWeindel/validated-tasks/tree/317659ac88c8b706d318020c5fc3813a931fb6ec/facet_v3",
            build_path="Pristine SIF filesystem preserved as pinned OCI image; original-root verifier delivery",
            subset="facet_v3",
            current_release=DatasetRelease(
                repo="open-athena/fweindel-facet-v3-oracle-qualified-20261120-b-facet-v1",
                revision="9fa0b04ac27a692a1ac05d150a6e8bd219c96e18",
                url="https://huggingface.co/datasets/open-athena/fweindel-facet-v3-oracle-qualified-20261120-b-facet-v1/tree/9fa0b04ac27a692a1ac05d150a6e8bd219c96e18",
            ),
            family="terminal",
            tags=(
                "license:apache-2.0",
                "facet",
            ),
            task_format=TaskFormat.TASKCOMPENDIUM,
            notes="Qualification retained 722/728. Typed exclusions: {'negative_control_pending': 2, 'oracle_failed': 1, 'resource_calibration:infrastructure': 3}. Original source and prior retention evidence remain archived in the release receipt. remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/fweindel-facet/2026.11.17.1/publication-v5/8f3822c12b559bd096a2/result.json. Original native task and verifier contents; pending current-pin controls and admission.",
        ),
    )


def _fineenvs_v2_release() -> RlDataSource[PrebuiltCohort]:
    """The oracle-filtered fineenvs_v2 retention release over its qualified private pin."""
    config = PrebuiltCohort(
        intended_use=IntendedUse.TRAIN,
        name="fineenvs-v2-retained-oracle-filtered",
        version="2026.11.13.1",
        repo="open-athena/fweindel-fineenvs-v2-oracle-qualified-20261120-b-v2",
        revision="d6c199c7b895c9f22153c03fbd02d044d25db6cb",
        expected_rows=2582,
    )
    return RlDataSource(
        pipeline=import_taskcompendium_prebuilt,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.FWEINDEL,
            upstream_dataset="validated-tasks",
            upstream_name="FineEnvs packaged-data tasks",
            upstream_url="https://huggingface.co/datasets/FWeindel/validated-tasks/tree/317659ac88c8b706d318020c5fc3813a931fb6ec/fineenvs_v2",
            build_path="Pinned native base image with checksum-verified grouped public inputs",
            subset="fineenvs_v2",
            current_release=DatasetRelease(
                repo="open-athena/fweindel-fineenvs-v2-oracle-qualified-20261120-b-v2",
                revision="d6c199c7b895c9f22153c03fbd02d044d25db6cb",
                url="https://huggingface.co/datasets/open-athena/fweindel-fineenvs-v2-oracle-qualified-20261120-b-v2/tree/d6c199c7b895c9f22153c03fbd02d044d25db6cb",
            ),
            family="terminal",
            tags=(),
            task_format=TaskFormat.TASKCOMPENDIUM,
            notes="Qualification retained 2582/4001. Typed exclusions: {'negative_control_pending': 2, 'oracle_failed': 1412, 'resource_calibration:disk_full': 1, 'resource_calibration:infrastructure': 4}. Original source and prior retention evidence remain archived in the release receipt. remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/fweindel-fineenvs/2026.11.17.1/publication-v2/bf2865351cf4fd57e757/result.json. ",
        ),
    )


def _fineenvs_v3_release() -> RlDataSource[PrebuiltCohort]:
    """The oracle-filtered fineenvs_v3 retention release over its qualified private pin."""
    config = PrebuiltCohort(
        intended_use=IntendedUse.TRAIN,
        name="fineenvs-v3-retained-oracle-filtered",
        version="2026.11.13.1",
        repo="open-athena/fweindel-fineenvs-v3-oracle-qualified-20261120-b-v2",
        revision="6c0d2834431e65823fd3ee08555d55aff6cf83f7",
        expected_rows=351,
    )
    return RlDataSource(
        pipeline=import_taskcompendium_prebuilt,
        config=config,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.FWEINDEL,
            upstream_dataset="validated-tasks",
            upstream_name="FineEnvs packaged-data tasks",
            upstream_url="https://huggingface.co/datasets/FWeindel/validated-tasks/tree/317659ac88c8b706d318020c5fc3813a931fb6ec/fineenvs_v3",
            build_path="Pinned native base image with checksum-verified grouped public inputs",
            subset="fineenvs_v3",
            current_release=DatasetRelease(
                repo="open-athena/fweindel-fineenvs-v3-oracle-qualified-20261120-b-v2",
                revision="6c0d2834431e65823fd3ee08555d55aff6cf83f7",
                url="https://huggingface.co/datasets/open-athena/fweindel-fineenvs-v3-oracle-qualified-20261120-b-v2/tree/6c0d2834431e65823fd3ee08555d55aff6cf83f7",
            ),
            family="terminal",
            tags=(),
            task_format=TaskFormat.TASKCOMPENDIUM,
            notes="Qualification retained 351/515. Typed exclusions: {'oracle_failed': 163, 'resource_calibration:infrastructure': 1}. Original source and prior retention evidence remain archived in the release receipt. remediated: dedup/decon. Retained TaskSpec and runtime bytes match the original pin; original oversight and quality evidence apply through this subset lineage: s3://marin-us-east-02a/marin/rl-data/atlas/ingest-b/fweindel-fineenvs/2026.11.17.1/publication-v2/76d5b069f74e483412e3/result.json. ",
        ),
    )


def sources() -> list[RlDataSource[PrebuiltCohort]]:
    return [
        _facet_v2_release(),
        _facet_v3_release(),
        _fineenvs_v2_release(),
        _fineenvs_v3_release(),
    ]
