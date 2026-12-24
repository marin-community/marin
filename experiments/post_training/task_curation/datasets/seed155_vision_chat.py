# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repaired seed-rollout datasets imported at their pinned canonical TaskSpec releases.

Each source imports the private open-athena release built from the approved rollout manifests'
distinct eligible keys under the module's repair commit. License receipts quote the
license line on the pinned release card, recorded from the upstream source's license declaration.
"""

from dataclasses import replace

from finestore.rl.curation import huggingface_dataset_url
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction

from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_canonical_prebuilt
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

REPAIR_COMMIT = "2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9"
RELEASE_VERSION = "2026.12.24.1"
RESOLVED_AT = "2026-12-24T21:50:00+00:00"


def _license_receipt(source_id, repo, revision, readme_sha256, license_ids, license_line):
    return LicenseReceipt(
        source_id=source_id,
        dataset_id=repo,
        revision=revision,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{repo}/blob/{revision}/README.md",
                kind="readme_license",
                sha256=readme_sha256,
                license_ids=list(license_ids),
                quoted_lines=[license_line],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def _release(source_id, origin, upstream_dataset, subset, variant, upstream_name, family, tags, notes,
             repo, revision, rows, readme_sha256, license_ids, license_line):
    cohort = PrebuiltCohort(
        name=source_id.replace(':', '-').replace('/', '-').replace('@', '-').lower(),
        version=RELEASE_VERSION,
        repo=repo,
        revision=revision,
        expected_rows=rows,
    )
    info = SourceInfo(
        origin=origin,
        upstream_dataset=upstream_dataset,
        upstream_name=upstream_name,
        subset=subset,
        variant=variant,
        build_path='Pinned repaired seed-rollout TaskSpec release',
        data_restriction=DataRestriction.OPEN,
        family=family,
        tags=tags,
        task_format=TaskFormat.TASKCOMPENDIUM,
        upstream_url=huggingface_dataset_url(repo, revision),
        license_receipt=_license_receipt(source_id, repo, revision, readme_sha256, license_ids, license_line),
        notes=f"{notes} Repair commit {REPAIR_COMMIT}.",
    )
    return RlDataSource(info=replace(info, dataset=cohort.dataset), config=cohort, pipeline=import_canonical_prebuilt)


def sources() -> list[RlDataSource[PrebuiltCohort]]:
    return [
        _release(
            'FineEnvs:geoguesser-tasks',
            SourceOrigin.FINEENVS,
            'geoguesser-tasks',
            None,
            None,
            'FineEnvs/geoguesser-tasks',
            'vision-qa',
            ('agentic', 'vision', 'geo'),
            (
                'Repaired seed-rollout agentic TaskSpecs for FineEnvs/geoguesser-tasks: 32 distinct eligible'
                'keys from the approved v59/v58 manifests, 0 excluded keys. Upstream pin'
                "['FineEnvs/geoguesser-tasks@d47fbdf0a69bc0c32e1a5d7006144e47cf7f684b']. Private canonical"
                'release open-athena/seed155-fineenvs-geoguesser-tasks@05397a5258fe41b11dfbd569aa22cf8093432be6.'
            ),
            'open-athena/seed155-fineenvs-geoguesser-tasks',
            '05397a5258fe41b11dfbd569aa22cf8093432be6',
            32,
            '617c5bfe27f8062aac4f0dd8dec75ecdf6a2c4d93a6d0a6a2895b77a1f2fec0f',
            ['cc-by-sa-4.0'],
            'Upstream source license: cc-by-sa-4.0',
        ),
        _release(
            'MBZUAI:medix-rl-data',
            SourceOrigin.MBZUAI,
            'medix-rl-data',
            None,
            None,
            'MBZUAI/medix-rl-data',
            'medical-vision-qa',
            ('vision', 'medical', 'chat'),
            (
                'Repaired seed-rollout chat TaskSpecs for MBZUAI/medix-rl-data: 32 distinct eligible keys from'
                'the approved v59/v58 manifests, 0 excluded keys. Upstream pin'
                "['MBZUAI/medix-rl-data@1ab805fac30e50527e9ff8644ce5ba7a663a6057']. Private canonical release"
                'open-athena/seed155-mbzuai-medix-rl-data@ec1563754bf4a9a30b315f70f50c00beb066eeaa.'
            ),
            'open-athena/seed155-mbzuai-medix-rl-data',
            'ec1563754bf4a9a30b315f70f50c00beb066eeaa',
            32,
            '2295cb8b042e7fcb9574a7ecd16aca1b8e0f4fc188f93b49b1f531a8ade61f81',
            ['cc'],
            'Upstream source license: cc',
        ),
        _release(
            'datajuicer:VeriSciQA',
            SourceOrigin.DATAJUICER,
            'VeriSciQA',
            None,
            None,
            'datajuicer/VeriSciQA',
            'science-vision-qa',
            ('vision', 'science', 'chat'),
            (
                'Repaired seed-rollout chat TaskSpecs for datajuicer/VeriSciQA: 32 distinct eligible keys from'
                'the approved v59/v58 manifests, 0 excluded keys. Upstream pin'
                "['datajuicer/VeriSciQA@4bcedd981e57436242fa95ae07ef01ed90b52d65']. Private canonical release"
                'open-athena/seed155-datajuicer-verisciqa@1d2c3c087718a191eb8d4994d73f87d5a0acc5a1.'
            ),
            'open-athena/seed155-datajuicer-verisciqa',
            '1d2c3c087718a191eb8d4994d73f87d5a0acc5a1',
            32,
            '50475f1fb7a77699726994851ebd649bd5a0d3baba256926f33156b1f020dfc3',
            ['cc-by-sa-4.0'],
            'Upstream source license: cc-by-sa-4.0',
        ),
        _release(
            'extreme1228:ScaleCUA',
            SourceOrigin.EXTREME1228,
            'ScaleCUA',
            None,
            None,
            'extreme1228/ScaleCUA',
            'computer-use',
            ('agentic', 'computer-use'),
            (
                'Repaired seed-rollout agentic TaskSpecs for extreme1228/ScaleCUA: 4 distinct eligible keys from'
                'the approved v59/v58 manifests, 0 excluded keys. Upstream pin'
                "['extreme1228/ScaleCUA@ca4266e614883a8bed5b8e9caf4f0fcbccb6a023']. Private canonical release"
                'open-athena/seed155-extreme1228-scalecua@86563324afa7cbc4876981aef144c147f8193d0c.'
            ),
            'open-athena/seed155-extreme1228-scalecua',
            '86563324afa7cbc4876981aef144c147f8193d0c',
            4,
            'b1397647f372068cde56297fe805398b2677bea832ba06b3974d0f24a5bca8e6',
            [],
            'Upstream source license: none declared at the pinned upstream card',
        ),
        _release(
            'xlangai:CUA-Gym',
            SourceOrigin.XLANGAI,
            'CUA-Gym',
            None,
            None,
            'xlangai/CUA-Gym',
            'computer-use',
            ('agentic', 'computer-use', 'vision'),
            (
                'Repaired seed-rollout agentic TaskSpecs for xlangai/CUA-Gym: 32 distinct eligible keys from the'
                'approved v59/v58 manifests, 0 excluded keys. Upstream pin'
                "['3c021d06e2b01bbb6ad28cfddec41d856e4a78c5']. Private canonical release"
                'open-athena/seed155-xlangai-cua-gym@b967b82d24732eb0db1386f06d1751c6a791c240.'
            ),
            'open-athena/seed155-xlangai-cua-gym',
            'b967b82d24732eb0db1386f06d1751c6a791c240',
            32,
            '844c7a2083c236e470b1deac71a22da00a93993218bcc55afa085ed3b399a33a',
            ['cc-by-4.0'],
            'Upstream source license: cc-by-4.0',
        ),
    ]
