# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repaired seed-rollout vision datasets imported at their pinned canonical TaskSpec releases.

Each source imports the private open-athena release built from its full upstream training split
under the module's repair commit. License receipts quote the license line on the pinned release
card, recorded from the upstream source's license declaration.
"""

from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction

from experiments.post_training.task_curation.prebuilt import PrebuiltCohort, import_canonical_prebuilt
from experiments.post_training.task_curation.source import (
    EXCLUDED_TAG,
    RlDataSource,
    SourceInfo,
    SourceOrigin,
    TaskFormat,
)

REPAIR_COMMIT = "2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9"
RELEASE_VERSION = "2026.12.24.2"
RESOLVED_AT = "2026-12-25T05:05:00+00:00"
RELEASE_BUILD_PATH = "Pinned repaired seed-rollout TaskSpec release"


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


def _release(
    origin,
    upstream_dataset,
    subset,
    variant,
    upstream_name,
    family,
    tags,
    notes,
    repo,
    revision,
    rows,
    readme_sha256,
    license_ids,
    license_line,
):
    source_id = source_identifier(origin, upstream_dataset, subset, variant)
    cohort = PrebuiltCohort(
        name=source_id.replace(":", "-").replace("/", "-").replace("@", "-").lower(),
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
        build_path=RELEASE_BUILD_PATH,
        data_restriction=DataRestriction.OPEN,
        family=family,
        tags=tags,
        task_format=TaskFormat.TASKCOMPENDIUM,
        upstream_url=huggingface_dataset_url(repo, revision),
        license_receipt=_license_receipt(source_id, repo, revision, readme_sha256, license_ids, license_line),
        notes=f"{notes} Private canonical release {repo}@{revision}. Repair commit {REPAIR_COMMIT}.",
    )
    return RlDataSource(info=info, config=cohort, pipeline=import_canonical_prebuilt)


def sources() -> list[RlDataSource]:
    return [
        _release(
            SourceOrigin.FINEENVS,
            "geoguesser-tasks",
            None,
            None,
            "FineEnvs/geoguesser-tasks",
            "vision-qa",
            ("agentic", "vision", "geo"),
            (
                "Full upstream training split of FineEnvs/geoguesser-tasks converted to canonical TaskSpecs"
                " with the #155 repair: 3,452 upstream train rows, 3,448 published tasks, 4 dropped"
                " (not_offline_ready: 4); 24.9 GB parquet with inline panoramas. Upstream pin"
                " ['FineEnvs/geoguesser-tasks@d47fbdf0a69bc0c32e1a5d7006144e47cf7f684b']."
            ),
            "open-athena/seed155-fineenvs-geoguesser-tasks",
            "0e9ad216eb5111a894a6f899a68a07077b568e67",
            3448,
            "6815290009c09925daa0f17072d33b212ebde68525695651207f3f749bb65563",
            ["cc-by-sa-4.0"],
            "Upstream source license: cc-by-sa-4.0",
        ),
        _release(
            SourceOrigin.MBZUAI,
            "medix-rl-data",
            None,
            None,
            "MBZUAI/medix-rl-data",
            "medical-vision-qa",
            ("vision", "medical", EXCLUDED_TAG),
            (
                "Full upstream training split of MBZUAI/medix-rl-data converted to canonical TaskSpecs with"
                " the #155 repair: 51,335 upstream train rows, 51,010 published tasks, 325 dropped"
                " (ineligible_medical_content: 313, image_bounds: 12); 22.8 GB parquet. Upstream pin"
                " ['MBZUAI/medix-rl-data@1ab805fac30e50527e9ff8644ce5ba7a663a6057']."
            ),
            "open-athena/seed155-mbzuai-medix-rl-data",
            "24720f6b2835e10383f7d6de66113b13941b0f54",
            51010,
            "600797f8b691344c40d12071f4ecfb6c8289e6d09b81f6087a547fc2b7018869",
            ["cc"],
            "Upstream source license: cc",
        ),
        _release(
            SourceOrigin.DATAJUICER,
            "VeriSciQA",
            None,
            None,
            "datajuicer/VeriSciQA",
            "science-vision-qa",
            ("vision", "science"),
            (
                "Full upstream training split of datajuicer/VeriSciQA converted to canonical TaskSpecs with"
                " the #155 repair: 20,272 upstream train rows, 20,090 published tasks, 182 dropped"
                " (ineligible_medical_or_leak_content: 182). Upstream pin"
                " ['datajuicer/VeriSciQA@4bcedd981e57436242fa95ae07ef01ed90b52d65']."
            ),
            "open-athena/seed155-datajuicer-verisciqa",
            "2eca1725bad66e6830aa6fee6cda64599effb613",
            20090,
            "b4f240ed6ecad805c5d4d4a9fd49c51a0e1f3919a82b36affc318ad16d872a57",
            ["cc-by-sa-4.0"],
            "Upstream source license: cc-by-sa-4.0",
        ),
        _release(
            SourceOrigin.EXTREME1228,
            "ScaleCUA",
            None,
            None,
            "extreme1228/ScaleCUA",
            "computer-use",
            ("agentic", "computer-use", EXCLUDED_TAG),
            (
                "Full upstream training split of extreme1228/ScaleCUA converted to canonical TaskSpecs with"
                " the #155 repair: 4,552 upstream train rows, 3,048 published tasks, 1,504 dropped"
                " (unsupported_setup: 1,348, missing_evaluator: 59, restricted_instruction: 56,"
                " missing_evaluator_source: 41). Upstream pin"
                " ['extreme1228/ScaleCUA@ca4266e614883a8bed5b8e9caf4f0fcbccb6a023']."
            ),
            "open-athena/seed155-extreme1228-scalecua",
            "f33f728736e79aecd7e0348c382bbd6df12e48c9",
            3048,
            "2d6a009c60e0b004a57f10b18bc048675fd6e6011a7d03307f80197fa6ab6618",
            [],
            "Upstream source license: none declared at the pinned upstream card",
        ),
    ]
