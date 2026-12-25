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
FULL_TRAIN_VERSION = "2026.12.24.2"
"""Artifact version for cohorts repinned from the starter subsets to the full upstream train split.

The artifact address is ``name@version``, and a step whose output already succeeded is served from
cache, so a repinned cohort keeps its old artifact unless its version changes.
"""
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


def _release(
    source_id,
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
    version=RELEASE_VERSION,
):
    cohort = PrebuiltCohort(
        name=source_id.replace(":", "-").replace("/", "-").replace("@", "-").lower(),
        version=version,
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
        build_path="Pinned repaired seed-rollout TaskSpec release",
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
            "Praha-Labs:tikz-qwen4-datikz-422k",
            SourceOrigin.PRAHA_LABS,
            "tikz-qwen4-datikz-422k",
            None,
            None,
            "Praha-Labs/tikz-qwen4-datikz-422k",
            "diagram-rendering",
            ("agentic", "tikz", "latex"),
            (
                "Repaired seed-rollout agentic TaskSpecs for Praha-Labs/tikz-qwen4-datikz-422k: 20,000 distinct"
                "eligible keys from the approved v59/v58 manifests, 0 excluded keys. Upstream pin"
                "['Praha-Labs/tikz-qwen4-datikz-422k@e28d09cbdd717dfc0cb3e7b219135132fd446bf3']. Private"
                "canonical release"
                "open-athena/seed155-praha-labs-tikz-qwen4-datikz-422k@fad4884d86e5640236264a99ad991855929f5a9e."
            ),
            "open-athena/seed155-praha-labs-tikz-qwen4-datikz-422k",
            "fad4884d86e5640236264a99ad991855929f5a9e",
            20000,
            "87d10022fd1332daaae92719b544f572605f1d7df7e5d7613d9179a1a3021d9e",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "alea-institute:alea-web-svg",
            SourceOrigin.ALEA_INSTITUTE,
            "alea-web-svg",
            None,
            None,
            "alea-institute/alea-web-svg",
            "svg-rendering",
            ("agentic", "svg", "geometry"),
            (
                "Repaired seed-rollout agentic TaskSpecs for alea-institute/alea-web-svg: 20,000 distinct"
                "eligible keys from the approved v59/v58 manifests, 0 excluded keys. Upstream pin"
                "['alea-institute/alea-web-svg@f09291b2fc865ffaab910faa1ca96d64dbd18d4d']. Private canonical"
                "release"
                "open-athena/seed155-alea-institute-alea-web-svg@f9f05e4767f9c739c46c93817576874e8694e7e1."
            ),
            "open-athena/seed155-alea-institute-alea-web-svg",
            "f9f05e4767f9c739c46c93817576874e8694e7e1",
            20000,
            "c428fc7ab691afd086f3b59b76f9c6ac0a9d1b08ec1719efca61b3dfba6afb5b",
            ["cc-by-4.0"],
            "Upstream source license: cc-by-4.0",
        ),
        _release(
            "ccore:ThreeJS-3D-Scenes-v2",
            SourceOrigin.CCORE,
            "ThreeJS-3D-Scenes-v2",
            None,
            None,
            "ccore/ThreeJS-3D-Scenes-v2",
            "threejs",
            ("agentic", "threejs", "web"),
            (
                "Repaired seed-rollout agentic TaskSpecs for ccore/ThreeJS-3D-Scenes-v2: 5,000 distinct eligible"
                "keys from the approved v59/v58 manifests, 0 excluded keys. Upstream pin"
                "['370b2cf95727666a3ac570f7fdb3f63f4552d382']. Private canonical release"
                "open-athena/seed155-ccore-threejs-3d-scenes-v2@02874d7a5f313879e6c76ad0880eb0ec38146cee."
            ),
            "open-athena/seed155-ccore-threejs-3d-scenes-v2",
            "02874d7a5f313879e6c76ad0880eb0ec38146cee",
            5000,
            "ec175348833a71430dfdcf60f8c2f2800c018d6a70eb09a9d8464299075c86d7",
            ["mit"],
            "Upstream source license: mit",
        ),
        _release(
            "crawlshark:text-to-svg",
            SourceOrigin.CRAWLSHARK,
            "text-to-svg",
            None,
            None,
            "crawlshark/text-to-svg",
            "svg-rendering",
            ("agentic", "svg", "drawing"),
            (
                "Repaired seed-rollout agentic TaskSpecs for crawlshark/text-to-svg: 20,000 distinct eligible"
                "keys from the approved v59/v58 manifests, 0 excluded keys. Upstream pin"
                "['crawlshark/text-to-svg@83cc50128306547b9cd57db5cf962f427dcb553b']. Private canonical release"
                "open-athena/seed155-crawlshark-text-to-svg@1739235ee81a8976c875a6766eebfdf0d3aad3e6."
            ),
            "open-athena/seed155-crawlshark-text-to-svg",
            "1739235ee81a8976c875a6766eebfdf0d3aad3e6",
            20000,
            "02e3ff4c74cc2ef609cfb9daab5569cd88d37286e89b103a7212ae7c982ebc6d",
            ["cc-by-sa-4.0"],
            "Upstream source license: cc-by-sa-4.0",
        ),
        _release(
            "dattasid:draftforge-cad-engineering-drawings",
            SourceOrigin.DATTASID,
            "draftforge-cad-engineering-drawings",
            None,
            None,
            "dattasid/draftforge-cad-engineering-drawings",
            "cad",
            ("agentic", "cad", "vision"),
            (
                "Full upstream training split of dattasid/draftforge-cad-engineering-drawings converted to"
                " canonical TaskSpecs with the #155 repair: 21,918 upstream train rows, 21,916 published tasks,"
                " 2 dropped (oversized_image: 2). Upstream pin"
                "['dattasid/draftforge-cad-engineering-drawings@0bc085237c4abea45accacb01b27525e95417dc7']."
                "Private canonical release"
                "open-athena/seed155-dattasid-draftforge-cad-engineering-drawings-repair-2fb25f65@28387cc4effafdb0ab785e89d18edacd970cdb8a."
            ),
            "open-athena/seed155-dattasid-draftforge-cad-engineering-drawings-repair-2fb25f65",
            "28387cc4effafdb0ab785e89d18edacd970cdb8a",
            21916,
            "bb4064a5d1f66cb7f92f1b28bb9e4a6a451c172f1e22ab029896e24ea0cddff2",
            ["cc-by-4.0"],
            "Upstream source license: cc-by-4.0",
            version=FULL_TRAIN_VERSION,
        ),
        _release(
            "kyhe:spec-first-geometry-tikz",
            SourceOrigin.KYHE,
            "spec-first-geometry-tikz",
            None,
            None,
            "kyhe/spec-first-geometry-tikz",
            "diagram-rendering",
            ("agentic", "tikz", "geometry"),
            (
                "Repaired seed-rollout agentic TaskSpecs for kyhe/spec-first-geometry-tikz: 16,242 distinct"
                "eligible keys from the approved v59/v58 manifests, 0 excluded keys. Upstream pin"
                "['kyhe/spec-first-geometry-tikz@7656a85f9dedd2338c310cf5c85f37064757f8bb']. Private canonical"
                "release"
                "open-athena/seed155-kyhe-spec-first-geometry-tikz@9eae2567bc20050b1a31f1023e4cd69a525223c1."
            ),
            "open-athena/seed155-kyhe-spec-first-geometry-tikz",
            "9eae2567bc20050b1a31f1023e4cd69a525223c1",
            16242,
            "e65f6148d5f28d67239edbb45e40a3609c67a0302e1450af1a5be1ed55facd94",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "piyushgupta53:english-to-latex-notation-sft",
            SourceOrigin.PIYUSHGUPTA53,
            "english-to-latex-notation-sft",
            None,
            None,
            "piyushgupta53:english-to-latex-notation-sft",
            "math-notation",
            ("agentic", "latex", "math"),
            (
                "Repaired seed-rollout agentic TaskSpecs for piyushgupta53:english-to-latex-notation-sft: 20,000"
                "distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys. Upstream pin"
                "['piyushgupta53/english-to-latex-notation-sft@9301953a5c7928b4a6cc34f1eb5ac580bf2228b9']."
                "Private canonical release"
                "open-athena/seed155-piyushgupta53-english-to-latex-notation-sft@dda21a1f3347ca6e4b0fb2a9eb49546a8a30a686."
            ),
            "open-athena/seed155-piyushgupta53-english-to-latex-notation-sft",
            "dda21a1f3347ca6e4b0fb2a9eb49546a8a30a686",
            20000,
            "b3d371f6a107bfb1af9454f1441e0d9ed7ee980bc613addd4cfc948463296c10",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "vinod-anbalagan:chart-reasoning-verified",
            SourceOrigin.VINOD_ANBALAGAN,
            "chart-reasoning-verified",
            None,
            None,
            "vinod-anbalagan/chart-reasoning-verified",
            "chart-reasoning",
            ("agentic", "vision", "chart"),
            (
                "Full upstream training split of vinod-anbalagan/chart-reasoning-verified converted to canonical"
                " TaskSpecs with the #155 repair: 6,883 upstream train rows, 6,883 published tasks, 0 dropped."
                " Upstream pin ['vinod-anbalagan/chart-reasoning-verified@05eaa0153e41abcdcc76879bbcc1f6b0db3e2f27']."
                " Private canonical release"
                "open-athena/seed155-vinod-anbalagan-chart-reasoning-verified-repair-2fb25f65@66b7f7e190e2df681472cc894bf616dbcb4285df."
            ),
            "open-athena/seed155-vinod-anbalagan-chart-reasoning-verified-repair-2fb25f65",
            "66b7f7e190e2df681472cc894bf616dbcb4285df",
            6883,
            "6cafb25541ce6e4be255eab9725445ddb95610376c89f986cbdbdb6cecc62f25",
            ["cc-by-4.0"],
            "Upstream source license: cc-by-4.0",
            version=FULL_TRAIN_VERSION,
        ),
    ]
