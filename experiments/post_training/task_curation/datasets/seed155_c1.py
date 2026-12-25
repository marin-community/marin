# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""#155 Batch C1 chat TaskSpec releases pinned on private open-athena datasets.

Each source imports a private release built from the approved #155 chat manifest's
distinct task keys under the canonical TaskSpec schema. License receipts quote the
license line on the pinned release card, recorded from the upstream source's license
declaration. The three SFT-only sources carry the ruling-70 ``rl``/``sft`` tags and
NoGrader tasks; Atlas Stage 3 records their stage-emitted ``grader-missing`` exclusion.
"""

from dataclasses import replace

from finestore.rl.curation import huggingface_dataset_url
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
RELEASE_VERSION = "2026.12.25.1"
RESOLVED_AT = "2026-12-25T12:30:00+00:00"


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
):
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
        build_path="Pinned #155 Batch C1 TaskSpec release",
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
            "Nvidia:Nemotron-SFT-Finance-Document-Grounded-Reasoning-v1",
            SourceOrigin.NVIDIA,
            "Nemotron-SFT-Finance-Document-Grounded-Reasoning-v1",
            None,
            None,
            "nvidia/Nemotron-SFT-Finance-Document-Grounded-Reasoning-v1",
            "finance-reasoning",
            ("rl", "sft", "single-turn", "finance", EXCLUDED_TAG),
            (
                "SFT-only NoGrader chat tasks for nvidia/Nemotron-SFT-Finance-Document-Grounded-Reasoning-v1:"
                " 20,000 approved keys from the #155 chat v69 manifest; Atlas Stage 3 records the stage-emitted"
                " grader-missing exclusion. Upstream pin"
                " ['nvidia/Nemotron-SFT-Finance-Document-Grounded-Reasoning-v1@292812d664c918bcd2e9103a4b17ed6883ae8458']."
                " Private canonical release"
                " open-athena/seed155-nvidia-nemotron-sft-finance-doc-grounded-reasoning-v1-repair-2fb25f65."
            ),
            "open-athena/seed155-nvidia-nemotron-sft-finance-doc-grounded-reasoning-v1-repair-2fb25f65",
            "f0926e6ce3d449c1ec750fb697e1f0191315cb53",
            20000,
            "b9364f787bc23e7ae9c65597ecc3315109f702c858698a8d0a0cabd46d52762e",
            ["openmdw-1.1"],
            "Upstream source license: openmdw-1.1",
        ),
        _release(
            "OpenMed:Medical-Reasoning-SFT-Qwen3-Next-80B",
            SourceOrigin.OPENMED,
            "Medical-Reasoning-SFT-Qwen3-Next-80B",
            None,
            None,
            "OpenMed/Medical-Reasoning-SFT-Qwen3-Next-80B",
            "medical-reasoning",
            ("rl", "sft", "single-turn", "medical", EXCLUDED_TAG),
            (
                "SFT-only NoGrader chat tasks for OpenMed/Medical-Reasoning-SFT-Qwen3-Next-80B: 20,000"
                " approved keys from the #155 chat v69 manifest; Atlas Stage 3 records the stage-emitted"
                " grader-missing exclusion. Upstream pin"
                " ['OpenMed/Medical-Reasoning-SFT-Qwen3-Next-80B@db51f6732de971c551ce6235a2c617ed8bc91a47']."
                " Private canonical release"
                " open-athena/seed155-openmed-medical-reasoning-sft-qwen3-next-80b-repair-2fb25f65."
            ),
            "open-athena/seed155-openmed-medical-reasoning-sft-qwen3-next-80b-repair-2fb25f65",
            "4f063ccd5d57ccbf49d715332f74c2a8bfbe8733",
            20000,
            "b2a44f9ec90f4ebb121cd1127e3b5a956c17f6429c30e51dfb5dec0d1ab6db1c",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "Nvidia:Nemotron-Math-Proofs-v3-RL",
            SourceOrigin.NVIDIA,
            "Nemotron-Math-Proofs-v3-RL",
            None,
            None,
            "nvidia/Nemotron-Math-Proofs-v3-RL",
            "math-proof",
            ("rlvr", "single-turn", "math", "proof"),
            (
                "Natural-language mathematical proof tasks for nvidia/Nemotron-Math-Proofs-v3-RL: 9,597"
                " approved keys from the #155 chat v69 manifest with verifyit judge graders. The measured 77.7%"
                " length-stop rate is a teacher-budget issue, not an Atlas admission blocker. Upstream pin"
                " ['nvidia/Nemotron-Math-Proofs-v3-RL@b42e1606f73a60afc1f53352ec1d2545ba8b492b']. Private"
                " canonical release"
                " open-athena/seed155-nvidia-nemotron-math-proofs-v3-rl-repair-2fb25f65."
            ),
            "open-athena/seed155-nvidia-nemotron-math-proofs-v3-rl-repair-2fb25f65",
            "a9f3c99ba790b0a6b5aa1a3379faba388907ddc0",
            9597,
            "905e1203405f0c77bab3e7100870abe890b387638692f3bbf1f72b4f7b5267fc",
            ["cc-by-4.0"],
            "license: cc-by-4.0",
        ),
        _release(
            "Nvidia:When2Call",
            SourceOrigin.NVIDIA,
            "When2Call",
            None,
            None,
            "nvidia/When2Call",
            "tool-use",
            ("rl", "sft", "single-turn", "tool-use", EXCLUDED_TAG),
            (
                "SFT-only NoGrader chat tasks for nvidia/When2Call: 20,000 approved keys from the #155 chat"
                " v69 manifest; Atlas Stage 3 records the stage-emitted grader-missing exclusion. Upstream pin"
                " ['nvidia/When2Call@0582f7749df63a96fdc3070932e83e72396ace53']. Private canonical release"
                " open-athena/seed155-nvidia-when2call-repair-2fb25f65."
            ),
            "open-athena/seed155-nvidia-when2call-repair-2fb25f65",
            "b3bca96d37935c55abf1475663baa3cc7b6d8a1f",
            20000,
            "358a617c180ec639bf3827fddd895cf5f342c05160e9cfd904795ff2dc46a58f",
            ["cc-by-4.0"],
            "Upstream source license: cc-by-4.0",
        ),
        _release(
            "wanglab:bioreason-pro-rl-reasoning-data",
            SourceOrigin.WANGLAB,
            "bioreason-pro-rl-reasoning-data",
            None,
            None,
            "wanglab/bioreason-pro-rl-reasoning-data",
            "biology-reasoning",
            ("rlvr", "single-turn", "biology", "protein", "judge"),
            (
                "Biology reasoning tasks for wanglab/bioreason-pro-rl-reasoning-data: 9,197 approved keys from"
                " the #155 chat v69 manifest, with the 36 empty-go_ids NoGrader rows omitted and 9,161"
                " grader-covered tasks published with verifyit judge reference graders. Upstream pin"
                " ['wanglab/bioreason-pro-rl-reasoning-data@4afefce8a57f1c4af696bd3c02f8a7cf911d6626']. Private"
                " canonical release"
                " open-athena/seed155-wanglab-bioreason-pro-rl-reasoning-data-repair-2fb25f65."
            ),
            "open-athena/seed155-wanglab-bioreason-pro-rl-reasoning-data-repair-2fb25f65",
            "d6912ed3cba6136f187db690a23f42592950e809",
            9161,
            "7441ed6a27a67c6b2b21d180718133808416ba1d3e45a4048b22982fdb258df8",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "ByteDance-Seed:DiscoX@fuzzed",
            SourceOrigin.BYTEDANCE_SEED,
            "DiscoX",
            None,
            "fuzzed",
            "ByteDance-Seed/DiscoX (fuzzed)",
            "translation",
            ("rlvr", "single-turn", "translation", "fuzzed", "judge"),
            (
                "Fuzzed discourse-level professional translation tasks for ByteDance-Seed/DiscoX (fuzzed):"
                " 259 published tasks from the 260-key #155 chat v69 queue (one prompt withheld by the export"
                " screen), with verifyit judge checklist graders. Upstream pin"
                " ['ByteDance-Seed/DiscoX@f6d3d51d0c37ed9052ff65e78bf6cd55b815c2aa+fuzzed:rdolmedo/synth-data@d1498ae96e77276766eb06f653e2a4a7b3d4d9ef']."
                " Private canonical release"
                " open-athena/seed155-bytedance-seed-discox-fuzzed-repair-2fb25f65."
            ),
            "open-athena/seed155-bytedance-seed-discox-fuzzed-repair-2fb25f65",
            "4c3cb10b945b23e1cd39cfb78814097a2137de5d",
            259,
            "24458ee22e80f50c10c80349a57364b1a2dcccff38be6a0a432a184cd5ff5fe4",
            ["cc-by-4.0"],
            "license: cc-by-4.0",
        ),
        _release(
            "abachaa:MEDEC@fuzzed",
            SourceOrigin.ABACHAA,
            "MEDEC",
            None,
            "fuzzed",
            "abachaa/MEDEC (fuzzed)",
            "medical-error-detection",
            ("rlvr", "single-turn", "medical", "fuzzed", "judge"),
            (
                "Fuzzed clinical medical-error-detection vignettes for abachaa/MEDEC (fuzzed): 28 approved"
                " tasks from the #155 chat v69 queue with verifyit judge checklist graders. Upstream pin"
                " ['abachaa/MEDEC@e9173f861b39706946b6a127394992c00535b1e3'] (CC-BY-4.0). Private canonical"
                " release open-athena/seed155-abachaa-medec-fuzzed-repair-2fb25f65."
            ),
            "open-athena/seed155-abachaa-medec-fuzzed-repair-2fb25f65",
            "cbdc83f33ca85b36a9a399cb8a52ffecd65248da",
            28,
            "e06cee9a77d12dc9f4298450720df98bf38f35946950f690fc296ce0cde41383",
            ["cc-by-4.0"],
            "license: cc-by-4.0",
        ),
    ]
