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
            "ByteDance-Seed:BeyondAIME@fuzzed",
            SourceOrigin.BYTEDANCE_SEED,
            "BeyondAIME",
            None,
            "fuzzed",
            "ByteDance-Seed/BeyondAIME (fuzzed)",
            "math-answer",
            ("agentic", "math", "fuzzed"),
            (
                "Repaired seed-rollout agentic TaskSpecs for ByteDance-Seed/BeyondAIME (fuzzed): 56 distinct"
                "eligible keys from the approved v59/v58 manifests, 0 excluded keys. Upstream pin"
                "['ByteDance-Seed/BeyondAIME@c705198ae1043810b1e1693bd879250b51a7a523+fuzzed:rdolmedo/synth-data@d1498ae96e77276766eb06f653e2a4a7b3d4d9ef']."
                "Private canonical release"
                "open-athena/seed155-bytedance-seed-beyondaime-fuzzed@b345a5d03f1795ffc5563e1623f8c5fd9cb5669f."
            ),
            "open-athena/seed155-bytedance-seed-beyondaime-fuzzed",
            "b345a5d03f1795ffc5563e1623f8c5fd9cb5669f",
            56,
            "49c72a863da04cae85f23cb8323bbe9b77a456384f83c35a719f5c7c23c6fd64",
            ["cc0-1.0"],
            "Upstream source license: cc0-1.0",
        ),
        _release(
            "PrincetonPLI:Goedel-Prover-V3-train/v3-repaired",
            SourceOrigin.PRINCETON_PLI,
            "Goedel-Prover-V3-train",
            "v3-repaired",
            None,
            "Goedel v3",
            "math-proof",
            ("agentic", "lean", "theorem-proving"),
            (
                "Repaired seed-rollout agentic TaskSpecs for Goedel v3: 209 distinct eligible keys from the"
                "approved v59/v58 manifests, 0 excluded keys. Upstream pin"
                "['PrincetonPLI/Goedel-Prover-V3-train@2205e193110016515f81a5a799e2526910159add']. Private"
                "canonical release open-athena/seed155-goedel-v3@b6860f421c145ce82261f48f7f99ba1fee1a35e4."
            ),
            "open-athena/seed155-goedel-v3",
            "b6860f421c145ce82261f48f7f99ba1fee1a35e4",
            209,
            "835fed8e2817a8099a7d8d9b232862e54fd19dcd7d17bd1f9da76a33e67473d9",
            ["cc-by-sa-4.0"],
            "Upstream source license: cc-by-sa-4.0",
        ),
        _release(
            "GoedelLM:RL_dataset_V2/lean4_completion",
            SourceOrigin.GOEDEL_LM,
            "RL_dataset_V2",
            "lean4_completion",
            None,
            "GoedelLM:RL_dataset_V2/lean4_completion",
            "math-proof",
            ("agentic", "lean", "theorem-proving"),
            (
                "Repaired seed-rollout agentic TaskSpecs for GoedelLM:RL_dataset_V2/lean4_completion: 19,969"
                "distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys. Upstream pin"
                "['Goedel-LM/RL_dataset_V2@5c99dce377f387bd271d726f205e69380b792a9d']. Private canonical release"
                "open-athena/seed155-goedellm-rl-dataset-v2-lean4-completion@bef7035246fba066bf8a5b7a9e062b9c58aaaeb9."
            ),
            "open-athena/seed155-goedellm-rl-dataset-v2-lean4-completion",
            "bef7035246fba066bf8a5b7a9e062b9c58aaaeb9",
            19969,
            "1276c1976f17248db663d7dd1df04096098f01fcbebfe8a15d35d23cbbbee8a3",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "GoedelLM:RL_dataset_V2/lean4_revision",
            SourceOrigin.GOEDEL_LM,
            "RL_dataset_V2",
            "lean4_revision",
            None,
            "GoedelLM:RL_dataset_V2/lean4_revision",
            "math-proof",
            ("agentic", "lean", "theorem-proving"),
            (
                "Repaired seed-rollout agentic TaskSpecs for GoedelLM:RL_dataset_V2/lean4_revision: 19,971"
                "distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys. Upstream pin"
                "['Goedel-LM/RL_dataset_V2@5c99dce377f387bd271d726f205e69380b792a9d']. Private canonical release"
                "open-athena/seed155-goedellm-rl-dataset-v2-lean4-revision@29a8ce441e284684790569f93279c46e4287fde9."
            ),
            "open-athena/seed155-goedellm-rl-dataset-v2-lean4-revision",
            "29a8ce441e284684790569f93279c46e4287fde9",
            19971,
            "fd6b633e442c578086ceadcb002d8a96288c94c03f90d009d74972cb7f89053e",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "Tiger-lab:WebInstruct-verified",
            SourceOrigin.TIGER_LAB,
            "WebInstruct-verified",
            None,
            None,
            "TIGER-Lab/WebInstruct-verified",
            "instruction-following",
            ("agentic", "math", "instruction-following"),
            (
                "Repaired seed-rollout agentic TaskSpecs for TIGER-Lab/WebInstruct-verified: 19,881 distinct"
                "eligible keys from the approved v59/v58 manifests, 0 excluded keys. Upstream pin"
                "['TIGER-Lab/WebInstruct-verified@3e8a350b3a935d68fe70bdf379692500abc9ff51']. Private canonical"
                "release"
                "open-athena/seed155-tiger-lab-webinstruct-verified@cbaf09eee6238049d453035426d13c8da71b1c65."
            ),
            "open-athena/seed155-tiger-lab-webinstruct-verified",
            "cbaf09eee6238049d453035426d13c8da71b1c65",
            19881,
            "5de902d2e352a496e8c71fd3853c3442beea9263f90a5c2220b6b7719f52924a",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "marcusm117:ProofNet-Verified@fuzzed",
            SourceOrigin.MARCUSM117,
            "ProofNet-Verified",
            None,
            "fuzzed",
            "marcusm117:ProofNet-Verified (fuzzed)",
            "math-proof",
            ("agentic", "lean", "theorem-proving", "fuzzed"),
            (
                "Repaired seed-rollout agentic TaskSpecs for marcusm117:ProofNet-Verified (fuzzed): 69 distinct"
                "eligible keys from the approved v59/v58 manifests, 0 excluded keys. Upstream pin"
                "['marcusm117/ProofNet-Verified@08d4c516eb92d2c1442612a1e5afd5d25d86f4e4+fuzzed:rdolmedo/synth-data@d1498ae96e77276766eb06f653e2a4a7b3d4d9ef']."
                "Private canonical release"
                "open-athena/seed155-marcusm117-proofnet-verified-fuzzed@8d6acf38418b5ad6473fa09c41b5cb5e6af02213."
            ),
            "open-athena/seed155-marcusm117-proofnet-verified-fuzzed",
            "8d6acf38418b5ad6473fa09c41b5cb5e6af02213",
            69,
            "aff1be81cf267db22309c56ddb082a3fd040ef0b35f8fb40073ddcb8df8813c2",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "project-numina:Kimina-Prover-Promptset",
            SourceOrigin.PROJECT_NUMINA,
            "Kimina-Prover-Promptset",
            None,
            None,
            "project-numina/Kimina-Prover-Promptset",
            "math-proof",
            ("agentic", "lean", "theorem-proving"),
            (
                "Repaired seed-rollout agentic TaskSpecs for project-numina/Kimina-Prover-Promptset: 19,789"
                "distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys. Upstream pin"
                "['project-numina/Kimina-Prover-Promptset@3009c548d90160d0f5e963d72238610c6732f812']. Private"
                "canonical release"
                "open-athena/seed155-project-numina-kimina-prover-promptset@79cc361cd34b71518fbabb4e48e7f1c19925c84f."
            ),
            "open-athena/seed155-project-numina-kimina-prover-promptset",
            "79cc361cd34b71518fbabb4e48e7f1c19925c84f",
            19789,
            "52c5572276bf61d74ac805ca8ed277288cde7792bba31c9b9e27026ba6063a20",
            [],
            "Upstream source license: none declared at the pinned upstream card",
        ),
    ]
