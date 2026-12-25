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
            "AI-Institute-BSC:SystemVerilog-RL-12k",
            SourceOrigin.AI_INSTITUTE_BSC,
            "SystemVerilog-RL-12k",
            None,
            None,
            "AI-Institute-BSC/SystemVerilog-RL-12k",
            "hardware-design",
            ("agentic", "systemverilog", "verilog"),
            (
                "Repaired seed-rollout agentic TaskSpecs for AI-Institute-BSC/SystemVerilog-RL-12k: 10,565"
                "distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys. Upstream pin"
                "['AI-Institute-BSC/SystemVerilog-RL-12k@68e44713d828dd25867b00303439c4f7044f6e5f']. Private"
                "canonical release"
                "open-athena/seed155-ai-institute-bsc-systemverilog-rl-12k@b5f6588373601819a98003602afc98be29fd0b2c."
            ),
            "open-athena/seed155-ai-institute-bsc-systemverilog-rl-12k",
            "b5f6588373601819a98003602afc98be29fd0b2c",
            10565,
            "8d4161c4033bf8a5ea3e2bd5a355d8bb74251136588c5e2d67a086e95c54d269",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "TaskTrove:laion__nemotron-gym-instruction-following-citation-v2",
            SourceOrigin.TASKTROVE,
            "laion__nemotron-gym-instruction-following-citation-v2",
            None,
            None,
            "TaskTrove:laion__nemotron-gym-instruction-following-citation-v2",
            "instruction-following",
            ("agentic", "instruction-following"),
            (
                "Repaired seed-rollout agentic TaskSpecs for"
                "TaskTrove:laion__nemotron-gym-instruction-following-citation-v2: 9,033 distinct eligible keys"
                "from the approved v59/v58 manifests, 0 excluded keys. Upstream pin"
                "['open-thoughts/TaskTrove@02923004846e4e73862c20962f823a6d05100e7a']. Private canonical release"
                "open-athena/seed155-tasktrove-laion-nemotron-gym-instruction-following-citation-v2@3fe864c221ffe2279f794390e64f73bb229363d1."
            ),
            "open-athena/seed155-tasktrove-laion-nemotron-gym-instruction-following-citation-v2",
            "3fe864c221ffe2279f794390e64f73bb229363d1",
            9033,
            "6649bf90c0957380cf627e30a7d7ef0c0e4331344acf00a970237885fb5aedda",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "TaskTrove:laion__nemotron-gym-instruction-following-freeform-v2",
            SourceOrigin.TASKTROVE,
            "laion__nemotron-gym-instruction-following-freeform-v2",
            None,
            None,
            "TaskTrove:laion__nemotron-gym-instruction-following-freeform-v2",
            "instruction-following",
            ("agentic", "instruction-following"),
            (
                "Repaired seed-rollout agentic TaskSpecs for"
                "TaskTrove:laion__nemotron-gym-instruction-following-freeform-v2: 8,869 distinct eligible keys"
                "from the approved v59/v58 manifests, 0 excluded keys. Upstream pin"
                "['open-thoughts/TaskTrove@02923004846e4e73862c20962f823a6d05100e7a']. Private canonical release"
                "open-athena/seed155-tasktrove-laion-nemotron-gym-instruction-following-freeform-v2@e1ce6767a1c9700e1e21b7af9abec76b148410ff."
            ),
            "open-athena/seed155-tasktrove-laion-nemotron-gym-instruction-following-freeform-v2",
            "e1ce6767a1c9700e1e21b7af9abec76b148410ff",
            8869,
            "83c83a43037499ff8fc6183fc780fb2be54ecb1cba0b944b0ff7bf364aa49cce",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "TaskTrove:laion__toolscale-v4",
            SourceOrigin.TASKTROVE,
            "laion__toolscale-v4",
            None,
            None,
            "TaskTrove:laion__toolscale-v4",
            "tool-use",
            ("agentic", "tool-use"),
            (
                "Repaired seed-rollout agentic TaskSpecs for TaskTrove:laion__toolscale-v4: 4,048 distinct"
                "eligible keys from the approved v59/v58 manifests, 0 excluded keys. Upstream pin"
                "['open-thoughts/TaskTrove@02923004846e4e73862c20962f823a6d05100e7a']. Private canonical release"
                "open-athena/seed155-tasktrove-laion-toolscale-v4@194a6006e8d38c0405a7bd0a0d7bb5e618f91b51."
            ),
            "open-athena/seed155-tasktrove-laion-toolscale-v4",
            "194a6006e8d38c0405a7bd0a0d7bb5e618f91b51",
            4048,
            "73095c4935a620c8c8d43b41e3d6591a883d7e6310717829377c794f98bb8f54",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "Nvidia:Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1",
            SourceOrigin.NVIDIA,
            "Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1",
            None,
            None,
            "nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1",
            "tool-use",
            ("agentic", "tool-use", "conversational"),
            (
                "Repaired seed-rollout agentic TaskSpecs for"
                "nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1: 20,000 distinct eligible keys from"
                "the approved v59/v58 manifests, 0 excluded keys. Upstream pin"
                "['nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1@9715a833ae2de4863e321067211f25efe42f6ebe']."
                "Private canonical release"
                "open-athena/seed155-nvidia-nemotron-rl-agentic-conversational-tool-use-seed-v1@c3876887ed3625e9146d89f91c48044d23d13795."
            ),
            "open-athena/seed155-nvidia-nemotron-rl-agentic-conversational-tool-use-seed-v1",
            "c3876887ed3625e9146d89f91c48044d23d13795",
            20000,
            "bc8e9a3285778dddb55e9266250fa928f275020eb8a639252f930d0c15f524f7",
            ["openmdw-1.1"],
            "Upstream source license: openmdw-1.1",
        ),
        _release(
            "sagawa:ZINC-canonicalized",
            SourceOrigin.SAGAWA,
            "ZINC-canonicalized",
            None,
            None,
            "sagawa/ZINC-canonicalized",
            "chemistry",
            ("agentic", "chemistry", "smiles"),
            (
                "Repaired seed-rollout agentic TaskSpecs for sagawa/ZINC-canonicalized: 20,000 distinct eligible"
                "keys from the approved v59/v58 manifests, 0 excluded keys. Upstream pin"
                "['sagawa/ZINC-canonicalized@5497e797c551617bc1d94a859e4f3429f3d0b32d']. Private canonical"
                "release open-athena/seed155-sagawa-zinc-canonicalized@cd42695a6636f350d08beccad159cf77a86f3023."
            ),
            "open-athena/seed155-sagawa-zinc-canonicalized",
            "cd42695a6636f350d08beccad159cf77a86f3023",
            20000,
            "2128106478001b8fd2c9dda5608d00b0276414c1787407564fa1b0d6d1ebbda4",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
    ]
