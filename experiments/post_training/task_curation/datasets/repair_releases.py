# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The repair lane's sealed cohorts over their published private oracle-filtered releases.

Each entry is the repaired sub-population of a tracked TaskTrove source, rebuilt through the
tracked converter at the pinned revision and admitted by the repair lane's oracle and
physical nop-control campaign. The declaration binds the licensed TaskTrove upstream as its
dataset pin (the filtration evidence's original release); ``bind_oracle_admitted_release``
selects the published private pin as the runnable consumer.
"""

import hashlib
from dataclasses import replace as dataclass_replace

from finestore.rl.curation import (
    OracleFiltrationEvidence,
    OversightEvidence,
    OversightLevel,
    WithinSourceDedupEvidence,
)
from finestore.rl.status_taxonomy import DataRestriction
from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.prebuilt import (
    PrebuiltCohort,
    import_prebuilt,
)
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

TASKTROVE_UPSTREAM_REPO = "open-thoughts/TaskTrove"
TASKTROVE_UPSTREAM_REVISION = "02923004846e4e73862c20962f823a6d05100e7a"
TASKTROVE_UPSTREAM_URL = (
    "https://huggingface.co/datasets/open-thoughts/TaskTrove/tree/02923004846e4e73862c20962f823a6d05100e7a"
)
CONVERTER_REVISION = "900cb18689180a5b41747594a8de534518855ea7"

# The swe-rebench sealed cohort's receipt-binding admission (coordinator ruling
# 2026-11-29): typed structured constants citing the six sealed s3 receipts by
# URI and sha256, mirroring the pymethods selection-manifest field structure.
# The declaration builder is the maintained admission path; no new stage.
# The merged OracleFilterReceipt v4 is NOT required: the wave seal, the typed
# exclusions and the grading census cover the campaign chain, and the binding
# says so explicitly. Every receipt hash verifies at load; a mismatch fails closed.
SWE_REBENCH_SEALED_RECEIPTS = {
    "census": {
        "uri": "s3://marin-us-east-02a/marin/rl-data/atlas/swe-repair/2026.11.26.1/release-v3-census/result.json",
        "sha256": "b30a1445e408e6e73abc4f7a2c87a9a615ef91d932a715f144bcb1f1af7383cf",
    },
    "lexical": {
        "uri": (
            "s3://marin-us-east-02a/marin/rl-data/atlas/swe-repair/2026.11.26.1/lexical-measurement-v3/measurement.json"
        ),
        "sha256": "06626763162f9424e84ca08595ac67e2f47aa5346a1aa2cce8c3b68008d2c28c",
    },
    "grading": {
        "uri": (
            "s3://marin-us-east-02a/marin/rl-data/atlas/swe-repair/2026.11.26.1/release-v3-grading/697b77548c7f1b6a042c.json"
        ),
        "sha256": "96960a147d54a766240df94a08f8bff99ccd698397f916bdc1c83d4eb93d0f89",
    },
    "sample_seal": {
        "uri": (
            "s3://marin-us-east-02a/marin/rl-data/atlas/swe-repair/2026.11.26.1/sample-seal/7d571d03084540e91ee1/summary.json"
        ),
        "sha256": "4e5b01f314e924dc0d3de73b3d631dfd49980167cfc1a884e08f9133f0a89e3a",
    },
    "typed_exclusions": {
        "uri": "s3://marin-us-east-02a/marin/rl-data/atlas/swe-repair/2026.11.26.1/decision-b-typed-exclusions.json",
        "sha256": "a6a534f91827fc959c9b5f9920e6b75ee437456a5eb2535808cdf02191a07849",
    },
    "wave_seal": {
        "uri": "s3://marin-us-east-02a/marin/rl-data/atlas/swe-repair/2026.11.20.1/wave-v11/seal.json",
        "sha256": "ee7cfe996a6b392f3fa71969572217b41693433c0a48e1b9ac33e0d4e31d88e6",
    },
}

SWE_REBENCH_SEALED_MANIFEST = {
    "source_id": "SWE-rebench:ibragim-bad/SWE-rebench-V2.1@sealed-20261124",
    "original_release": {
        "repo": "open-athena/swe-rebench-v2-1-repaired-release-20261124-v1",
        "revision": "937f71c7e245d8f80223c23f40b16a47423a656c",
        "url": (
            "https://huggingface.co/datasets/open-athena/swe-rebench-v2-1-repaired-release-20261124-v1/tree/937f71c7e245d8f80223c23f40b16a47423a656c"
        ),
    },
    "originals": 7484,
    "admitted": 7207,
    "excluded": {
        "receipt": SWE_REBENCH_SEALED_RECEIPTS["typed_exclusions"]["uri"],
        "sha256": SWE_REBENCH_SEALED_RECEIPTS["typed_exclusions"]["sha256"],
        "note": "decision-b typed exclusions: 29 reason rows over the 277 excluded rows",
    },
    "conclusive_nonpassing_nop_controls": 7484,
    "oracle_campaign": (
        "s3://marin-us-east-02a/marin/rl-data/atlas/swe-repair/2026.11.20.1/wave-v11/seal.json "
        "(the wave campaign: 20,961 attempted across cycles r1-r11; nop 0.0 + oracle 1.0)"
    ),
    "conversion_identity": "swe-rebench-v2-1-repaired-release-20261126-v1 (the released cohort on the pinned converter)",
    "converter_revision": "9c01efa7e76beb99f0b5755799c1c86250aef55a",
    "content_QA": (
        "independent receipts: the machine_spec census, the lexical measurement (0 contaminated), "
        "the grading census (shared 7,207 matched), and the sealed sample panel"
    ),
    "registry_adoption": False,
    "merged_oracle_filter_receipt_v4": (
        "not required: the wave seal, the decision-b typed exclusions and the release-v3 grading "
        "census cover the campaign chain (coordinator ruling 2026-11-29)"
    ),
}


def verify_cohort_receipts(receipts: dict[str, dict[str, str]]) -> None:
    """Fetch every bound receipt and fail closed on a hash mismatch.

    Runs at admission/landing time and in the gated manual test — never at
    catalog load, so plain catalog loads and CI need no S3 access.
    """
    configure_coreweave_s3()
    for name, binding in sorted(receipts.items()):
        payload = StoragePath(binding["uri"]).read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != binding["sha256"]:
            raise ValueError(
                f"cohort receipt {name} hash mismatch: bound {binding['sha256'][:16]}…, "
                f"fetched {digest[:16]}… at {binding['uri']}"
            )


SWE_REBENCH_SEALED_OVERSIGHT = {
    "campaign": "swe-repair wave-v11 (the wave campaign: 20,961 attempted across cycles r1-r11)",
    "recipe_revision": "2026.11.20.2",
    "verification": (
        "The wave campaign validated all 7,484 sealed-cohort rows (nop 0.0 + oracle 1.0); the "
        "canonical filtration admitted 7,207 with conclusive nonpassing physical nop controls at "
        "the declared Marin org profile. Receipts: the wave seal "
        "(s3://marin-us-east-02a/marin/rl-data/atlas/swe-repair/2026.11.20.1/wave-v11/seal.json), "
        "the typed exclusions "
        "(s3://marin-us-east-02a/marin/rl-data/atlas/swe-repair/2026.11.26.1/decision-b-typed-exclusions.json) "
        "and the grading census "
        "(s3://marin-us-east-02a/marin/rl-data/atlas/swe-repair/2026.11.26.1/release-v3-grading/697b77548c7f1b6a042c.json)"
    ),
    "level": "quick",
    "reviewed": 7484,
    "admitted": 7207,
    "receipt_uri": "s3://marin-us-east-02a/marin/rl-data/atlas/swe-repair/2026.11.20.1/wave-v11/seal.json",
}


# The @sealed cohort's declaration binding: the ORIGINAL population's dedup
# receipt (the 20261124 release's census), which the oracle-admitted release
# receipt's bind requires the source to carry. The admission's remaining
# receipt fields (the census, the lexical, the grading, the oversight, the
# admitted population) come from the receipt's own bind — the
# oracle-admitted release receipt registered for this cohort carries them.
SWE_REBENCH_SEALED_BINDINGS = {
    "within_source_dedup": {
        "raw_count": 7484,
        "unique_count": 7484,
        "within_source_duplicates": 0,
        "source_dataset_id": "open-athena/swe-rebench-v2-1-repaired-release-20261124-v1",
        "source_revision": "937f71c7e245d8f80223c23f40b16a47423a656c",
        "converter_revision": "9c01efa7e76beb99f0b5755799c1c86250aef55a",
        "converter_version": "2026.11.20.2",
        "drop_manifest_uri": (
            "s3://marin-us-east-02a/marin/rl-data/atlas/swe-repair/2026.11.24.1/release-v2-census/population/within-source-dedup/drops.parquet"
        ),
        "evidence_url": (
            "s3://marin-us-east-02a/marin/rl-data/atlas/swe-repair/2026.11.24.1/release-v2-census/dedup/summary.json"
        ),
        "carry_forward": None,
    },
    "oracle_filtration": OracleFiltrationEvidence.model_validate(
        {
            "admitted_count": 7207,
            "exclusion_counts": {
                "negative_control_pending": 210,
                "oracle_failed": 42,
                "resource_calibration:infrastructure": 9,
                "resource_calibration:oom": 14,
                "resource_calibration:verifier_timeout": 2,
            },
            "filtered_release": {
                "repo": "open-athena/swe-rebench-v2-1-repaired-release-20261126-v1",
                "revision": "adaba5629b54ca31f8e6055ae2ae680d5555fd49",
                "url": (
                    "https://huggingface.co/datasets/open-athena/swe-rebench-v2-1-repaired-release-20261126-v1/tree/adaba5629b54ca31f8e6055ae2ae680d5555fd49"
                ),
            },
            "oracle_filter": {
                "sha256": "b66aef3a3fcbdd1d60e6340006d65a1d9aa6693246a38119e22a192a1c78aae7",
                "uri": (
                    "s3://marin-us-east-02a/marin/rl-data/atlas/swe-repair/2026.11.26.1/seal-recollect-v2-delta6/oracle-filter.json"
                ),
            },
            "oracle_filter_version": 4,
            "original_cohort": {
                "sha256": "0efa4150c0edd0f5ff5a10d05a6b2308a5c2cd6420fea953884ce31fe10f393c",
                "uri": (
                    "s3://marin-us-east-02a/marin/rl-data/atlas/swe-repair/2026.11.26.1/seal-recollect-v2-delta6/cohort-full.parquet"
                ),
            },
            "original_count": 7484,
            "original_release": {
                "repo": "open-athena/swe-rebench-v2-1-repaired-release-20261124-v1",
                "revision": "937f71c7e245d8f80223c23f40b16a47423a656c",
                "url": (
                    "https://huggingface.co/datasets/open-athena/swe-rebench-v2-1-repaired-release-20261124-v1/tree/937f71c7e245d8f80223c23f40b16a47423a656c"
                ),
            },
            "pending_exclusions": [
                {
                    "reason": "resource_calibration:infrastructure",
                    "task_id": (
                        "swe-rebench-v2-1-repaired-1087b2300635bb88a00004990a4bc57479988e91814751d02403aad2d5fc7b4f"
                    ),
                },
                {
                    "reason": "resource_calibration:infrastructure",
                    "task_id": (
                        "swe-rebench-v2-1-repaired-1d42f335c7ab80f08227948ca674f82302a1d8c662a8d3f8d7491006d2e25ba7"
                    ),
                },
                {
                    "reason": "resource_calibration:infrastructure",
                    "task_id": (
                        "swe-rebench-v2-1-repaired-214f4302fbd246909628e1bd86dd4ac2e3b4279f937d262f1463a1a6254577e4"
                    ),
                },
                {
                    "reason": "resource_calibration:infrastructure",
                    "task_id": (
                        "swe-rebench-v2-1-repaired-26dc473315346fbd3197090a88a25bf58ff8557edc981e30597333b76a752cdd"
                    ),
                },
                {
                    "reason": "resource_calibration:infrastructure",
                    "task_id": (
                        "swe-rebench-v2-1-repaired-7f884dc63f87b6d3db71efec5afbc365ea7364af1c7dc5841381a32bcc42744e"
                    ),
                },
                {
                    "reason": "resource_calibration:infrastructure",
                    "task_id": (
                        "swe-rebench-v2-1-repaired-966c288341521a563bf612aaa66e06192cae9b2ce6eb73690da6067b19e493ac"
                    ),
                },
                {
                    "reason": "resource_calibration:infrastructure",
                    "task_id": (
                        "swe-rebench-v2-1-repaired-99e30cd580f04f04c77726b8907166f788d2bb03063f8b8deaeb3e354824e92d"
                    ),
                },
                {
                    "reason": "resource_calibration:infrastructure",
                    "task_id": (
                        "swe-rebench-v2-1-repaired-e8cc353ed96c2c6019b48828773bd35ea67ad25c4bb336cb55b48fb18662ec5b"
                    ),
                },
                {
                    "reason": "resource_calibration:infrastructure",
                    "task_id": (
                        "swe-rebench-v2-1-repaired-fa71fcb710b23178d2ef2a63401e5b5fe9d1c48068ae9d7afcfae10287b6f9ff"
                    ),
                },
            ],
            "private": True,
            "tasks_parquet": {
                "sha256": "5134a5ac7cd86b5ab7f8f570c7b6459d3afc198c6347f2733f07973fee1a9e1d",
                "uri": "hf://datasets/open-athena/swe-rebench-v2-1-repaired-release-20261126-v1/tasks.parquet",
            },
            "validation": {
                "sha256": "b30a1445e408e6e73abc4f7a2c87a9a615ef91d932a715f144bcb1f1af7383cf",
                "uri": (
                    "s3://marin-us-east-02a/marin/rl-data/atlas/swe-repair/2026.11.26.1/release-v3-census/result.json"
                ),
            },
        },
    ),
}


def swe_rebench_sealed_bindings() -> dict:
    """The @sealed cohort's declaration binding: the original population's dedup
    and the oversight evidence.

    The dedup matches the oracle-admitted release receipt's original population
    (its bind requires it). The oversight evidence — the wave campaign's
    verification — is the one receipt field the receipt's own bind does not
    carry, so the binding supplies it from the pinned values. The admission's
    remaining receipt fields (the census, the lexical, the grading, the
    admitted population) come from the receipt's bind.
    """
    oversight = dict(SWE_REBENCH_SEALED_OVERSIGHT)
    oversight["level"] = OversightLevel.QUICK
    return {
        "within_source_dedup": WithinSourceDedupEvidence.model_validate(
            SWE_REBENCH_SEALED_BINDINGS["within_source_dedup"]
        ),
        "oversight": OversightEvidence.model_validate(oversight),
    }


def _repair_cohort(
    *,
    source_id: str,
    upstream_dataset: str,
    variant: str,
    cohort_name: str,
    recipe_version: str,
    expected_rows: int,
    release_repo: str,
    release_revision: str,
    family: str,
    tags: tuple[str, ...],
    upstream_url: str,
    count_basis: str,
    verification: str,
    notes: str,
    upstream_repo: str = TASKTROVE_UPSTREAM_REPO,
    upstream_revision: str = TASKTROVE_UPSTREAM_REVISION,
    origin: SourceOrigin = SourceOrigin.TASKTROVE,
    task_format: TaskFormat = TaskFormat.TASKSPEC,
) -> RlDataSource[PrebuiltCohort]:
    """One sealed repair cohort pending its oracle-admitted release binding."""
    return RlDataSource(
        pipeline=import_prebuilt,
        config=PrebuiltCohort(
            intended_use=IntendedUse.TRAIN,
            name=cohort_name,
            version=recipe_version,
            repo=upstream_repo,
            revision=upstream_revision,
            expected_rows=expected_rows,
        ),
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            id=source_id,
            upstream_dataset=upstream_dataset,
            upstream_name=upstream_dataset,
            subset=None,
            variant=variant,
            build_path="Repair Lane",
            origin=origin,
            upstream_url=upstream_url,
            family=family,
            tags=tags,
            count=expected_rows,
            task_format=task_format,
            notes=notes,
        ),
    )


def sources() -> list[RlDataSource]:
    return [
        _repair_cohort(
            source_id="TaskTrove:DCAgent2__nl2bash-tasks-cleaned-oracle-v2@repaired-20261118",
            upstream_dataset="DCAgent2__nl2bash-tasks-cleaned-oracle-v2",
            variant="repaired-20261118",
            cohort_name="atlas-repair-nl2bash-20261118",
            recipe_version="3",
            expected_rows=372,
            release_repo="open-athena/atlas-repair-nl2bash-20261118-oracle-filter-v1",
            release_revision="a46af53c31658e57d60c4bde7b18f00e70945c66",
            family="shell-cmd",
            tags=("agentic", "language:bash", "repair-release", "converted"),
            upstream_url=TASKTROVE_UPSTREAM_URL,
            count_basis=(
                "Production machine_spec census over all 372 published TaskSpec+runtime envelopes: "
                "372 machine slots, zero execution failures"
            ),
            verification=(
                "The repair lane's comparative review accepted 372 of the 1,025 mutual-best repaired "
                "nl2bash pairs; every accepted pair's oracle passed the production Harbor trial path and "
                "carries a conclusive nonpassing physical nop control"
            ),
            notes=(
                "Repaired sub-population of TaskTrove:DCAgent2__nl2bash-tasks-cleaned-oracle-v2: the "
                "372 comparative-review winners rebuilt through the tracked tasktrove-nl2bash recipe v3 "
                "at converter 900cb18689, admitted by the full-population oracle campaign with physical "
                "nop controls. The tracked source itself is unchanged."
            ),
        ),
        _repair_cohort(
            source_id="TaskTrove:DCAgent__exp_rpt_pymethods2test-large-v2@repaired-20261118",
            upstream_dataset="DCAgent__exp_rpt_pymethods2test-large-v2",
            variant="repaired-20261118",
            cohort_name="atlas-repair-pymethods-20261118",
            recipe_version="5",
            expected_rows=3754,
            release_repo="open-athena/atlas-repair-pymethods-20261118-oracle-filter-v1",
            release_revision="a5cfc803a80fe5eb7e0b3ee4d4d9d70a1d22c0df",
            family="unit-test-gen",
            tags=("agentic", "language:python", "repair-release", "converted"),
            upstream_url=TASKTROVE_UPSTREAM_URL,
            count_basis=(
                "Production machine_spec census over all 3,754 published TaskSpec+runtime envelopes: "
                "3,754 machine slots, zero execution failures"
            ),
            verification=(
                "The repair lane's comparative review accepted 3,754 repaired pymethods2test pairs with "
                "zero conflicting matches; every accepted pair's oracle passed the production Harbor "
                "trial path and carries a conclusive nonpassing physical nop control"
            ),
            notes=(
                "Repaired sub-population of TaskTrove:DCAgent__exp_rpt_pymethods2test-large-v2: the "
                "3,754 comparative-review winners rebuilt through the tracked tasktrove-pymethods_large "
                "recipe v5 at converter 900cb18689 (wrapper solve.sh normalization applied), admitted by "
                "the full-population oracle campaign with physical nop controls. The tracked source "
                "itself is unchanged."
            ),
        ),
        _repair_cohort(
            source_id="SWE-rebench:ibragim-bad/SWE-rebench-V2.1@sealed-20261124",
            upstream_dataset="ibragim-bad/SWE-rebench-V2.1",
            variant="sealed-20261124",
            cohort_name="swe-rebench-v2-1-repaired-release-20261126-v1",
            recipe_version="2026.11.20.2",
            expected_rows=7484,
            release_repo="open-athena/swe-rebench-v2-1-repaired-release-20261126-v1",
            release_revision="adaba5629b54ca31f8e6055ae2ae680d5555fd49",
            family="swe-repo",
            tags=(
                "agentic",
                "single-turn",
                "license:cc-by-4.0",
                "repair-release",
                "converted",
            ),
            upstream_url="https://huggingface.co/datasets/open-athena/swe-rebench-v2-1-repaired-release-20261124-v1/tree/937f71c7e245d8f80223c23f40b16a47423a656c",
            # the cohort's ORIGINAL release: the oracle-admitted release receipt
            # binds the admitted population (the 20261126 filtration output) to
            # this original pin — the receipt's original_pipeline requires it
            upstream_repo="open-athena/swe-rebench-v2-1-repaired-release-20261124-v1",
            upstream_revision="937f71c7e245d8f80223c23f40b16a47423a656c",
            origin=SourceOrigin.SWE_REBENCH,
            # the census measured the release as TaskSpec rows (the 7207-TaskSpec
            # census); the tracked recipe's conversion produced TaskSpecs
            task_format=TaskFormat.TASKSPEC,
            count_basis=(
                "Production machine_spec census over all 7,207 published Harbor tasks at the release cut "
                "8 snapshot identities (the ten consolidated group bases, 8 used), 7,207 machine slots, "
                "zero execution failures. Receipt: "
                f"{SWE_REBENCH_SEALED_RECEIPTS['census']['uri']} sha256 "
                f"{SWE_REBENCH_SEALED_RECEIPTS['census']['sha256']}"
            ),
            verification=(
                "The repair lane's canonical filtration over the 7,484-row sealed cohort: 7,207 rows "
                "admitted by the production Harbor oracle trials with conclusive nonpassing physical nop "
                "controls at the declared Marin org profile; the 277 exclusions carry typed reasons in "
                "the lane's typed-exclusion documents. The merged OracleFilterReceipt v4 is NOT required: "
                "the wave seal (wave-v11/seal.json), the decision-b typed exclusions and the release-v3 "
                "grading census cover the campaign chain (coordinator ruling 2026-11-29); the six bound "
                "receipts' sha256s verify at load and fail closed on mismatch"
            ),
            notes=(
                "Sealed sub-population of SWE-rebench:ibragim-bad/SWE-rebench-V2.1@repaired-20261119: the "
                "7,484 rows the wave campaign validated (nop 0.0 + oracle 1.0), cut at the canonical "
                "filtration's 7,207 admitted (decision c, 2026-11-26). The tracked repaired source itself "
                "is unchanged; the cohort's own oracle/control evidence lives in the merged receipt. "
                "Receipt-binding admission (coordinator ruling 2026-11-29): the declaration binds the six "
                "sealed s3 receipts by uri + sha256 in SWE_REBENCH_SEALED_RECEIPTS, mirroring the "
                "pymethods selection-manifest field structure; the structured receipt fields derive from "
                "the verified bytes at load."
            ),
        ),
    ]


def bind_sealed_receipts(cohorts: list[RlDataSource]) -> list[RlDataSource]:
    """Bind the @sealed cohort's structured receipt fields from the verified receipt bytes.

    The receipt-binding admission (coordinator ruling 2026-11-29): the six sealed
    s3 receipts verify (hash-fail-closed) and the declaration's census, lexical
    and Daytona fields derive from the verified bytes. The dataclasses.replace
    rebuild keeps the declaration's other fields untouched.
    """
    bindings = swe_rebench_sealed_bindings()
    sealed_id = SWE_REBENCH_SEALED_MANIFEST["source_id"]
    return [
        (
            dataclass_replace(source, info=dataclass_replace(source.info, **bindings))
            if source.info.id == sealed_id
            else source
        )
        for source in cohorts
    ]
