# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pinned OpenEnv environment packages and their license/schema intake.

``meta-pytorch/OpenEnv@5aa41a884fae11344a83667fc8c3bd1284f595b1`` is a BSD-3-Clause
framework and environment repository. Its three assigned environments ship environment
servers rather than static TaskSpec populations:

* ``calendar_env`` is a seeded Google Calendar MCP server with 37 tools; its only bundled
  task is one demo ``scenario_config.json`` with SQL state checks (hardcoded 2026-01-15
  dates) and no task dataset.
* ``llm_capacity_env`` is a deterministic BurstGPT v2.0 hourly-demand replay MCP server
  (code BSD-3-Clause, BurstGPT aggregates CC-BY-4.0) exposing 116 train / 35 test episode
  starts; it has no packaged task rows and requires an MCP/service harness.
* ``qed_math_env`` is a BSD-3-Clause port of QED-Nano (Apache-2.0). It ships no problem
  dataset: the unconfigured server yields one toy bootstrap problem and its documented
  example dataset is ``FineProofs-RL``, already admitted as ``lm-provers:FineProofs-RL``
  and packaged by ``FineEnvs:fineproof-envs-train``. It is therefore excluded as a
  duplicate of that admitted population.
"""

from __future__ import annotations

from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.source import (
    EXCLUDED_TAG,
    RlDataSource,
    SourceInfo,
    SourceOrigin,
    SourceReference,
)

REPO = "meta-pytorch/OpenEnv"
REVISION = "5aa41a884fae11344a83667fc8c3bd1284f595b1"
RESOLVED_AT = "2027-01-02T13:20:00+00:00"
LICENSE_SHA256 = "c6f0790f35e2dc8fff3e6d6a39ed9937ed6eebb8738c75fd0805d7c757165145"
BURSTGPT_LICENSE_SHA256 = "9e5f1b3c610b9c2da5c313bf81d577a7d1acec686bdb0384edefa6df0f90cd94"
BURSTGPT_PROVENANCE_SHA256 = "69cc84dc5094f7f2f6807a7f73d29fbaaecbf415474c053fb378bc80aae1a9f5"
QED_NANO_REPOSITORY = "CMU-AIRe/QED-Nano"
QED_NANO_REVISION = "02a4699ed380f8e980a8d44c755b8bfd4e310718"
QED_NANO_LICENSE_SHA256 = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
DUPLICATE_OF = "lm-provers:FineProofs-RL"
CALENDAR_URL = f"https://github.com/{REPO}/tree/{REVISION}/envs/calendar_env"
CAPACITY_URL = f"https://github.com/{REPO}/tree/{REVISION}/envs/llm_capacity_env"
QED_URL = f"https://github.com/{REPO}/tree/{REVISION}/envs/qed_math_env"


def _root_license_evidence() -> LicenseEvidence:
    return LicenseEvidence(
        url=f"https://raw.githubusercontent.com/{REPO}/{REVISION}/LICENSE",
        kind="licence_file",
        sha256=LICENSE_SHA256,
        license_ids=["bsd-3-clause"],
        quoted_lines=["BSD 3-Clause License"],
    )


def _license_receipt(
    source_id: str, evidence: list[LicenseEvidence], *, bundled_third_party: bool = False
) -> LicenseReceipt:
    return LicenseReceipt(
        source_id=source_id,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=evidence,
        bundled_third_party=bundled_third_party,
        model_generated_outputs=False,
    )


def _dataset_reference(url: str) -> SourceReference:
    return SourceReference(REPO, REVISION, url)


def _calendar_env() -> RlDataSource:
    source_id = source_identifier(SourceOrigin.OPENENV, "calendar_env", None, None)
    return RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.OPENENV,
            upstream_dataset="calendar_env",
            upstream_name="OpenEnv calendar_env",
            upstream_url=CALENDAR_URL,
            family="calendar",
            build_path="GitHub OpenEnv environment package (license and schema intake)",
            tags=("rlvr", "agentic", "multi-turn", "environment", "mcp", "calendar", "license:bsd-3-clause"),
            license_receipt=_license_receipt(source_id, [_root_license_evidence()]),
            intended_use=IntendedUse.TRAIN,
            dataset=_dataset_reference(CALENDAR_URL),
            notes=(
                "OpenEnv calendar MCP environment at the pinned commit: 37 Google Calendar tools over a seeded "
                "SQLite database. The package carries environment server code and one demo scenario_config.json "
                "(five SQL verifiers, hardcoded 2026-01-15 dates); it ships no task dataset and needs an MCP "
                "service harness the TaskSpec/Harbor importer cannot lower yet. BSD-3-Clause wrapper passes the "
                "license gate; kept Inventory/Pending rather than excluded."
            ),
        )
    )


def _llm_capacity_env() -> RlDataSource:
    source_id = source_identifier(SourceOrigin.OPENENV, "llm_capacity_env", None, None)
    evidence = [
        _root_license_evidence(),
        LicenseEvidence(
            url=f"https://raw.githubusercontent.com/{REPO}/{REVISION}/envs/llm_capacity_env/server/data/LICENSE-BurstGPT.txt",
            kind="licence_file",
            sha256=BURSTGPT_LICENSE_SHA256,
            license_ids=["cc-by-4.0"],
            quoted_lines=["Attribution 4.0 International"],
        ),
        LicenseEvidence(
            url=f"https://raw.githubusercontent.com/{REPO}/{REVISION}/envs/llm_capacity_env/server/data/PROVENANCE.json",
            kind="data_provenance",
            sha256=BURSTGPT_PROVENANCE_SHA256,
            license_ids=["cc-by-4.0"],
            quoted_lines=['"dataset": "BurstGPT v2.0"', '"license": "CC-BY-4.0"'],
        ),
    ]
    return RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.OPENENV,
            upstream_dataset="llm_capacity_env",
            upstream_name="OpenEnv llm_capacity_env",
            upstream_url=CAPACITY_URL,
            family="resource-allocation",
            build_path="GitHub OpenEnv environment package (license and schema intake)",
            tags=(
                "rlvr",
                "agentic",
                "multi-turn",
                "environment",
                "mcp",
                "capacity-reservation",
                "license:bsd-3-clause",
                "license:cc-by-4.0",
            ),
            license_receipt=_license_receipt(source_id, evidence, bundled_third_party=True),
            intended_use=IntendedUse.TRAIN,
            dataset=_dataset_reference(CAPACITY_URL),
            notes=(
                "OpenEnv sequential capacity-reservation MCP environment at the pinned commit: BSD-3-Clause "
                "environment code plus BurstGPT v2.0 hourly token trace (CC-BY-4.0, 231 days, no raw prompts or "
                "user identifiers), deterministic reward replay with 116 train / 35 test episode starts. It is "
                "an environment harness rather than a static TaskSpec population and needs an MCP/service harness; "
                "kept Inventory/Pending rather than excluded."
            ),
        )
    )


def _qed_math_env() -> RlDataSource:
    source_id = source_identifier(SourceOrigin.OPENENV, "qed_math_env", None, None)
    evidence = [
        _root_license_evidence(),
        LicenseEvidence(
            url=f"https://raw.githubusercontent.com/{QED_NANO_REPOSITORY}/{QED_NANO_REVISION}/LICENSE",
            kind="upstream_licence_file",
            sha256=QED_NANO_LICENSE_SHA256,
            license_ids=["apache-2.0"],
            quoted_lines=["Apache License", "Version 2.0, January 2004"],
        ),
    ]
    return RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.OPENENV,
            upstream_dataset="qed_math_env",
            upstream_name="OpenEnv qed_math_env",
            upstream_url=QED_URL,
            family="olympiad-proof",
            build_path="GitHub OpenEnv environment package (license, schema and duplicate intake)",
            tags=(
                "rlvr",
                "single-turn",
                "math",
                "proof",
                "environment",
                "mcp",
                EXCLUDED_TAG,
                "license:bsd-3-clause",
                "license:apache-2.0",
            ),
            license_receipt=_license_receipt(source_id, evidence, bundled_third_party=True),
            intended_use=IntendedUse.TRAIN,
            dataset=_dataset_reference(QED_URL),
            notes=(
                "OpenEnv proof-grading environment at the pinned commit: a BSD-3-Clause port of QED-Nano "
                f"({QED_NANO_REPOSITORY}@{QED_NANO_REVISION}, Apache-2.0). It bundles no problem dataset: the "
                "default dataset_path=None yields one toy bootstrap problem, and the documented example dataset is "
                "FineProofs-RL, already admitted as lm-provers:FineProofs-RL (and packaged by "
                "FineEnvs:fineproof-envs-train). Excluded duplicate-of-source of lm-provers:FineProofs-RL."
            ),
        )
    )


def sources() -> list[RlDataSource]:
    return [_calendar_env(), _llm_capacity_env(), _qed_math_env()]
