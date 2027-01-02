# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Snowflake/AgentWorldModel-1K: synthetic SQL-backed tool-use environments.

The pinned release holds 1,000 scenarios with 10 natural-language tasks each (10,000 tasks), a
SQLite schema and sample seed, a generated FastAPI tool server per scenario, an API specification,
and 10,000 pure-code verifiers comparing the initial and final database state. It is declared as
inventory: lowering the task population needs a custom REST/MCP tool harness that the Harbor
importer cannot express (MCP servers require Compose sidecar endpoints, and the LOCAL shellbox
runtime rejects service groups). The dataset-level card declares CC-BY-4.0 and no settled ruling
bans it, so the source stays Pending rather than excluded until that harness lands.
"""

from __future__ import annotations

from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.source import (
    RlDataSource,
    SourceInfo,
    SourceOrigin,
    SourceReference,
)

REPO = "Snowflake/AgentWorldModel-1K"
REVISION = "dde80a0283fe781bdc51656bce57063dc5650213"
README_SHA256 = "12a0f7eb70edfb5e6fb02f9904c3e06daea24eab392ff4d6cef229ce18237810"
SOURCE_ID = source_identifier(SourceOrigin.SNOWFLAKE, "AgentWorldModel-1K", None, None)


def license_receipt() -> LicenseReceipt:
    """CC-BY-4.0 on the pinned dataset card."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at="2027-01-01T15:00:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md",
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=["cc-by-4.0"],
                quoted_lines=["license: cc-by-4.0"],
            )
        ],
        bundled_third_party=True,
        model_generated_outputs=True,
    )


def source() -> RlDataSource:
    return RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.SNOWFLAKE,
            upstream_dataset="AgentWorldModel-1K",
            upstream_name="AgentWorldModel-1K",
            upstream_url=huggingface_dataset_url(REPO, REVISION),
            family="tool-use",
            build_path="Synthetic SQL-backed FastAPI/MCP tool-use environments",
            tags=("rlvr", "agentic", "multi-turn", "tool-use", "synthetic", "license:cc-by-4.0"),
            license_receipt=license_receipt(),
            intended_use=IntendedUse.TRAIN,
            dataset=SourceReference(name=REPO, revision=REVISION, url=huggingface_dataset_url(REPO, REVISION)),
            notes=(
                "The pinned 1,000-scenario, 10,000-task synthetic tool-use release: each scenario ships a SQLite "
                "schema and sample seed, generated FastAPI tool-server code, an API specification, ten user tasks "
                "and pure-code verifiers comparing initial and final database state. Inventory only: converting "
                "the tasks needs a REST/MCP tool harness the Harbor importer cannot lower yet (MCP servers require "
                "Compose sidecar endpoints and the LOCAL shellbox runtime rejects service groups). The dataset "
                "card is CC-BY-4.0 and no settled ruling bans it, so it stays Pending rather than excluded."
            ),
        )
    )


def sources() -> list[RlDataSource]:
    return [source()]
