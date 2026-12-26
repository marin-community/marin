# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Nvidia Litmus Bench v0.3 train split, graded by the pinned NeMo litmus scorer.

v0.3 carries the v0.2 short-answer property/ADME questions in the same NeMo shape plus new
agentic retrosynthesis rows that need the BioNeMo-SynClaw environment. The short-answer rows
are normalized to the v0.2 request layout and reuse the existing v0.2 conversion policy
(computed-descriptor families, rejecting ungraded answer types and unsupported tolerances).
Retrosynthesis rows are rejected as unsupported by that policy because the SynClaw tools are
not part of this action-only source. The validation split is never read.
"""

import json
from typing import Any

from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import Controls, IntendedUse

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.litmus.tasks import convert, golden
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

DATASET = "Nemotron-RL-litmus-bench-v0.3"
REPO = "nvidia/Nemotron-RL-litmus-bench-v0.3"
REVISION = "dc6300b25841ff35b45242c9e4fda20790ca9c8b"
SOURCE_ID = source_identifier(SourceOrigin.NVIDIA, DATASET, "train", None)
AGENT = "litmus_agent_agent"
README_SHA256 = "7f1c61749e980ce506b6af44a04a1f629a3db42258bccff1da59f40c4b7b7cee"


def license_receipt() -> LicenseReceipt:
    """The dataset card's two allowed data licenses at the pinned revision."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at="2026-12-24T15:40:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md",
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=["cc-by-sa-4.0", "openmdw-1.1"],
                quoted_lines=["license:", "- cc-by-sa-4.0", "- openmdw-1.1"],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
    )


def v03_row(data: dict[str, Any]) -> dict[str, Any]:
    """Normalize one flat v0.3 row into the v0.2 NeMo request layout."""
    row = dict(data)
    messages = row.pop("messages")
    config = row.pop("task_config", None)
    if isinstance(config, str):
        config = json.loads(config)
    if config is not None and not isinstance(config, dict):
        raise ValueError("Litmus v0.3 task_config must be an object")
    normalized = {**row, **(config or {})}
    normalized["agent_ref"] = {"name": AGENT}
    normalized["responses_create_params"] = {"input": messages}
    return normalized


def decode(row: dict[str, Any], _context: ConversionContext) -> dict[str, Any]:
    return v03_row(row)


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            pipeline=process_rows,
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.NVIDIA,
                upstream_dataset=DATASET,
                upstream_name=DATASET,
                subset="train",
                build_path="Litmus-Bench training intake",
                family="qa-short-answer",
                tags=("rlvr", "single-turn", "license:cc-by-sa-4.0", "license:openmdw-1.1"),
                task_format=TaskFormat.TASKCOMPENDIUM,
                license_receipt=license_receipt(),
                notes=(
                    "Converted from nvidia/Nemotron-RL-litmus-bench-v0.3 train.jsonl with the pinned "
                    "NeMo litmus scorer. The computed-descriptor short-answer rows reuse the v0.2 "
                    "grading policy; the 47,217 new Tier 7 retrosynthesis rows need the BioNeMo-SynClaw "
                    "environment and are rejected by that policy. Validation/test questions are excluded."
                ),
            ),
            config=CurationRecipe(
                name="nemotron-rl-litmus-bench-v0-3-train",
                source=HfSource(REPO, REVISION, ("train.jsonl",), SourceFormat.JSONL, decode=decode),
                convert=convert,
                version="3",
                intended_use=IntendedUse.TRAIN,
                controls=Controls(golden=golden),
                grader=GRADER_PACKAGES,
            ),
        )
    ]
