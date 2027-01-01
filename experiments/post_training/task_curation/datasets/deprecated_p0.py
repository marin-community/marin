# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Superseded P0 candidates retained on the Atlas as Deprecated pointers.

``nvidia/Nemotron-RL-Agentic-Finance-v1`` is superseded by the repaired finance cohort
``Nvidia:Nemotron-RL-Finance-Tool-Calling-v1``. The SWE-smith agentic cohort
``open-athena/campaign-release-smartie-swesmith-admitted-41200e0b-taskcompendium-20261112`` is
superseded by ``TaskTrove:smartie-swesmith-admitted`` and the SWE-smith repairs. Neither
declaration carries a converter: each remains a Deprecated pointer with its exact pinned upstream
repository, revision and URL so the catalog records the superseded cohort rather than dropping it.
"""

from finestore.rl.curation import huggingface_dataset_url
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.source import (
    DEPRECATED_TAG,
    RlDataSource,
    SourceInfo,
    SourceOrigin,
    SourceReference,
)

# Nemotron-RL-Agentic-Finance-v1 (card license openmdw-1.1) at its pinned revision.
AGENTIC_FINANCE_REPO = "nvidia/Nemotron-RL-Agentic-Finance-v1"
AGENTIC_FINANCE_REVISION = "1f0014d9db3a9102d5e0821edac1a2416dd0b975"
AGENTIC_FINANCE_REPLACEMENT = "Nvidia:Nemotron-RL-Finance-Tool-Calling-v1"

# The SWE-smith agentic cohort release repository at its pinned revision.
SWESMITH_COHORT_REPO = "open-athena/campaign-release-smartie-swesmith-admitted-41200e0b-taskcompendium-20261112"
SWESMITH_COHORT_REVISION = "25cdd6a2737bb0f19ceee68eebbc78e1a75ccf1d"
SWESMITH_COHORT_REPLACEMENT = "TaskTrove:smartie-swesmith-admitted"


def _deprecated_source(
    *,
    origin: SourceOrigin,
    upstream_dataset: str,
    upstream_name: str,
    family: str,
    tags: tuple[str, ...],
    notes: str,
    repo: str,
    revision: str,
) -> RlDataSource:
    return RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=origin,
            upstream_dataset=upstream_dataset,
            upstream_name=upstream_name,
            build_path="Pinned upstream deprecation pointer",
            intended_use=IntendedUse.TRAIN,
            family=family,
            tags=(*tags, DEPRECATED_TAG),
            notes=notes,
            dataset=SourceReference(repo, revision, huggingface_dataset_url(repo, revision)),
            upstream_url=huggingface_dataset_url(repo, revision),
        )
    )


def sources() -> list[RlDataSource]:
    return [
        _deprecated_source(
            origin=SourceOrigin.NVIDIA,
            upstream_dataset="Nemotron-RL-Agentic-Finance-v1",
            upstream_name="Nemotron-RL-Agentic-Finance-v1",
            family="finance",
            tags=("agentic", "finance", "tool-use"),
            notes=(
                "Deprecated: the SEC-filing agentic finance cohort is superseded by "
                f"{AGENTIC_FINANCE_REPLACEMENT}, the repaired #155 agentic finance release that "
                "replaces this cohort (seed155_ready_pins.py). Pinned upstream repository "
                f"{AGENTIC_FINANCE_REPO} at revision {AGENTIC_FINANCE_REVISION}; the card declares "
                "openmdw-1.1. Retained as a Deprecated pointer with no conversion recipe."
            ),
            repo=AGENTIC_FINANCE_REPO,
            revision=AGENTIC_FINANCE_REVISION,
        ),
        _deprecated_source(
            origin=SourceOrigin.TASKTROVE,
            upstream_dataset="smartie-swesmith-admitted-41200e0b-taskcompendium-20261112",
            upstream_name="SWE-smith agentic cohort (campaign-release-smartie-swesmith-admitted)",
            family="swe-repo",
            tags=("agentic", "multi-turn", "swe", "swe-repo"),
            notes=(
                "Deprecated: the SWE-smith agentic cohort (long-loop-smartie-swesmith) is superseded by "
                f"{SWESMITH_COHORT_REPLACEMENT} and the #13989 SWE-smith repairs. Pinned upstream "
                f"repository {SWESMITH_COHORT_REPO} at revision {SWESMITH_COHORT_REVISION}. Retained "
                "as a Deprecated pointer with no conversion recipe."
            ),
            repo=SWESMITH_COHORT_REPO,
            revision=SWESMITH_COHORT_REVISION,
        ),
    ]
