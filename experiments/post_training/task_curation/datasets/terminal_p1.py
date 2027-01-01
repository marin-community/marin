# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""P1 terminal and SWE Harbor cohorts staged from their pinned task directories.

Each source pins one Hugging Face repository whose task directories hold complete Harbor
packages: an instruction, an environment build context, a solution and a verifier. The
``HarborRepoSource`` stages every package directory as a reproducible archive and the shared
``convert_package_with_shared_bases`` lowers each package onto its digest-pinned base image plus a
per-task setup overlay, so tasks that rebuild the same base share one sandbox image.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import (
    LICENSE_RESOLVER_VERSION,
    LicenseDecision,
    LicenseDecisionKind,
    LicenseEvidence,
    LicenseReceipt,
)
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection, IntendedUse, RawRow

from experiments.post_training.task_curation.datasets.harbor_cohorts import (
    REGISTRY_HOSTS,
    convert_package_with_shared_bases,
)
from experiments.post_training.task_curation.harbor_packages import package_rows
from experiments.post_training.task_curation.pipeline import CurationRecipe, HarborRepoSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

VERSION = "2027.01.01.2"
RESOLVED_AT = "2027-01-01T15:00:00+00:00"

ENDLESS_TERMINALS = "obiwan96/endless-terminals"
ENDLESS_TERMINALS_REVISION = "26ecf78458e7f756e4d06780d5fbf3dd78e91815"
ENDLESS_TERMINALS_README_SHA256 = "4d74f003f198259cf3f1bc4c8edb2837005e29ad5a87b8c59f353f561ab5912c"
ENDLESS_TERMINALS_SOURCE_ID = source_identifier(SourceOrigin.OBIWAN96, "endless-terminals", None, None)

LEGOFLOW_SWE = "Lego-X/LegoFlow-SWE"
LEGOFLOW_SWE_REVISION = "dd2d1e26f0ded68424557b4db9cfe5b2f2c9cc2f"
LEGOFLOW_SWE_README_SHA256 = "093bd98bf7823cbd9598aad20b4aa98b1be24cdd67f6d7b98d72b1df55134256"
LEGOFLOW_SWE_LICENSE_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
LEGOFLOW_SWE_SOURCE_ID = source_identifier(SourceOrigin.LEGO_X, "LegoFlow-SWE", None, None)

SETA_ENV = "camel-ai/SETA-Env"
SETA_ENV_REVISION = "3c3bc8975b05826bf41769bd6b2da76ad1b6dd42"
SETA_ENV_README_SHA256 = "b89c72b597f3f73a8fe6a55b7ad94f0c2c97014794bb141bcea07d38f971f39d"
SETA_ENV_SUBSETS = ("SETA_Synth", "SETA_Evolve")


def _license_evidence(
    repo: str, revision: str, filename: str, sha256: str, license_ids: list[str], quoted_lines: list[str]
) -> LicenseEvidence:
    return LicenseEvidence(
        url=f"https://huggingface.co/datasets/{repo}/blob/{revision}/{filename}",
        kind="readme_license" if filename == "README.md" else "licence_file",
        sha256=sha256,
        license_ids=license_ids,
        quoted_lines=quoted_lines,
    )


def endless_terminals_license() -> LicenseReceipt:
    """MIT from the card body at the pin, under the 2026-11-16 Endless Terminals ruling."""
    return LicenseReceipt(
        source_id=ENDLESS_TERMINALS_SOURCE_ID,
        dataset_id=ENDLESS_TERMINALS,
        revision=ENDLESS_TERMINALS_REVISION,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            _license_evidence(
                ENDLESS_TERMINALS,
                ENDLESS_TERMINALS_REVISION,
                "README.md",
                ENDLESS_TERMINALS_README_SHA256,
                ["mit"],
                ["license: mit"],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=False,
        decisions=[
            LicenseDecision(
                kind=LicenseDecisionKind.EXCEPTION,
                approved=True,
                who="user",
                when="2026-11-16T20:26:00-05:00",
                source_id=ENDLESS_TERMINALS_SOURCE_ID,
                dataset_id=ENDLESS_TERMINALS,
                revision=ENDLESS_TERMINALS_REVISION,
                scope=["train", "eval"],
                rationale=(
                    "Endless v1-v3 at 26ecf78458e7f756e4d06780d5fbf3dd78e91815 accepted as MIT: the card has no "
                    "YAML frontmatter, but its body declares license: mit (atlas-rulings/"
                    "repackager-license-follows-upstream-20261116.md)."
                ),
                evidence_urls=[
                    f"https://huggingface.co/datasets/{ENDLESS_TERMINALS}/blob/{ENDLESS_TERMINALS_REVISION}/README.md"
                ],
                issue_url="https://github.com/marin-community/marin/issues/11497",
            )
        ],
    )


def legoflow_swe_license() -> LicenseReceipt:
    """Apache-2.0 at the pinned LICENSE and card frontmatter; repository-derived SWE content."""
    return LicenseReceipt(
        source_id=LEGOFLOW_SWE_SOURCE_ID,
        dataset_id=LEGOFLOW_SWE,
        revision=LEGOFLOW_SWE_REVISION,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            _license_evidence(
                LEGOFLOW_SWE,
                LEGOFLOW_SWE_REVISION,
                "LICENSE",
                LEGOFLOW_SWE_LICENSE_SHA256,
                ["apache-2.0"],
                ["Apache License", "Version 2.0, January 2004"],
            ),
            _license_evidence(
                LEGOFLOW_SWE,
                LEGOFLOW_SWE_REVISION,
                "README.md",
                LEGOFLOW_SWE_README_SHA256,
                ["apache-2.0"],
                ["license: apache-2.0"],
            ),
        ],
        bundled_third_party=True,
        model_generated_outputs=False,
    )


def seta_env_license(subset: str) -> LicenseReceipt:
    """Apache-2.0 on the pinned card; each subset inherits the dataset-level grant."""
    source_id = source_identifier(SourceOrigin.CAMEL_AI, "SETA-Env", subset, None)
    return LicenseReceipt(
        source_id=source_id,
        dataset_id=SETA_ENV,
        revision=SETA_ENV_REVISION,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            _license_evidence(
                SETA_ENV,
                SETA_ENV_REVISION,
                "README.md",
                SETA_ENV_README_SHA256,
                ["apache-2.0"],
                ["license: apache-2.0"],
            )
        ],
        bundled_third_party=True,
        model_generated_outputs=False,
    )


def prepare_endless_terminals(directory: Path) -> None:
    """Endless Terminals writes Harbor schema 0.1; its fields match 1.0, so relabel the version."""
    config = directory / "task.toml"
    text = config.read_text()
    updated = text.replace('version = "0.1"', 'version = "1.0"', 1)
    if updated == text:
        raise ValueError("Endless Terminals task.toml does not declare version 0.1")
    config.write_text(updated)


def prepare_seta_env(directory: Path) -> None:
    """Drop macOS metadata files the release carries in some task directories."""
    for path in list(directory.rglob(".DS_Store")):
        path.unlink()


def _rejecting_convert(
    row: RawRow, context: ConversionContext, *, prepare: Callable[[Path], None] | None = None
) -> TaskSpec | ImportRejection:
    """Lower one package, turning an unresolvable image reference into a row-level source defect.

    The Harbor image resolver raises ``RuntimeError("Cannot resolve image ...")`` when a registry
    does not serve the package's local image; that is a defect of the row, not of the conversion run.
    """
    try:
        return convert_package_with_shared_bases(row, context, prepare=prepare)
    except RuntimeError as error:
        if str(error).startswith("Cannot resolve image"):
            return ImportRejection(
                kind=ImportFailureKind.SOURCE_DEFECT,
                reason="unresolvable_image",
                detail=str(error)[:300],
            )
        raise


def _endless_terminals() -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.OBIWAN96,
            upstream_dataset="endless-terminals",
            upstream_name="Endless Terminals",
            upstream_url=huggingface_dataset_url(ENDLESS_TERMINALS, ENDLESS_TERMINALS_REVISION),
            family="terminal",
            task_format=TaskFormat.HARBOR,
            build_path="Harbor packages staged from the pinned repository's task directories",
            tags=("rlvr", "agentic", "multi-turn", "harbor", "terminal", "license:mit"),
            license_receipt=endless_terminals_license(),
            notes=(
                "The pinned repository's Harbor task directories, each lowered with the release's own "
                "instruction, environment, tests and solution. The pinned task.toml relabels Harbor schema 0.1 "
                "to 1.0; its fields match 1.0."
            ),
        ),
        config=CurationRecipe(
            name="harbor-endless-terminals",
            version=VERSION,
            source=HarborRepoSource(ENDLESS_TERMINALS, ENDLESS_TERMINALS_REVISION, read=package_rows, root=""),
            convert=partial(_rejecting_convert, prepare=prepare_endless_terminals),
            intended_use=IntendedUse.TRAIN,
            web_hosts=REGISTRY_HOSTS,
        ),
        pipeline=process_rows,
    )


def _legoflow_swe() -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.LEGO_X,
            upstream_dataset="LegoFlow-SWE",
            upstream_name="LegoFlow-SWE",
            upstream_url=huggingface_dataset_url(LEGOFLOW_SWE, LEGOFLOW_SWE_REVISION),
            family="swe-repo",
            task_format=TaskFormat.HARBOR,
            build_path="Harbor packages staged from the pinned repository's tasks directory",
            tags=("rlvr", "agentic", "multi-turn", "harbor", "swe", "license:apache-2.0"),
            license_receipt=legoflow_swe_license(),
            notes=(
                "The release's 5,000 verified Harbor SWE tasks under tasks/, each lowered with its own "
                "instruction, Dockerfile, bug patch, tests and reference fix. The tasks-anti-hack copy repeats "
                "the same tasks with prompt instructions only, and the trajectories are teacher rollouts rather "
                "than task definitions; neither is part of this RL task population."
            ),
        ),
        config=CurationRecipe(
            name="harbor-legoflow-swe",
            version=VERSION,
            source=HarborRepoSource(LEGOFLOW_SWE, LEGOFLOW_SWE_REVISION, read=package_rows, root="tasks"),
            convert=_rejecting_convert,
            intended_use=IntendedUse.TRAIN,
            web_hosts=REGISTRY_HOSTS,
        ),
        pipeline=process_rows,
    )


def _seta_env(subset: str) -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.CAMEL_AI,
            upstream_dataset="SETA-Env",
            upstream_name="SETA-Env",
            subset=subset,
            upstream_url=f"https://huggingface.co/datasets/{SETA_ENV}/tree/{SETA_ENV_REVISION}/{subset}",
            family="terminal",
            task_format=TaskFormat.HARBOR,
            build_path="Harbor packages staged from the pinned repository's subset directory",
            tags=("rlvr", "agentic", "multi-turn", "harbor", "terminal", "license:apache-2.0"),
            license_receipt=seta_env_license(subset),
            notes=(
                f"The {subset} subset of the pinned SETA-Env release, each task a Harbor package staged from "
                "its task directory and lowered with its own instruction, Dockerfile, tests and solution."
            ),
        ),
        config=CurationRecipe(
            name=f"harbor-seta-env-{subset.lower().replace('_', '-')}",
            version=VERSION,
            source=HarborRepoSource(SETA_ENV, SETA_ENV_REVISION, read=package_rows, root=subset),
            convert=partial(_rejecting_convert, prepare=prepare_seta_env),
            intended_use=IntendedUse.TRAIN,
            web_hosts=REGISTRY_HOSTS,
        ),
        pipeline=process_rows,
    )


def sources() -> list[RlDataSource[Any]]:
    return [
        _endless_terminals(),
        _legoflow_swe(),
        *(_seta_env(subset) for subset in SETA_ENV_SUBSETS),
    ]
