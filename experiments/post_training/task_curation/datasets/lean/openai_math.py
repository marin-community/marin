# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""FineEnvs/openai-math: OpenAI's Lean 4 theorem challenges packaged as Harbor environments.

The pinned release carries 369 Harbor packages, each with OpenAI's ``tests/Challenge.lean``
statement and its instruction. OpenAI's reference proofs are fetched by the Harbor oracle from
GitHub at run time and are not part of the dataset. This source freezes each single-theorem
challenge with the shared Lean kernel-replay grader; a challenge that declares several target
theorems or a definition hole cannot be represented by the one-target kernel contract and is
rejected as a row-level source defect rather than converted incompletely.
"""

from __future__ import annotations

import tomllib

from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.answers import source_defect
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow

from experiments.post_training.task_curation.datasets.environments import LEAN_KERNEL_GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.lean.proofs import (
    LEAN_PROOF_CONTROLS,
    proof_task,
)
from experiments.post_training.task_curation.datasets.lean.statement_source import freeze_statement
from experiments.post_training.task_curation.harbor_packages import package_rows
from experiments.post_training.task_curation.pipeline import CurationRecipe, HarborRepoSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat
from experiments.post_training.task_curation.task_tars import open_task_tar

REPO = "FineEnvs/openai-math"
REVISION = "d7056fd31c19fd1a0aed0a0bc3e99026d412b2ca"
DATASET = "openai-math"
SOURCE_ID = source_identifier(SourceOrigin.FINEENVS, DATASET, None, None)
VERSION = "2027.01.02.1"
RESOLVED_AT = "2027-01-02T13:30:00+00:00"
README_SHA256 = "afdb026c8496948bd199acd6a6c6635251529e425ec604f5e303392863639427"
LICENSE_SHA256 = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
NOTICE_SHA256 = "7e49bf81f61100f4334e9621baf475ec679ee7813de54f78e75874dac16a6f9f"
TASK_TEXT_FILES = ("task.toml", "tests/Challenge.lean", "tests/task.json")


def license_receipt() -> LicenseReceipt:
    """Apache-2.0 from the pinned dataset card, LICENSE files and NOTICE."""
    base = f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}"
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"{base}/README.md",
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=["apache-2.0"],
                quoted_lines=["license: apache-2.0"],
            ),
            LicenseEvidence(
                url=f"{base}/LICENSE",
                kind="licence_file",
                sha256=LICENSE_SHA256,
                license_ids=["apache-2.0"],
                quoted_lines=["Apache License", "Version 2.0, January 2004"],
            ),
            LicenseEvidence(
                url=f"{base}/LICENSE-openai-math",
                kind="licence_file",
                sha256=LICENSE_SHA256,
                license_ids=["apache-2.0"],
                quoted_lines=["Apache License", "Version 2.0, January 2004"],
            ),
            LicenseEvidence(
                url=f"{base}/NOTICE",
                kind="notice",
                sha256=NOTICE_SHA256,
                license_ids=["apache-2.0"],
                quoted_lines=["licensed under the Apache License, Version 2.0"],
            ),
        ],
        bundled_third_party=True,
        model_generated_outputs=False,
    )


def _package_files(archive: bytes) -> dict[str, str]:
    files: dict[str, str] = {}
    with open_task_tar(archive) as package:
        for member in package.getmembers():
            if member.isfile() and member.name in TASK_TEXT_FILES:
                stream = package.extractfile(member)
                if stream is None:
                    continue
                files[member.name] = stream.read().decode("utf-8")
    return files


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    archive = row.data.get("archive")
    task_name = row.data.get("name")
    if not isinstance(archive, bytes) or not isinstance(task_name, str) or not task_name:
        return source_defect("missing_package", "A staged openai-math package needs its name and archive bytes")
    files = _package_files(archive)
    challenge = files.get("tests/Challenge.lean")
    if challenge is None:
        return source_defect("missing_challenge", f"{task_name} has no tests/Challenge.lean")
    try:
        task_config = tomllib.loads(files.get("task.toml", ""))
    except tomllib.TOMLDecodeError as error:
        return source_defect("malformed_task_config", f"{task_name} has an unreadable task.toml: {error}")
    metadata = task_config.get("metadata") if isinstance(task_config.get("metadata"), dict) else {}
    theorems = metadata.get("theorems") if isinstance(metadata, dict) else None
    if not isinstance(theorems, list) or len(theorems) != 1 or not isinstance(theorems[0], str):
        return source_defect(
            "multiple_targets",
            "The single-target Lean kernel grader needs one theorem; this challenge has "
            f"{len(theorems) if isinstance(theorems, list) else 0}",
        )
    target = theorems[0]
    definition_holes = metadata.get("definition_holes") if isinstance(metadata, dict) else None
    if definition_holes:
        return source_defect(
            "definition_holes",
            "The challenge leaves definitions to fill; the single-target theorem contract cannot freeze them",
        )
    contract = freeze_statement(challenge, target=target)
    if isinstance(contract, ImportRejection):
        return contract
    task_section = task_config.get("task") if isinstance(task_config.get("task"), dict) else {}
    description = task_section.get("description") if isinstance(task_section, dict) else None
    informal = description if isinstance(description, str) and description.strip() else f"Prove {task_name}."
    evidence = {
        key: metadata.get(key)
        for key in ("challenge", "family", "family_title", "subject", "source_commit")
        if isinstance(metadata, dict) and isinstance(metadata.get(key), str)
    }
    evidence["task"] = task_name
    task = proof_task(row, context, contract, informal, evidence)
    return task.model_copy(
        update={
            "tags": ("train", "lean", "theorem-proving", "kernel-replay"),
            "labels": {"source_id": SOURCE_ID, "task": task_name, "target": target},
        }
    )


def source() -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        pipeline=process_rows,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.FINEENVS,
            upstream_dataset=DATASET,
            upstream_name=REPO,
            upstream_url=huggingface_dataset_url(REPO, REVISION),
            family="math-proof",
            task_format=TaskFormat.TASKCOMPENDIUM,
            build_path="Lean kernel replay",
            tags=("rlvr", "single-turn", "lean", "theorem-proving", "license:apache-2.0"),
            license_receipt=license_receipt(),
            notes=(
                "369 Harbor environments packaging OpenAI's openai/math Lean 4 theorem statements at the "
                "pinned release. The statements are OpenAI's and the Apache-2.0 LICENSE/LICENSE-openai-math "
                "and NOTICE are quoted; OpenAI's reference proofs are fetched by the Harbor oracle from GitHub "
                "and are not included, so this source carries the negative sorry control only. A challenge "
                "with multiple target theorems or definition holes is rejected as a typed source defect "
                "because the kernel-replay contract freezes one theorem."
            ),
        ),
        config=CurationRecipe(
            name="lean-openai-math-harbor",
            version=VERSION,
            source=HarborRepoSource(REPO, REVISION, read=package_rows, root="tasks"),
            convert=convert,
            intended_use=IntendedUse.TRAIN,
            controls=LEAN_PROOF_CONTROLS,
            grader=LEAN_KERNEL_GRADER_PACKAGES,
        ),
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [source()]
