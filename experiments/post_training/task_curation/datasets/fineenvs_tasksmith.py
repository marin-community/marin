# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""FineEnvs HF_ML_Tasksmith: 50 PR-derived Harbor tasks with separate verifier images.

Each package carries an agent Dockerfile and a separate verifier Dockerfile under ``tests/``.
Both are lowered onto their digest-pinned base image plus a start-time setup overlay, so a
LOCAL Shellbox worker (with no Docker builder) can boot each role. The card declares
mixed-source ``other``; every task bundles Apache-2.0 LICENSE files (100 files, four distinct
SHA-256 digests), recorded as the repaired per-item provenance under the 2026-12-29 ruling.
"""

import base64
import io
import tarfile
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import (
    LICENSE_REGISTRY_ISSUE,
    LICENSE_RESOLVER_VERSION,
    TASK_LICENSE_FILE_KIND,
    LicenseDecision,
    LicenseDecisionKind,
    LicenseEvidence,
    LicenseReceipt,
)
from finestore.rl.status_taxonomy import DataRestriction
from shellbox.image import InlineFile, TaskResource
from shellbox.machine import NetworkPolicy
from taskcompendium.importers.harbor.sources import pinner
from taskcompendium.models import EnvironmentRequirements, GraderMachine, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection, IntendedUse, RawRow

from experiments.post_training.task_curation.calibforge_fixtures import write_tar_gz
from experiments.post_training.task_curation.datasets import harbor_cohorts
from experiments.post_training.task_curation.datasets.harbor_cohorts import (
    REGISTRY_HOSTS,
    OverlayFallback,
    SetupCommandPlacement,
    _lower_directory_package,
    _normalized_requirements,
)
from experiments.post_training.task_curation.environment_fidelity import (
    SETUP_NETWORK_RE,
    SETUP_ROOT,
    EnvironmentLoweringError,
    PackageOverlay,
    compile_package_environment,
)
from experiments.post_training.task_curation.harbor_packages import extract_package, package_rows
from experiments.post_training.task_curation.pipeline import (
    CurationRecipe,
    HarborRepoSource,
    process_rows,
)
from experiments.post_training.task_curation.source import (
    RlDataSource,
    SourceInfo,
    SourceOrigin,
    TaskFormat,
)

DATASET = "HF_ML_Tasksmith"
REPO = "FineEnvs/HF_ML_Tasksmith"
REVISION = "3c63c8b059d734fe74f932101f44dd0b16e7ee26"
VERSION = "2027.01.01.2"
README_SHA256 = "45a80d2789a58dc399471338610dd8c0f748067fe06ed9fa7aae1e509909db1d"
LICENSES_SHA256 = "95b7298faecec8bbf95697eeac6c1975ee0405c757800c55a0580704e8d1aa00"
RESOLVED_AT = "2026-12-26T06:00:00+00:00"
CARD_URL = huggingface_dataset_url(REPO, REVISION)
TASKS_ROOT = "tasks"
SOURCE_ID = source_identifier(SourceOrigin.FINEENVS, DATASET, None, None)
LICENSE_SHA256S = (
    (
        "1bf614b1fdc40fbd344aa58d00d17d5fd0d252ea333a05be018a38959c8b2998",
        "tasks/tasksmith-03a6a091b12f/environment/source/LICENSE",
    ),
    (
        "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
        "tasks/tasksmith-0d2d1e298e86/environment/source/LICENSE",
    ),
    (
        "77fd4710def9ec3c0f6225800e0235f15a425abd4a8b03559127fcd782612049",
        "tasks/tasksmith-333d8be2d5aa/environment/source/LICENSE",
    ),
    (
        "f9e2070c247517b1ddf65f7b11b393484a18da91a958fd18a97bd0f241c3125c",
        "tasks/tasksmith-7bc616ce49d7/environment/source/LICENSE",
    ),
)
VERIFIER_OVERLAY_ARCHIVE = "harbor-verifier-fixtures.tar.gz"
VERIFIER_OVERLAY_SCRIPT = "harbor-verifier-setup.sh"


def license_receipt() -> LicenseReceipt:
    """The mixed-source card, its 100/100 Apache-2.0 per-item LICENSE files, and the per-item ruling.

    The card declares ``other`` (mixed-source). Every one of the 50 tasks bundles an Apache-2.0
    LICENSE in both its learner and verifier source trees (100 files, four distinct SHA-256
    digests), so the repaired ingest-time provenance is Apache-2.0 under the 2026-12-29
    per-item attribution ruling.
    """
    base = f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}"
    evidence = [
        LicenseEvidence(
            url=f"{base}/README.md",
            kind="readme_license",
            sha256=README_SHA256,
            license_ids=["other"],
            quoted_lines=["license: other"],
        ),
        LicenseEvidence(
            url=f"{base}/LICENSES.md",
            kind="license_notice",
            sha256=LICENSES_SHA256,
            license_ids=["other"],
            quoted_lines=[
                "This is a mixed-source research collection. Repository files and attributed source material "
                "retain their original licenses; this release does not relicense them."
            ],
        ),
    ]
    for sha256, path in LICENSE_SHA256S:
        evidence.append(
            LicenseEvidence(
                url=f"{base}/{path}",
                kind=TASK_LICENSE_FILE_KIND,
                sha256=sha256,
                license_ids=["apache-2.0"],
                quoted_lines=["Apache License", "Version 2.0, January 2004"],
            )
        )
    decision = LicenseDecision(
        kind=LicenseDecisionKind.EXCEPTION,
        approved=True,
        who="atlas-rulings: davinci-dev-mixed-per-item-20261229",
        when="2026-12-29T00:00:00+00:00",
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        scope=["train"],
        rationale=(
            "Mixed-source card repaired per item at ingest: all 50 tasks ship Apache-2.0 LICENSE files "
            "(100 files, 4 distinct SHA-256 digests) and derive from the Apache-2.0 Hugging Face "
            "library repositories (transformers, trl, peft, diffusers, accelerate)."
        ),
        evidence_urls=[f"{base}/LICENSES.md", f"{base}/{LICENSE_SHA256S[0][1]}"],
        issue_url=LICENSE_REGISTRY_ISSUE,
    )
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=evidence,
        bundled_third_party=True,
        model_generated_outputs=False,
        decisions=[decision],
    )


def _fixture_archive(files: Mapping[str, Any]) -> bytes:
    """Pack the overlay's fixture files into a reproducible gzipped tar."""

    def fill(archive: tarfile.TarFile) -> None:
        for name in sorted(files):
            fixture = files[name]
            info = tarfile.TarInfo(name)
            info.mode = fixture.mode
            if fixture.path is not None:
                info.size = fixture.path.stat().st_size
                with fixture.path.open("rb") as content:
                    archive.addfile(info, content)
            else:
                info.size = len(fixture.content)
                archive.addfile(info, io.BytesIO(fixture.content))

    return write_tar_gz(fill)


def _overlay_environment(
    requirements: EnvironmentRequirements,
    overlay: PackageOverlay,
    *,
    archive_name: str,
    script_name: str,
) -> tuple[EnvironmentRequirements, tuple[TaskResource, TaskResource]]:
    reference = overlay.base_reference
    pinned = pinner({reference: harbor_cohorts.image_digest(reference)})(reference)
    setup_command = f"sh {SETUP_ROOT}/{script_name}"
    needs_network = (
        overlay.needs_network
        or any(SETUP_NETWORK_RE.search(command) for command in requirements.setup_commands)
        or "HF_HUB_OFFLINE=0" in overlay.setup_script
    )
    network_update: dict[str, Any] = {}
    if needs_network and requirements.network is NetworkPolicy.DENY:
        network_update = {"network": NetworkPolicy.ALLOW, "offline_after_setup": True}
    archive_resource = TaskResource(
        path=f"{SETUP_ROOT.lstrip('/')}/{archive_name}",
        source=InlineFile(content_base64=base64.b64encode(_fixture_archive(overlay.fixture_files)).decode("ascii")),
        mode="0644",
    )
    script_resource = TaskResource(
        path=f"{SETUP_ROOT.lstrip('/')}/{script_name}",
        source=InlineFile(content_base64=base64.b64encode(overlay.setup_script.encode()).decode("ascii")),
        mode="0644",
    )
    environment = _normalized_requirements(requirements).model_copy(
        update={
            "docker_image": pinned,
            "docker_build": None,
            "working_directory": requirements.working_directory or overlay.workdir,
            "setup_commands": (setup_command, *requirements.setup_commands),
            "environment_variables": {
                **overlay.environment_variables,
                **requirements.environment_variables,
            },
            "execution_user": (
                overlay.execution_user if overlay.execution_user is not None else requirements.execution_user
            ),
            **network_update,
        }
    )
    return environment, (archive_resource, script_resource)


def _overlay_verifier(task: TaskSpec, tests_dir: Path) -> TaskSpec | ImportRejection:
    grader = task.grader
    placement = getattr(grader, "placement", None)
    if not isinstance(placement, GraderMachine):
        return task
    requirements = placement.environment
    if requirements.docker_build is None:
        return task
    try:
        overlay = compile_package_environment(
            tests_dir,
            archive_name=VERIFIER_OVERLAY_ARCHIVE,
            script_name=VERIFIER_OVERLAY_SCRIPT,
        )
        environment, resources = _overlay_environment(
            requirements,
            overlay,
            archive_name=VERIFIER_OVERLAY_ARCHIVE,
            script_name=VERIFIER_OVERLAY_SCRIPT,
        )
        reserved = {
            resource.path
            for resource in (
                *task.resources.all,
                *task.resources.worker,
                *task.resources.oracle,
                *task.resources.verifier,
            )
        }
        if any(resource.path in reserved for resource in resources):
            raise EnvironmentLoweringError("requires_reserved_setup_path_support")
    except EnvironmentLoweringError as error:
        return ImportRejection(
            kind=ImportFailureKind.UNSUPPORTED,
            reason="harbor_feature",
            detail=f"verifier_environment_overlay:{error}",
        )
    new_placement = placement.model_copy(update={"environment": environment})
    new_grader = grader.model_copy(update={"placement": new_placement})
    new_resources = task.resources.model_copy(update={"worker": (*task.resources.worker, *resources)})
    return task.model_copy(update={"grader": new_grader, "resources": new_resources})


def convert_tasksmith_package(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    """Lower an agent package and its separate verifier package onto pinned bases plus overlays."""
    with TemporaryDirectory(prefix="tasksmith-package-") as root:
        directory = Path(root) / str(row.data["name"])
        extract_package(row.data["archive"], directory)
        task = _lower_directory_package(
            directory,
            row,
            prepare=None,
            overlay_fallback=OverlayFallback.DEFER,
            setup_command_placement=SetupCommandPlacement.SEPARATE,
        )
        if isinstance(task, ImportRejection):
            return task
        return _overlay_verifier(task, directory / "tests")


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        RlDataSource(
            info=SourceInfo(
                data_restriction=DataRestriction.OPEN,
                origin=SourceOrigin.FINEENVS,
                upstream_dataset=DATASET,
                upstream_name="FineEnvs HF ML Tasksmith",
                upstream_url=CARD_URL,
                family="swe-repo",
                task_format=TaskFormat.HARBOR,
                build_path="Harbor package directories staged from the pinned repository",
                tags=("agentic", "harbor", "code", "rlvr", "tasksmith"),
                license_receipt=license_receipt(),
                notes=(
                    "50 PR-derived Harbor tasks from Hugging Face's Accelerate, Diffusers, PEFT, Transformers "
                    "and TRL repositories, each with its instruction, learner and separate verifier Dockerfile, "
                    "reference solution and deterministic test-execution grader. Both the agent and the separate "
                    "verifier Dockerfiles are lowered onto their digest-pinned base images plus per-role setup "
                    "overlays; 39 tasks request CPU only, 6 request one GPU and 5 request two GPUs. The card "
                    "declares mixed-source 'other'; every task bundles an Apache-2.0 LICENSE (100 files), recorded "
                    "as the repaired per-item provenance."
                ),
            ),
            config=CurationRecipe(
                name="fineenvs-hf-ml-tasksmith",
                version=VERSION,
                source=HarborRepoSource(REPO, REVISION, read=package_rows, root=TASKS_ROOT),
                convert=convert_tasksmith_package,
                intended_use=IntendedUse.TRAIN,
                web_hosts=REGISTRY_HOSTS,
            ),
            pipeline=process_rows,
        )
    ]
