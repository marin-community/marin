# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repaired seed-rollout datasets imported at their pinned canonical TaskSpec releases.

Each source imports the private open-athena release built from the approved rollout manifests'
distinct eligible keys under the module's repair commit. License receipts quote the
license line on the pinned release card, recorded from the upstream source's license declaration.
"""

import base64

from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.models import EnvironmentRequirements, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import IntendedUse, RawRow

from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.prebuilt import (
    TASK_SPEC_COLUMN,
    PrebuiltCohort,
    import_canonical_prebuilt,
)
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

REPAIR_COMMIT = "2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9"
RELEASE_VERSION = "2026.12.24.1"
RESOLVED_AT = "2026-12-24T21:50:00+00:00"
RELEASE_BUILD_PATH = "Pinned repaired seed-rollout TaskSpec release"
CUA_GYM_SOURCE_ID = source_identifier(SourceOrigin.XLANGAI, "CUA-Gym", None, None)
CUA_GYM_REPO = "open-athena/seed155-xlangai-cua-gym"
CUA_GYM_REVISION = "b967b82d24732eb0db1386f06d1751c6a791c240"
CUA_GYM_README_SHA256 = "844c7a2083c236e470b1deac71a22da00a93993218bcc55afa085ed3b399a33a"
CUA_GYM_SETUP_RESOURCE = "home/user/initial_setup.py"
CUA_GYM_STAGED_SETUP_RESOURCE = "setup_files/initial_setup.py"
CUA_GYM_SETUP_COMMAND = "python3 /home/user/initial_setup.py"
CUA_GYM_APT_INSTALL = "python3-tk fonts-dejavu-core dbus-x11"
CUA_GYM_EXTRA_APT_PACKAGES = ("procps", "chromium")
CUA_GYM_REPAIRED_APT_INSTALL = f"{CUA_GYM_APT_INSTALL} {' '.join(CUA_GYM_EXTRA_APT_PACKAGES)}"
CUA_GYM_PIP_INSTALL = "RUN pip install --no-cache-dir openpyxl==3.1.5 pyautogui==0.9.54"
CUA_GYM_REPAIRED_PIP_INSTALL = f"{CUA_GYM_PIP_INSTALL} ezodf==0.3.2 lxml==6.2.1"
CUA_GYM_CHROME_SYMLINK = "RUN ln -sf /usr/bin/chromium /usr/local/bin/google-chrome"


def _repair_cua_gym_dockerfile(environment: EnvironmentRequirements) -> EnvironmentRequirements:
    docker_build = environment.docker_build
    if docker_build is None:
        raise ValueError("CUA-Gym requires a docker_build environment")
    files = list(docker_build.files)
    indexes = [index for index, resource in enumerate(files) if resource.path == "Dockerfile"]
    if len(indexes) != 1:
        raise ValueError(f"CUA-Gym requires one Dockerfile, found {len(indexes)}")
    index = indexes[0]
    dockerfile = base64.b64decode(files[index].source.content_base64).decode("utf-8")
    changed = False
    if any(package not in dockerfile for package in CUA_GYM_EXTRA_APT_PACKAGES):
        if CUA_GYM_APT_INSTALL not in dockerfile:
            raise ValueError("CUA-Gym Dockerfile is missing the expected apt install line")
        dockerfile = dockerfile.replace(CUA_GYM_APT_INSTALL, CUA_GYM_REPAIRED_APT_INSTALL, 1)
        changed = True
    if "ezodf==" not in dockerfile or "lxml==" not in dockerfile:
        if CUA_GYM_PIP_INSTALL not in dockerfile:
            raise ValueError("CUA-Gym Dockerfile is missing the expected pip install line")
        dockerfile = dockerfile.replace(CUA_GYM_PIP_INSTALL, CUA_GYM_REPAIRED_PIP_INSTALL, 1)
        changed = True
    if "google-chrome" not in dockerfile:
        dockerfile = f"{dockerfile.rstrip()}\n{CUA_GYM_CHROME_SYMLINK}\n"
        changed = True
    if changed:
        updated_source = files[index].source.model_copy(
            update={"content_base64": base64.b64encode(dockerfile.encode("utf-8")).decode("ascii")}
        )
        files[index] = files[index].model_copy(update={"source": updated_source})
        docker_build = docker_build.model_copy(update={"files": tuple(files)})
    return environment.model_copy(update={"docker_build": docker_build})


def repair_cua_gym_task(task: TaskSpec) -> TaskSpec:
    """Stage the desktop setup script under /setup_files and install missing image packages."""

    worker = list(task.resources.worker)
    matches = [index for index, resource in enumerate(worker) if resource.path == CUA_GYM_SETUP_RESOURCE]
    if len(matches) != 1:
        raise ValueError(f"{task.id}: expected one {CUA_GYM_SETUP_RESOURCE} worker resource, found {len(matches)}")
    worker[matches[0]] = worker[matches[0]].model_copy(update={"path": CUA_GYM_STAGED_SETUP_RESOURCE})

    environment = _repair_cua_gym_dockerfile(task.environment_requirements)
    commands = list(environment.setup_commands)
    if len(commands) != 3 or commands[1].strip() != CUA_GYM_SETUP_COMMAND:
        raise ValueError(f"{task.id}: unexpected CUA-Gym setup commands {commands!r}")
    combined = f"set -eu\npython3 /{CUA_GYM_STAGED_SETUP_RESOURCE}\n{commands[2]}"
    updated_environment = environment.model_copy(update={"setup_commands": (commands[0], combined)})
    return task.model_copy(
        update={
            "environment_requirements": updated_environment,
            "resources": task.resources.model_copy(update={"worker": tuple(worker)}),
        }
    )


def convert_cua_gym_row(row: RawRow, _context: ConversionContext) -> TaskSpec:
    """Read a CUA-Gym canonical TaskSpec and repair its resource-dependent setup command."""
    return repair_cua_gym_task(TaskSpec.model_validate_json(row.data[TASK_SPEC_COLUMN]))


def _cua_gym_source() -> RlDataSource[CurationRecipe]:
    info = SourceInfo(
        origin=SourceOrigin.XLANGAI,
        upstream_dataset="CUA-Gym",
        upstream_name="xlangai/CUA-Gym",
        subset=None,
        variant=None,
        build_path=RELEASE_BUILD_PATH,
        data_restriction=DataRestriction.OPEN,
        family="computer-use",
        tags=("agentic", "computer-use", "vision"),
        task_format=TaskFormat.TASKCOMPENDIUM,
        upstream_url=huggingface_dataset_url(CUA_GYM_REPO, CUA_GYM_REVISION),
        license_receipt=_license_receipt(
            CUA_GYM_SOURCE_ID,
            CUA_GYM_REPO,
            CUA_GYM_REVISION,
            CUA_GYM_README_SHA256,
            ["cc-by-4.0"],
            "Upstream source license: cc-by-4.0",
        ),
        notes=(
            "Repaired seed-rollout agentic TaskSpecs for xlangai/CUA-Gym: 32 distinct eligible keys"
            " from the approved v59/v58 manifests, 0 excluded keys. Upstream pin"
            " ['3c021d06e2b01bbb6ad28cfddec41d856e4a78c5']."
            f" Private canonical release {CUA_GYM_REPO}@{CUA_GYM_REVISION}."
            f" Repair commit {REPAIR_COMMIT}. The declaration stages initial_setup.py under"
            " /setup_files and runs it with the workbook capture, so the build_env start probe"
            " skips only the resource-dependent command."
        ),
    )
    recipe = CurationRecipe(
        name="xlangai-cua-gym",
        version=RELEASE_VERSION,
        source=HfSource(CUA_GYM_REPO, CUA_GYM_REVISION, ("tasks.parquet",), SourceFormat.PARQUET),
        convert=convert_cua_gym_row,
        intended_use=IntendedUse.TRAIN,
    )
    return RlDataSource(info=info, config=recipe, pipeline=process_rows)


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
    source_id = source_identifier(origin, upstream_dataset, subset, variant)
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
        build_path=RELEASE_BUILD_PATH,
        data_restriction=DataRestriction.OPEN,
        family=family,
        tags=tags,
        task_format=TaskFormat.TASKCOMPENDIUM,
        upstream_url=huggingface_dataset_url(repo, revision),
        license_receipt=_license_receipt(source_id, repo, revision, readme_sha256, license_ids, license_line),
        notes=f"{notes} Private canonical release {repo}@{revision}. Repair commit {REPAIR_COMMIT}.",
    )
    return RlDataSource(info=info, config=cohort, pipeline=import_canonical_prebuilt)


def sources() -> list[RlDataSource]:
    return [
        _release(
            SourceOrigin.FINEENVS,
            "geoguesser-tasks",
            None,
            None,
            "FineEnvs/geoguesser-tasks",
            "vision-qa",
            ("agentic", "vision", "geo"),
            (
                "Repaired seed-rollout agentic TaskSpecs for FineEnvs/geoguesser-tasks: 32 distinct eligible"
                "keys from the approved v59/v58 manifests, 0 excluded keys. Upstream pin"
                "['FineEnvs/geoguesser-tasks@d47fbdf0a69bc0c32e1a5d7006144e47cf7f684b']."
            ),
            "open-athena/seed155-fineenvs-geoguesser-tasks",
            "05397a5258fe41b11dfbd569aa22cf8093432be6",
            32,
            "617c5bfe27f8062aac4f0dd8dec75ecdf6a2c4d93a6d0a6a2895b77a1f2fec0f",
            ["cc-by-sa-4.0"],
            "Upstream source license: cc-by-sa-4.0",
        ),
        _release(
            SourceOrigin.MBZUAI,
            "medix-rl-data",
            None,
            None,
            "MBZUAI/medix-rl-data",
            "medical-vision-qa",
            ("vision", "medical", "chat"),
            (
                "Repaired seed-rollout chat TaskSpecs for MBZUAI/medix-rl-data: 32 distinct eligible keys from"
                "the approved v59/v58 manifests, 0 excluded keys. Upstream pin"
                "['MBZUAI/medix-rl-data@1ab805fac30e50527e9ff8644ce5ba7a663a6057']."
            ),
            "open-athena/seed155-mbzuai-medix-rl-data",
            "ec1563754bf4a9a30b315f70f50c00beb066eeaa",
            32,
            "2295cb8b042e7fcb9574a7ecd16aca1b8e0f4fc188f93b49b1f531a8ade61f81",
            ["cc"],
            "Upstream source license: cc",
        ),
        _release(
            SourceOrigin.DATAJUICER,
            "VeriSciQA",
            None,
            None,
            "datajuicer/VeriSciQA",
            "science-vision-qa",
            ("vision", "science", "chat"),
            (
                "Repaired seed-rollout chat TaskSpecs for datajuicer/VeriSciQA: 32 distinct eligible keys from"
                "the approved v59/v58 manifests, 0 excluded keys. Upstream pin"
                "['datajuicer/VeriSciQA@4bcedd981e57436242fa95ae07ef01ed90b52d65']."
            ),
            "open-athena/seed155-datajuicer-verisciqa",
            "1d2c3c087718a191eb8d4994d73f87d5a0acc5a1",
            32,
            "50475f1fb7a77699726994851ebd649bd5a0d3baba256926f33156b1f020dfc3",
            ["cc-by-sa-4.0"],
            "Upstream source license: cc-by-sa-4.0",
        ),
        _release(
            SourceOrigin.EXTREME1228,
            "ScaleCUA",
            None,
            None,
            "extreme1228/ScaleCUA",
            "computer-use",
            ("agentic", "computer-use"),
            (
                "Repaired seed-rollout agentic TaskSpecs for extreme1228/ScaleCUA: 4 distinct eligible keys from"
                "the approved v59/v58 manifests, 0 excluded keys. Upstream pin"
                "['extreme1228/ScaleCUA@ca4266e614883a8bed5b8e9caf4f0fcbccb6a023']."
            ),
            "open-athena/seed155-extreme1228-scalecua",
            "86563324afa7cbc4876981aef144c147f8193d0c",
            4,
            "b1397647f372068cde56297fe805398b2677bea832ba06b3974d0f24a5bca8e6",
            [],
            "Upstream source license: none declared at the pinned upstream card",
        ),
        _cua_gym_source(),
    ]
