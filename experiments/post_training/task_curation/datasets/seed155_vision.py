# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repaired seed-rollout vision datasets imported at their pinned canonical TaskSpec releases.

Each source imports the private open-athena release built from its full upstream training split
under the module's repair commit. License receipts quote the license line on the pinned release
card, recorded from the upstream source's license declaration.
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
RELEASE_VERSION = "2026.12.24.2"
RESOLVED_AT = "2026-12-25T05:05:00+00:00"
RELEASE_BUILD_PATH = "Pinned repaired seed-rollout TaskSpec release"
CUA_GYM_SOURCE_ID = source_identifier(SourceOrigin.XLANGAI, "CUA-Gym", None, None)
CUA_GYM_REPO = "open-athena/seed155-xlangai-cua-gym-repair-2fb25f65"
CUA_GYM_REVISION = "9ca94680c04e315958974026a6e2b8403ddce777"
CUA_GYM_README_SHA256 = "a9cf0d786176d13e6741140345ec437ea2f32b84e5785777349341189b2c6e3b"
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
    if len(commands) not in (2, 3) or commands[1].strip() != CUA_GYM_SETUP_COMMAND:
        raise ValueError(f"{task.id}: unexpected CUA-Gym setup commands {commands!r}")
    combined = f"set -eu\npython3 /{CUA_GYM_STAGED_SETUP_RESOURCE}"
    if len(commands) == 3:
        combined = f"{combined}\n{commands[2]}"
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
            "Full upstream training split of xlangai/CUA-Gym converted to canonical TaskSpecs with the"
            " #155 repair: 10,910 upstream train rows, 1,758 published tasks, 9,152 dropped"
            " (unsupported_app_type: 8,334, needs_native_setup_adapter: 570, restricted_instruction:"
            " 201, unsupported_reward_signature: 38, missing_verify_task: 9). Upstream pin"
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
                "Full upstream training split of FineEnvs/geoguesser-tasks converted to canonical TaskSpecs"
                " with the #155 repair: 3,452 upstream train rows, 3,448 published tasks, 4 dropped"
                " (not_offline_ready: 4); 24.9 GB parquet with inline panoramas. Upstream pin"
                " ['FineEnvs/geoguesser-tasks@d47fbdf0a69bc0c32e1a5d7006144e47cf7f684b']."
            ),
            "open-athena/seed155-fineenvs-geoguesser-tasks",
            "0e9ad216eb5111a894a6f899a68a07077b568e67",
            3448,
            "6815290009c09925daa0f17072d33b212ebde68525695651207f3f749bb65563",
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
            ("vision", "medical"),
            (
                "Full upstream training split of MBZUAI/medix-rl-data converted to canonical TaskSpecs with"
                " the #155 repair: 51,335 upstream train rows, 51,010 published tasks, 325 dropped"
                " (ineligible_medical_content: 313, image_bounds: 12); 22.8 GB parquet. Upstream pin"
                " ['MBZUAI/medix-rl-data@1ab805fac30e50527e9ff8644ce5ba7a663a6057']."
            ),
            "open-athena/seed155-mbzuai-medix-rl-data",
            "24720f6b2835e10383f7d6de66113b13941b0f54",
            51010,
            "600797f8b691344c40d12071f4ecfb6c8289e6d09b81f6087a547fc2b7018869",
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
            ("vision", "science"),
            (
                "Full upstream training split of datajuicer/VeriSciQA converted to canonical TaskSpecs with"
                " the #155 repair: 20,272 upstream train rows, 20,090 published tasks, 182 dropped"
                " (ineligible_medical_or_leak_content: 182). Upstream pin"
                " ['datajuicer/VeriSciQA@4bcedd981e57436242fa95ae07ef01ed90b52d65']."
            ),
            "open-athena/seed155-datajuicer-verisciqa",
            "2eca1725bad66e6830aa6fee6cda64599effb613",
            20090,
            "b4f240ed6ecad805c5d4d4a9fd49c51a0e1f3919a82b36affc318ad16d872a57",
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
                "Full upstream training split of extreme1228/ScaleCUA converted to canonical TaskSpecs with"
                " the #155 repair: 4,552 upstream train rows, 3,048 published tasks, 1,504 dropped"
                " (unsupported_setup: 1,348, missing_evaluator: 59, restricted_instruction: 56,"
                " missing_evaluator_source: 41). Upstream pin"
                " ['extreme1228/ScaleCUA@ca4266e614883a8bed5b8e9caf4f0fcbccb6a023']."
            ),
            "open-athena/seed155-extreme1228-scalecua",
            "f33f728736e79aecd7e0348c382bbd6df12e48c9",
            3048,
            "2d6a009c60e0b004a57f10b18bc048675fd6e6011a7d03307f80197fa6ab6618",
            [],
            "Upstream source license: none declared at the pinned upstream card",
        ),
        _cua_gym_source(),
    ]
