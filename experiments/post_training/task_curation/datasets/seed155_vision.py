# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repaired seed-rollout vision datasets imported at their pinned canonical TaskSpec releases.

Each source imports the private open-athena release built from its full upstream training split
under the module's repair commit. License receipts quote the license line on the pinned release
card, recorded from the upstream source's license declaration.
"""

import ast
import base64
import re
import sys

from finestore.rl.curation import huggingface_dataset_url, source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.models import EnvironmentRequirements, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection, IntendedUse, RawRow

from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.prebuilt import (
    TASK_SPEC_COLUMN,
    PrebuiltCohort,
    import_canonical_prebuilt,
)
from experiments.post_training.task_curation.source import (
    EXCLUDED_TAG,
    RlDataSource,
    SourceInfo,
    SourceOrigin,
    TaskFormat,
)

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
CUA_GYM_ALLOWED_PYTHON_MODULES = frozenset(sys.stdlib_module_names) | frozenset({"openpyxl", "ezodf", "lxml"})
CUA_GYM_UNAVAILABLE_EXECUTABLES = frozenset(
    {
        "apt",
        "apt-get",
        "cargo",
        "chromium-browser",
        "code",
        "curl",
        "docker",
        "evince",
        "ffmpeg",
        "ffprobe",
        "gedit",
        "gimp",
        "git",
        "gnome-terminal",
        "java",
        "javac",
        "lsb_release",
        "nautilus",
        "node",
        "npm",
        "okular",
        "pip",
        "pip3",
        "rustc",
        "socat",
        "ssh-keygen",
        "sudo",
        "terraform",
        "vlc",
        "wget",
    }
)
CUA_GYM_SETUP_COMMAND_COUNTS = frozenset({2, 3})
CUA_GYM_CAPTURE_SETUP_COMMANDS = 3
CUA_GYM_BLOCKING_SETUP_CALLS = frozenset({"input"})
CUA_GYM_BLOCKING_SETUP_ATTRIBUTES = frozenset({"mainloop", "serve_forever"})
CUA_GYM_COMMAND_TOKEN_RE = re.compile(r"""^\s*(?:"([^"]+)"|'([^']+)'|([^\s]+))""")
CUA_GYM_COMMAND_SEPARATOR_RE = re.compile(r"(?:^|[;&|]\s*)([A-Za-z0-9_.-]+)\b")
CUA_GYM_WORKBOOK_PATH_RE = re.compile(r"""['"]([^'"\n]+\.(?:ods|xlsx|xls|csv))['"]""", re.IGNORECASE)
CUA_GYM_WORKBOOK_WRITE_RE = re.compile(
    r"\.save\s*\(|\.to_excel\s*\(|\.to_csv\s*\(|csv\.writer|DictWriter|writerow|writerows|shutil\.copy|\.write\s*\("
)


def _cua_gym_setup_resource_index(task: TaskSpec) -> int:
    matches = [index for index, resource in enumerate(task.resources.worker) if resource.path == CUA_GYM_SETUP_RESOURCE]
    if len(matches) != 1:
        raise ValueError(f"{task.id}: expected one {CUA_GYM_SETUP_RESOURCE} worker resource, found {len(matches)}")
    return matches[0]


def _cua_gym_setup_source(task: TaskSpec) -> str:
    resource = task.resources.worker[_cua_gym_setup_resource_index(task)]
    return base64.b64decode(resource.source.content_base64).decode("utf-8")


def _cua_gym_ast_string(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        return "".join(
            value.value for value in node.values if isinstance(value, ast.Constant) and isinstance(value.value, str)
        )
    return None


def _cua_gym_first_command_token(text: str) -> str | None:
    match = CUA_GYM_COMMAND_TOKEN_RE.match(text)
    if match is None:
        return None
    return next(group for group in match.groups() if group is not None)


def _cua_gym_missing_modules(tree: ast.AST) -> set[str]:
    missing: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in CUA_GYM_ALLOWED_PYTHON_MODULES:
                    missing.add(root)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            root = node.module.split(".")[0]
            if root not in CUA_GYM_ALLOWED_PYTHON_MODULES:
                missing.add(root)
    return missing


def _cua_gym_unavailable_executables(tree: ast.AST) -> set[str]:
    unavailable: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for argument in node.args:
                if isinstance(argument, ast.List | ast.Tuple) and argument.elts:
                    token = _cua_gym_ast_string(argument.elts[0])
                    if token in CUA_GYM_UNAVAILABLE_EXECUTABLES:
                        unavailable.add(token)
                value = _cua_gym_ast_string(argument)
                if value is not None and "\n" not in value.strip():
                    token = _cua_gym_first_command_token(value)
                    if token in CUA_GYM_UNAVAILABLE_EXECUTABLES:
                        unavailable.add(token)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            for match in CUA_GYM_COMMAND_SEPARATOR_RE.finditer(node.value):
                token = match.group(1)
                if token in CUA_GYM_UNAVAILABLE_EXECUTABLES:
                    unavailable.add(token)
    return unavailable


def _cua_gym_blocking_interactions(tree: ast.AST) -> set[str]:
    blocking: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            function = node.func
            name = (
                function.id
                if isinstance(function, ast.Name)
                else (function.attr if isinstance(function, ast.Attribute) else None)
            )
            if name in CUA_GYM_BLOCKING_SETUP_CALLS or name in CUA_GYM_BLOCKING_SETUP_ATTRIBUTES:
                blocking.add(name)
        elif isinstance(node, ast.While) and isinstance(node.test, ast.Constant) and node.test.value is True:
            blocking.add("while_true")
    return blocking


def _cua_gym_workbook_capture_rejection(task: TaskSpec, source: str) -> ImportRejection | None:
    if len(task.environment_requirements.setup_commands) != CUA_GYM_CAPTURE_SETUP_COMMANDS:
        return None
    workbook_paths = set(CUA_GYM_WORKBOOK_PATH_RE.findall(source))
    if len(workbook_paths) != 1:
        return ImportRejection(
            kind=ImportFailureKind.UNSUPPORTED,
            reason="ambiguous_workbook_capture",
            detail=f"{task.id}: workbook capture requires one spreadsheet path, found {len(workbook_paths)}",
        )
    if CUA_GYM_WORKBOOK_WRITE_RE.search(source) is None:
        return ImportRejection(
            kind=ImportFailureKind.UNSUPPORTED,
            reason="missing_workbook_creation",
            detail=f"{task.id}: setup creates no spreadsheet for workbook capture",
        )
    return None


def _cua_gym_setup_rejection(task: TaskSpec) -> ImportRejection | None:
    """Reject setup scripts that the pinned offline CUA-Gym image cannot run."""

    source = _cua_gym_setup_source(task)
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return ImportRejection(
            kind=ImportFailureKind.SOURCE_DEFECT, reason="invalid_setup_script", detail=f"{task.id}: {error}"
        )
    missing_modules = _cua_gym_missing_modules(tree)
    if missing_modules:
        return ImportRejection(
            kind=ImportFailureKind.UNSUPPORTED,
            reason="unsupported_setup_dependencies",
            detail=(
                f"{task.id}: setup imports modules not installed in the pinned image:"
                f" {', '.join(sorted(missing_modules))}"
            ),
        )
    unavailable_executables = _cua_gym_unavailable_executables(tree)
    if unavailable_executables:
        return ImportRejection(
            kind=ImportFailureKind.UNSUPPORTED,
            reason="unsupported_setup_binary",
            detail=(
                f"{task.id}: setup references executables not installed in the pinned image:"
                f" {', '.join(sorted(unavailable_executables))}"
            ),
        )
    blocking_interactions = _cua_gym_blocking_interactions(tree)
    if blocking_interactions:
        return ImportRejection(
            kind=ImportFailureKind.UNSUPPORTED,
            reason="unsupported_setup_interaction",
            detail=f"{task.id}: setup blocks on interactive work: {', '.join(sorted(blocking_interactions))}",
        )
    return _cua_gym_workbook_capture_rejection(task, source)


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

    setup_index = _cua_gym_setup_resource_index(task)
    worker = list(task.resources.worker)
    worker[setup_index] = worker[setup_index].model_copy(update={"path": CUA_GYM_STAGED_SETUP_RESOURCE})

    environment = _repair_cua_gym_dockerfile(task.environment_requirements)
    commands = list(environment.setup_commands)
    if len(commands) not in CUA_GYM_SETUP_COMMAND_COUNTS or commands[1].strip() != CUA_GYM_SETUP_COMMAND:
        raise ValueError(f"{task.id}: unexpected CUA-Gym setup commands {commands!r}")
    combined = f"set -eu\npython3 /{CUA_GYM_STAGED_SETUP_RESOURCE}"
    if len(commands) == CUA_GYM_CAPTURE_SETUP_COMMANDS:
        combined = f"{combined}\n{commands[2]}"
    updated_environment = environment.model_copy(update={"setup_commands": (commands[0], combined)})
    return task.model_copy(
        update={
            "environment_requirements": updated_environment,
            "resources": task.resources.model_copy(update={"worker": tuple(worker)}),
        }
    )


def convert_cua_gym_row(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    """Read a CUA-Gym canonical TaskSpec, drop unrunnable setups, and repair the rest."""
    task = TaskSpec.model_validate_json(row.data[TASK_SPEC_COLUMN])
    if rejection := _cua_gym_setup_rejection(task):
        return rejection
    return repair_cua_gym_task(task)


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
            " skips only the resource-dependent command. Conversion rejects tasks whose setup script"
            " imports modules, invokes executables, or requests interactive or ambiguous workbook"
            " capture that the pinned offline CUA-Gym image cannot run."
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
            ("vision", "medical", EXCLUDED_TAG),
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
            ("agentic", "computer-use", EXCLUDED_TAG),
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
