# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Repaired RL datasets from the #155 rollout (agentic v59 / chat v58) imported as canonical TaskSpecs.

Each source imports the private open-athena release built from the approved manifest's distinct eligible
keys and the pinned repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. The release rows preserve the
production pools' repaired TaskSpecs (task content, environment, tools and graders). License receipts
quote the upstream source license at the pinned upstream revision.
"""

import ast
import base64
import re
import sys
from dataclasses import replace

from finestore.rl.curation import huggingface_dataset_url
from finestore.rl.licenses import (
    LICENSE_RESOLVER_VERSION,
    LicenseEvidence,
    LicenseReceipt,
)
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
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

REPAIR_COMMIT = "2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9"
RELEASE_VERSION = "2026.12.24.2"
RESOLVED_AT = "2026-12-25T05:05:00+00:00"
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
        build_path="Pinned repaired #155 rollout TaskSpec release",
        data_restriction=DataRestriction.OPEN,
        family="computer-use",
        tags=("agentic", "computer-use", "vision"),
        task_format=TaskFormat.TASKCOMPENDIUM,
        upstream_url=huggingface_dataset_url(CUA_GYM_REPO, CUA_GYM_REVISION),
        license_receipt=_license_receipt(
            "xlangai:CUA-Gym",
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
            " 201, unsupported_reward_signature: 38, missing_verify_task: 9); repair commit"
            " 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin"
            " ['3c021d06e2b01bbb6ad28cfddec41d856e4a78c5']. Private canonical release"
            f" {CUA_GYM_REPO}@{CUA_GYM_REVISION}. The declaration stages initial_setup.py under"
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
    source_id,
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
    *,
    release_version=RELEASE_VERSION,
):
    cohort = PrebuiltCohort(
        name=source_id.replace(":", "-").replace("/", "-").replace("@", "-").lower(),
        version=release_version,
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
        build_path="Pinned repaired #155 rollout TaskSpec release",
        data_restriction=DataRestriction.OPEN,
        family=family,
        tags=tags,
        task_format=TaskFormat.TASKCOMPENDIUM,
        upstream_url=huggingface_dataset_url(repo, revision),
        license_receipt=_license_receipt(source_id, repo, revision, readme_sha256, license_ids, license_line),
        notes=notes,
    )
    return RlDataSource(info=replace(info, dataset=cohort.dataset), config=cohort, pipeline=import_canonical_prebuilt)


def sources() -> list[RlDataSource]:
    return [
        _release(
            "AI-Institute-BSC:SystemVerilog-RL-12k",
            SourceOrigin.AI_INSTITUTE_BSC,
            "SystemVerilog-RL-12k",
            None,
            None,
            "AI-Institute-BSC/SystemVerilog-RL-12k",
            "hardware-design",
            ("agentic", "systemverilog", "verilog"),
            "Repaired #155 agentic TaskSpecs for AI-Institute-BSC/SystemVerilog-RL-12k: 10,565 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['AI-Institute-BSC/SystemVerilog-RL-12k@68e44713d828dd25867b00303439c4f7044f6e5f']. Private canonical release open-athena/seed155-ai-institute-bsc-systemverilog-rl-12k@b5f6588373601819a98003602afc98be29fd0b2c.",
            "open-athena/seed155-ai-institute-bsc-systemverilog-rl-12k",
            "b5f6588373601819a98003602afc98be29fd0b2c",
            10565,
            "8d4161c4033bf8a5ea3e2bd5a355d8bb74251136588c5e2d67a086e95c54d269",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "ByteDance-Seed:BeyondAIME@fuzzed",
            SourceOrigin.BYTEDANCE_SEED,
            "BeyondAIME",
            None,
            "fuzzed",
            "ByteDance-Seed/BeyondAIME (fuzzed)",
            "math-answer",
            ("agentic", "math", "fuzzed"),
            "Repaired #155 agentic TaskSpecs for ByteDance-Seed/BeyondAIME (fuzzed): 56 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['ByteDance-Seed/BeyondAIME@c705198ae1043810b1e1693bd879250b51a7a523+fuzzed:rdolmedo/synth-data@d1498ae96e77276766eb06f653e2a4a7b3d4d9ef']. Private canonical release open-athena/seed155-bytedance-seed-beyondaime-fuzzed@b345a5d03f1795ffc5563e1623f8c5fd9cb5669f.",
            "open-athena/seed155-bytedance-seed-beyondaime-fuzzed",
            "b345a5d03f1795ffc5563e1623f8c5fd9cb5669f",
            56,
            "49c72a863da04cae85f23cb8323bbe9b77a456384f83c35a719f5c7c23c6fd64",
            ["cc0-1.0"],
            "Upstream source license: cc0-1.0",
        ),
        _release(
            "FineEnvs:geoguesser-tasks",
            SourceOrigin.FINEENVS,
            "geoguesser-tasks",
            None,
            None,
            "FineEnvs/geoguesser-tasks",
            "vision-qa",
            ("agentic", "vision", "geo"),
            "Full upstream training split of FineEnvs/geoguesser-tasks converted to canonical TaskSpecs with the #155 repair: 3,452 upstream train rows, 3,448 published tasks, 4 dropped (not_offline_ready: 4); 24.9 GB parquet with inline panoramas; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['FineEnvs/geoguesser-tasks@d47fbdf0a69bc0c32e1a5d7006144e47cf7f684b']. Private canonical release open-athena/seed155-fineenvs-geoguesser-tasks@0e9ad216eb5111a894a6f899a68a07077b568e67.",
            "open-athena/seed155-fineenvs-geoguesser-tasks",
            "0e9ad216eb5111a894a6f899a68a07077b568e67",
            3448,
            "6815290009c09925daa0f17072d33b212ebde68525695651207f3f749bb65563",
            ["cc-by-sa-4.0"],
            "Upstream source license: cc-by-sa-4.0",
        ),
        _release(
            "PrincetonPLI:Goedel-Prover-V3-train/v3-repaired",
            SourceOrigin.PRINCETON_PLI,
            "Goedel-Prover-V3-train",
            "v3-repaired",
            None,
            "Goedel v3",
            "math-proof",
            ("agentic", "lean", "theorem-proving"),
            "Repaired #155 agentic TaskSpecs for Goedel v3: 209 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['PrincetonPLI/Goedel-Prover-V3-train@2205e193110016515f81a5a799e2526910159add']. Private canonical release open-athena/seed155-goedel-v3@b6860f421c145ce82261f48f7f99ba1fee1a35e4.",
            "open-athena/seed155-goedel-v3",
            "b6860f421c145ce82261f48f7f99ba1fee1a35e4",
            209,
            "835fed8e2817a8099a7d8d9b232862e54fd19dcd7d17bd1f9da76a33e67473d9",
            ["cc-by-sa-4.0"],
            "Upstream source license: cc-by-sa-4.0",
        ),
        _release(
            "GoedelLM:RL_dataset_V2/lean4_completion",
            SourceOrigin.GOEDEL_LM,
            "RL_dataset_V2",
            "lean4_completion",
            None,
            "GoedelLM:RL_dataset_V2/lean4_completion",
            "math-proof",
            ("agentic", "lean", "theorem-proving"),
            "Repaired #155 agentic TaskSpecs for GoedelLM:RL_dataset_V2/lean4_completion: 19,969 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['Goedel-LM/RL_dataset_V2@5c99dce377f387bd271d726f205e69380b792a9d']. Private canonical release open-athena/seed155-goedellm-rl-dataset-v2-lean4-completion@bef7035246fba066bf8a5b7a9e062b9c58aaaeb9.",
            "open-athena/seed155-goedellm-rl-dataset-v2-lean4-completion",
            "bef7035246fba066bf8a5b7a9e062b9c58aaaeb9",
            19969,
            "1276c1976f17248db663d7dd1df04096098f01fcbebfe8a15d35d23cbbbee8a3",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "GoedelLM:RL_dataset_V2/lean4_revision",
            SourceOrigin.GOEDEL_LM,
            "RL_dataset_V2",
            "lean4_revision",
            None,
            "GoedelLM:RL_dataset_V2/lean4_revision",
            "math-proof",
            ("agentic", "lean", "theorem-proving"),
            "Repaired #155 agentic TaskSpecs for GoedelLM:RL_dataset_V2/lean4_revision: 19,971 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['Goedel-LM/RL_dataset_V2@5c99dce377f387bd271d726f205e69380b792a9d']. Private canonical release open-athena/seed155-goedellm-rl-dataset-v2-lean4-revision@29a8ce441e284684790569f93279c46e4287fde9.",
            "open-athena/seed155-goedellm-rl-dataset-v2-lean4-revision",
            "29a8ce441e284684790569f93279c46e4287fde9",
            19971,
            "fd6b633e442c578086ceadcb002d8a96288c94c03f90d009d74972cb7f89053e",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "MBZUAI:medix-rl-data",
            SourceOrigin.MBZUAI,
            "medix-rl-data",
            None,
            None,
            "MBZUAI/medix-rl-data",
            "medical-vision-qa",
            ("vision", "medical"),
            "Full upstream training split of MBZUAI/medix-rl-data converted to canonical TaskSpecs with the #155 repair: 51,335 upstream train rows, 51,010 published tasks, 325 dropped (ineligible_medical_content: 313, image_bounds: 12); 22.8 GB parquet; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['MBZUAI/medix-rl-data@1ab805fac30e50527e9ff8644ce5ba7a663a6057']. Private canonical release open-athena/seed155-mbzuai-medix-rl-data@24720f6b2835e10383f7d6de66113b13941b0f54.",
            "open-athena/seed155-mbzuai-medix-rl-data",
            "24720f6b2835e10383f7d6de66113b13941b0f54",
            51010,
            "600797f8b691344c40d12071f4ecfb6c8289e6d09b81f6087a547fc2b7018869",
            ["cc"],
            "Upstream source license: cc",
        ),
        _release(
            "Praha-Labs:tikz-qwen4-datikz-422k",
            SourceOrigin.PRAHA_LABS,
            "tikz-qwen4-datikz-422k",
            None,
            None,
            "Praha-Labs/tikz-qwen4-datikz-422k",
            "diagram-rendering",
            ("agentic", "tikz", "latex"),
            "Repaired #155 agentic TaskSpecs for Praha-Labs/tikz-qwen4-datikz-422k: 20,000 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['Praha-Labs/tikz-qwen4-datikz-422k@e28d09cbdd717dfc0cb3e7b219135132fd446bf3']. Private canonical release open-athena/seed155-praha-labs-tikz-qwen4-datikz-422k@fad4884d86e5640236264a99ad991855929f5a9e.",
            "open-athena/seed155-praha-labs-tikz-qwen4-datikz-422k",
            "fad4884d86e5640236264a99ad991855929f5a9e",
            20000,
            "87d10022fd1332daaae92719b544f572605f1d7df7e5d7613d9179a1a3021d9e",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "Tiger-lab:WebInstruct-verified",
            SourceOrigin.TIGER_LAB,
            "WebInstruct-verified",
            None,
            None,
            "TIGER-Lab/WebInstruct-verified",
            "instruction-following",
            ("agentic", "math", "instruction-following"),
            "Repaired #155 agentic TaskSpecs for TIGER-Lab/WebInstruct-verified: 19,881 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['TIGER-Lab/WebInstruct-verified@3e8a350b3a935d68fe70bdf379692500abc9ff51']. Private canonical release open-athena/seed155-tiger-lab-webinstruct-verified@cbaf09eee6238049d453035426d13c8da71b1c65.",
            "open-athena/seed155-tiger-lab-webinstruct-verified",
            "cbaf09eee6238049d453035426d13c8da71b1c65",
            19881,
            "5de902d2e352a496e8c71fd3853c3442beea9263f90a5c2220b6b7719f52924a",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "TaskTrove:laion__nemotron-gym-instruction-following-citation-v2",
            SourceOrigin.TASKTROVE,
            "laion__nemotron-gym-instruction-following-citation-v2",
            None,
            None,
            "TaskTrove:laion__nemotron-gym-instruction-following-citation-v2",
            "instruction-following",
            ("agentic", "instruction-following"),
            "Repaired #155 agentic TaskSpecs for TaskTrove:laion__nemotron-gym-instruction-following-citation-v2: 9,033 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['open-thoughts/TaskTrove@02923004846e4e73862c20962f823a6d05100e7a']. Private canonical release open-athena/seed155-tasktrove-laion-nemotron-gym-instruction-following-citation-v2@3fe864c221ffe2279f794390e64f73bb229363d1.",
            "open-athena/seed155-tasktrove-laion-nemotron-gym-instruction-following-citation-v2",
            "3fe864c221ffe2279f794390e64f73bb229363d1",
            9033,
            "6649bf90c0957380cf627e30a7d7ef0c0e4331344acf00a970237885fb5aedda",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "TaskTrove:laion__nemotron-gym-instruction-following-freeform-v2",
            SourceOrigin.TASKTROVE,
            "laion__nemotron-gym-instruction-following-freeform-v2",
            None,
            None,
            "TaskTrove:laion__nemotron-gym-instruction-following-freeform-v2",
            "instruction-following",
            ("agentic", "instruction-following"),
            "Repaired #155 agentic TaskSpecs for TaskTrove:laion__nemotron-gym-instruction-following-freeform-v2: 8,869 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['open-thoughts/TaskTrove@02923004846e4e73862c20962f823a6d05100e7a']. Private canonical release open-athena/seed155-tasktrove-laion-nemotron-gym-instruction-following-freeform-v2@e1ce6767a1c9700e1e21b7af9abec76b148410ff.",
            "open-athena/seed155-tasktrove-laion-nemotron-gym-instruction-following-freeform-v2",
            "e1ce6767a1c9700e1e21b7af9abec76b148410ff",
            8869,
            "83c83a43037499ff8fc6183fc780fb2be54ecb1cba0b944b0ff7bf364aa49cce",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "TaskTrove:laion__toolscale-v4",
            SourceOrigin.TASKTROVE,
            "laion__toolscale-v4",
            None,
            None,
            "TaskTrove:laion__toolscale-v4",
            "tool-use",
            ("agentic", "tool-use"),
            "Repaired #155 agentic TaskSpecs for TaskTrove:laion__toolscale-v4: 4,048 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['open-thoughts/TaskTrove@02923004846e4e73862c20962f823a6d05100e7a']. Private canonical release open-athena/seed155-tasktrove-laion-toolscale-v4@194a6006e8d38c0405a7bd0a0d7bb5e618f91b51.",
            "open-athena/seed155-tasktrove-laion-toolscale-v4",
            "194a6006e8d38c0405a7bd0a0d7bb5e618f91b51",
            4048,
            "73095c4935a620c8c8d43b41e3d6591a883d7e6310717829377c794f98bb8f54",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "alea-institute:alea-web-svg",
            SourceOrigin.ALEA_INSTITUTE,
            "alea-web-svg",
            None,
            None,
            "alea-institute/alea-web-svg",
            "svg-rendering",
            ("agentic", "svg", "geometry"),
            "Repaired #155 agentic TaskSpecs for alea-institute/alea-web-svg: 20,000 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['alea-institute/alea-web-svg@f09291b2fc865ffaab910faa1ca96d64dbd18d4d']. Private canonical release open-athena/seed155-alea-institute-alea-web-svg@f9f05e4767f9c739c46c93817576874e8694e7e1.",
            "open-athena/seed155-alea-institute-alea-web-svg",
            "f9f05e4767f9c739c46c93817576874e8694e7e1",
            20000,
            "c428fc7ab691afd086f3b59b76f9c6ac0a9d1b08ec1719efca61b3dfba6afb5b",
            ["cc-by-4.0"],
            "Upstream source license: cc-by-4.0",
        ),
        _release(
            "ccore:ThreeJS-3D-Scenes-v2",
            SourceOrigin.CCORE,
            "ThreeJS-3D-Scenes-v2",
            None,
            None,
            "ccore/ThreeJS-3D-Scenes-v2",
            "threejs",
            ("agentic", "threejs", "web"),
            "Repaired #155 agentic TaskSpecs for ccore/ThreeJS-3D-Scenes-v2: 5,000 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['370b2cf95727666a3ac570f7fdb3f63f4552d382']. Private canonical release open-athena/seed155-ccore-threejs-3d-scenes-v2@02874d7a5f313879e6c76ad0880eb0ec38146cee.",
            "open-athena/seed155-ccore-threejs-3d-scenes-v2",
            "02874d7a5f313879e6c76ad0880eb0ec38146cee",
            5000,
            "ec175348833a71430dfdcf60f8c2f2800c018d6a70eb09a9d8464299075c86d7",
            ["mit"],
            "Upstream source license: mit",
        ),
        _release(
            "crawlshark:text-to-svg",
            SourceOrigin.CRAWLSHARK,
            "text-to-svg",
            None,
            None,
            "crawlshark/text-to-svg",
            "svg-rendering",
            ("agentic", "svg", "drawing"),
            "Repaired #155 agentic TaskSpecs for crawlshark/text-to-svg: 20,000 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['crawlshark/text-to-svg@83cc50128306547b9cd57db5cf962f427dcb553b']. Private canonical release open-athena/seed155-crawlshark-text-to-svg@1739235ee81a8976c875a6766eebfdf0d3aad3e6.",
            "open-athena/seed155-crawlshark-text-to-svg",
            "1739235ee81a8976c875a6766eebfdf0d3aad3e6",
            20000,
            "02e3ff4c74cc2ef609cfb9daab5569cd88d37286e89b103a7212ae7c982ebc6d",
            ["cc-by-sa-4.0"],
            "Upstream source license: cc-by-sa-4.0",
        ),
        _release(
            "datajuicer:VeriSciQA",
            SourceOrigin.DATAJUICER,
            "VeriSciQA",
            None,
            None,
            "datajuicer/VeriSciQA",
            "science-vision-qa",
            ("vision", "science"),
            "Full upstream training split of datajuicer/VeriSciQA converted to canonical TaskSpecs with the #155 repair: 20,272 upstream train rows, 20,090 published tasks, 182 dropped (ineligible_medical_or_leak_content: 182); repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['datajuicer/VeriSciQA@4bcedd981e57436242fa95ae07ef01ed90b52d65']. Private canonical release open-athena/seed155-datajuicer-verisciqa@2eca1725bad66e6830aa6fee6cda64599effb613.",
            "open-athena/seed155-datajuicer-verisciqa",
            "2eca1725bad66e6830aa6fee6cda64599effb613",
            20090,
            "b4f240ed6ecad805c5d4d4a9fd49c51a0e1f3919a82b36affc318ad16d872a57",
            ["cc-by-sa-4.0"],
            "Upstream source license: cc-by-sa-4.0",
        ),
        _release(
            "dattasid:draftforge-cad-engineering-drawings",
            SourceOrigin.DATTASID,
            "draftforge-cad-engineering-drawings",
            None,
            None,
            "dattasid/draftforge-cad-engineering-drawings",
            "cad",
            ("agentic", "cad", "vision"),
            "Full upstream training split of dattasid/draftforge-cad-engineering-drawings converted to canonical TaskSpecs with the #155 repair: 21,918 upstream train rows, 21,916 published tasks, 2 dropped (oversized_image: 2); repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['dattasid/draftforge-cad-engineering-drawings@0bc085237c4abea45accacb01b27525e95417dc7']. Private canonical release open-athena/seed155-dattasid-draftforge-cad-engineering-drawings-repair-2fb25f65@28387cc4effafdb0ab785e89d18edacd970cdb8a.",
            "open-athena/seed155-dattasid-draftforge-cad-engineering-drawings-repair-2fb25f65",
            "28387cc4effafdb0ab785e89d18edacd970cdb8a",
            21916,
            "bb4064a5d1f66cb7f92f1b28bb9e4a6a451c172f1e22ab029896e24ea0cddff2",
            ["cc-by-4.0"],
            "Upstream source license: cc-by-4.0",
        ),
        _release(
            "extreme1228:ScaleCUA",
            SourceOrigin.EXTREME1228,
            "ScaleCUA",
            None,
            None,
            "extreme1228/ScaleCUA",
            "computer-use",
            ("agentic", "computer-use"),
            "Full upstream training split of extreme1228/ScaleCUA converted to canonical TaskSpecs with the #155 repair: 4,552 upstream train rows, 3,048 published tasks, 1,504 dropped (unsupported_setup: 1,348, missing_evaluator: 59, restricted_instruction: 56, missing_evaluator_source: 41); repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['extreme1228/ScaleCUA@ca4266e614883a8bed5b8e9caf4f0fcbccb6a023']. Private canonical release open-athena/seed155-extreme1228-scalecua@f33f728736e79aecd7e0348c382bbd6df12e48c9.",
            "open-athena/seed155-extreme1228-scalecua",
            "f33f728736e79aecd7e0348c382bbd6df12e48c9",
            3048,
            "2d6a009c60e0b004a57f10b18bc048675fd6e6011a7d03307f80197fa6ab6618",
            [],
            "Upstream source license: none declared at the pinned upstream card",
        ),
        _release(
            "kyhe:spec-first-geometry-tikz",
            SourceOrigin.KYHE,
            "spec-first-geometry-tikz",
            None,
            None,
            "kyhe/spec-first-geometry-tikz",
            "diagram-rendering",
            ("agentic", "tikz", "geometry"),
            "Repaired #155 agentic TaskSpecs for kyhe/spec-first-geometry-tikz: 16,242 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['kyhe/spec-first-geometry-tikz@7656a85f9dedd2338c310cf5c85f37064757f8bb']. Private canonical release open-athena/seed155-kyhe-spec-first-geometry-tikz@9eae2567bc20050b1a31f1023e4cd69a525223c1.",
            "open-athena/seed155-kyhe-spec-first-geometry-tikz",
            "9eae2567bc20050b1a31f1023e4cd69a525223c1",
            16242,
            "e65f6148d5f28d67239edbb45e40a3609c67a0302e1450af1a5be1ed55facd94",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "marcusm117:ProofNet-Verified@fuzzed",
            SourceOrigin.MARCUSM117,
            "ProofNet-Verified",
            None,
            "fuzzed",
            "marcusm117:ProofNet-Verified (fuzzed)",
            "math-proof",
            ("agentic", "lean", "theorem-proving", "fuzzed"),
            "Repaired #155 agentic TaskSpecs for marcusm117:ProofNet-Verified (fuzzed): 69 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['marcusm117/ProofNet-Verified@08d4c516eb92d2c1442612a1e5afd5d25d86f4e4+fuzzed:rdolmedo/synth-data@d1498ae96e77276766eb06f653e2a4a7b3d4d9ef']. Private canonical release open-athena/seed155-marcusm117-proofnet-verified-fuzzed@8d6acf38418b5ad6473fa09c41b5cb5e6af02213.",
            "open-athena/seed155-marcusm117-proofnet-verified-fuzzed",
            "8d6acf38418b5ad6473fa09c41b5cb5e6af02213",
            69,
            "aff1be81cf267db22309c56ddb082a3fd040ef0b35f8fb40073ddcb8df8813c2",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "Nvidia:Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1",
            SourceOrigin.NVIDIA,
            "Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1",
            None,
            None,
            "nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1",
            "tool-use",
            ("agentic", "tool-use", "conversational"),
            "Repaired #155 agentic TaskSpecs for nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1: 20,000 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['nvidia/Nemotron-RL-Agentic-Conversational-Tool-Use-Seed-v1@9715a833ae2de4863e321067211f25efe42f6ebe']. Private canonical release open-athena/seed155-nvidia-nemotron-rl-agentic-conversational-tool-use-seed-v1@c3876887ed3625e9146d89f91c48044d23d13795.",
            "open-athena/seed155-nvidia-nemotron-rl-agentic-conversational-tool-use-seed-v1",
            "c3876887ed3625e9146d89f91c48044d23d13795",
            20000,
            "bc8e9a3285778dddb55e9266250fa928f275020eb8a639252f930d0c15f524f7",
            ["openmdw-1.1"],
            "Upstream source license: openmdw-1.1",
        ),
        _release(
            "piyushgupta53:english-to-latex-notation-sft",
            SourceOrigin.PIYUSHGUPTA53,
            "english-to-latex-notation-sft",
            None,
            None,
            "piyushgupta53:english-to-latex-notation-sft",
            "math-notation",
            ("agentic", "latex", "math"),
            "Repaired #155 agentic TaskSpecs for piyushgupta53:english-to-latex-notation-sft: 20,000 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['piyushgupta53/english-to-latex-notation-sft@9301953a5c7928b4a6cc34f1eb5ac580bf2228b9']. Private canonical release open-athena/seed155-piyushgupta53-english-to-latex-notation-sft@dda21a1f3347ca6e4b0fb2a9eb49546a8a30a686.",
            "open-athena/seed155-piyushgupta53-english-to-latex-notation-sft",
            "dda21a1f3347ca6e4b0fb2a9eb49546a8a30a686",
            20000,
            "b3d371f6a107bfb1af9454f1441e0d9ed7ee980bc613addd4cfc948463296c10",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "project-numina:Kimina-Prover-Promptset",
            SourceOrigin.PROJECT_NUMINA,
            "Kimina-Prover-Promptset",
            None,
            None,
            "project-numina/Kimina-Prover-Promptset",
            "math-proof",
            ("agentic", "lean", "theorem-proving"),
            "Repaired #155 agentic TaskSpecs for project-numina/Kimina-Prover-Promptset: 19,789 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['project-numina/Kimina-Prover-Promptset@3009c548d90160d0f5e963d72238610c6732f812']. Private canonical release open-athena/seed155-project-numina-kimina-prover-promptset@79cc361cd34b71518fbabb4e48e7f1c19925c84f.",
            "open-athena/seed155-project-numina-kimina-prover-promptset",
            "79cc361cd34b71518fbabb4e48e7f1c19925c84f",
            19789,
            "52c5572276bf61d74ac805ca8ed277288cde7792bba31c9b9e27026ba6063a20",
            [],
            "Upstream source license: none declared at the pinned upstream card",
        ),
        _release(
            "sagawa:ZINC-canonicalized",
            SourceOrigin.SAGAWA,
            "ZINC-canonicalized",
            None,
            None,
            "sagawa/ZINC-canonicalized",
            "chemistry",
            ("agentic", "chemistry", "smiles"),
            "Repaired #155 agentic TaskSpecs for sagawa/ZINC-canonicalized: 20,000 distinct eligible keys from the approved v59/v58 manifests, 0 excluded keys; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['sagawa/ZINC-canonicalized@5497e797c551617bc1d94a859e4f3429f3d0b32d']. Private canonical release open-athena/seed155-sagawa-zinc-canonicalized@cd42695a6636f350d08beccad159cf77a86f3023.",
            "open-athena/seed155-sagawa-zinc-canonicalized",
            "cd42695a6636f350d08beccad159cf77a86f3023",
            20000,
            "2128106478001b8fd2c9dda5608d00b0276414c1787407564fa1b0d6d1ebbda4",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
        ),
        _release(
            "vinod-anbalagan:chart-reasoning-verified",
            SourceOrigin.VINOD_ANBALAGAN,
            "chart-reasoning-verified",
            None,
            None,
            "vinod-anbalagan/chart-reasoning-verified",
            "chart-reasoning",
            ("agentic", "vision", "chart"),
            "Full upstream training split of vinod-anbalagan/chart-reasoning-verified converted to canonical TaskSpecs with the #155 repair: 6,883 upstream train rows, 6,883 published tasks, 0 dropped; repair commit 2fb25f65da43e14e3d178d8a85cd5dcbf571c0e9. Upstream pin ['vinod-anbalagan/chart-reasoning-verified@05eaa0153e41abcdcc76879bbcc1f6b0db3e2f27']. Private canonical release open-athena/seed155-vinod-anbalagan-chart-reasoning-verified-repair-2fb25f65@66b7f7e190e2df681472cc894bf616dbcb4285df.",
            "open-athena/seed155-vinod-anbalagan-chart-reasoning-verified-repair-2fb25f65",
            "66b7f7e190e2df681472cc894bf616dbcb4285df",
            6883,
            "6cafb25541ce6e4be255eab9725445ddb95610376c89f986cbdbdb6cecc62f25",
            ["cc-by-4.0"],
            "Upstream source license: cc-by-4.0",
        ),
        _release(
            "LiberCoders:CLI-Gym",
            SourceOrigin.LIBERCODERS,
            "CLI-Gym",
            None,
            None,
            "LiberCoders/CLI-Gym",
            "terminal",
            ("agentic", "terminal"),
            (
                "Repaired #155 agentic TaskSpecs for CLI-Gym: 1,655 distinct eligible keys from the approved"
                " v59/v58 manifests, 0 excluded keys; repair commit"
                f" {REPAIR_COMMIT}. Upstream pin"
                " ['LiberCoders/CLI-Gym@552945c5aaf07d9715549a798c98ee13bb5b7f06']."
                " Private canonical release"
                " open-athena/seed155-cli-gym-repair-2fb25f65@0e6494f16758511a5399747e9294b87cb437b0e6."
            ),
            "open-athena/seed155-cli-gym-repair-2fb25f65",
            "0e6494f16758511a5399747e9294b87cb437b0e6",
            1655,
            "e5678e9e5433e7826c99231faa960627e9300772f9a582c645d21f67182df930",
            ["apache-2.0"],
            "Upstream source license: apache-2.0",
            release_version="2026.12.25.2",
        ),
        _release(
            "Nvidia:Nemotron-RL-Finance-Tool-Calling-v1",
            SourceOrigin.NVIDIA,
            "Nemotron-RL-Finance-Tool-Calling-v1",
            None,
            None,
            "nvidia/Nemotron-RL-Finance-Tool-Calling-v1",
            "finance",
            ("agentic", "finance", "tool-use"),
            (
                "Repaired #155 agentic TaskSpecs for nvidia/Nemotron-RL-Finance-Tool-Calling-v1, the full"
                " upstream training split and replacement for the excluded Agentic-Finance cohort: 90,307"
                " distinct eligible keys, 0 dropped; repair commit"
                f" {REPAIR_COMMIT}. Upstream pin"
                " ['nvidia/Nemotron-RL-Finance-Tool-Calling-v1@1df6491d013a39359d94eeaccf993f4f31cdb742']."
                " Private canonical release"
                " open-athena/seed155-nvidia-nemotron-rl-finance-tool-calling-v1-repair-2fb25f65@"
                "fd5e1978a2d8fdafa49719207cb97562eb6db579."
            ),
            "open-athena/seed155-nvidia-nemotron-rl-finance-tool-calling-v1-repair-2fb25f65",
            "fd5e1978a2d8fdafa49719207cb97562eb6db579",
            90307,
            "ebedf9ea9b8b48e753a0bccc510cb960ace68035c133dffb4a5f039fdf957861",
            ["openmdw-1.1"],
            "Upstream source license: openmdw-1.1",
        ),
        _release(
            "ProgramGym:programgym-1648",
            SourceOrigin.PROGRAMGYM,
            "programgym-1648",
            None,
            None,
            "ProgramGym/programgym-1648",
            "terminal",
            ("agentic", "terminal"),
            (
                "Approved #155 seed rollout task bindings converted to canonical TaskSpecs for"
                " ProgramGym/programgym-1648: the four native workspace cases proven by #155 across all"
                " eight teachers, from the approved v59/v58 manifests; proof hold lifted after #155 closed"
                " 8/8 with 32 Hublot-confirmed grades; repair commit"
                f" {REPAIR_COMMIT}. Upstream pin"
                " ['ProgramGym/programgym-1648@f5316a06083461745124f8e12b290b4733356402']. Private canonical"
                " release open-athena/seed155-programgym-programgym-1648@e3e6e8101e71031054cd9fef4581cae621ff1d7b."
            ),
            "open-athena/seed155-programgym-programgym-1648",
            "e3e6e8101e71031054cd9fef4581cae621ff1d7b",
            4,
            "b8cb21ee1095e499748f334a2a50b11de2bf97fda99258c37f78bf3a6cef25ce",
            ["mit"],
            "Upstream source license: mit",
            release_version="2026.12.25.2",
        ),
        _cua_gym_source(),
    ]
