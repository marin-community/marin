# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Rebuild CalibForge V1 as a snapshot-safe cohort.

The native cohort bakes per-task data and dependencies into 2,181 distinct
build contexts. The rebuild lowers every decontaminated task onto a small
fixed set of base images, moving the task's files and dependency installs
into a setup script that runs at sandbox start — so a whole cohort needs a
handful of snapshots instead of one per task. Tasks whose archived verifier
installs packages at grade time instead bake those packages into their image
build, because the controls deny machine network at start. Anything the fixed
bases cannot serve is deferred with an explicit reason, never silently altered.
"""

import argparse
import base64
import gzip
import hashlib
import io
import json
import re
import shlex
import tarfile
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import MappingProxyType

import pyarrow as pa
import pyarrow.parquet as pq
import tomlkit
from harbor_config.models.task.config import EnvironmentConfig
from shellbox.image import DockerBuildContext, InlineFile, TaskResource
from shellbox.machine import CommandSemantics
from taskcompendium.importers.harbor.package import PACKAGE_REWARD
from taskcompendium.models import (
    AgentMachine,
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    PlainText,
    ResourceGroups,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
)
from tomlkit.items import Table

from experiments.post_training.task_curation.calibforge_fixtures import (
    FIXTURE_ARCHIVE,
    SETUP_ROOT,
    SETUP_SCRIPT,
    SETUP_SCRIPT_PREAMBLE,
    SHELL_METACHARACTERS,
    copy_commands,
    copy_target,
    fixture_generator,
    setup_script_name,
    teardown_commands,
)
from experiments.post_training.task_curation.environment import dockerfile_lines
from experiments.post_training.task_curation.environment_fidelity import (
    DEFAULT_WORKDIR,
    ENVIRONMENT_DOCKERFILE,
    ENVIRONMENT_PREFIX,
    PINNED_BASES,
    dynamic_copy_error,
)
from experiments.post_training.task_curation.lowered_envelope import (
    LOWERED_TASK_SPEC_COLUMN,
    LoweredSpec,
    MachineShape,
)
from experiments.post_training.task_curation.task_tars import iter_task_payloads, open_task_tar

REBUILT = "rebuilt_pending_oracle_and_admission"
DEFERRED = "deferred"
EXCLUDED_DECONTAMINATION = "excluded_decontamination"
EXCLUDED_SETUP_FAILURE = "excluded_setup_failure"
EXCLUDED_VERIFIER_FAILURE = "excluded_verifier_failure"
EXCLUDED_PRE_SOLVED = "excluded_pre_solved"


NORMALIZED_CPUS = 2
NORMALIZED_MEMORY_MB = 4096
NORMALIZED_STORAGE_MB = 10240
"""One machine shape for the rebuilt cohort.

Snapshot identity includes the resource shape, so leaving each task's declared
shape in place multiplies the cohort's snapshots by every distinct size. Tasks
that need more than this shape are deferred rather than silently shrunk."""


SETUP_FAILURES = {
    # Exercised through the lowered spec's own setup command in its base image: the
    # package install segfaults reproducibly at one worker, so the task never reaches
    # a workspace a verifier could grade.
    "contrastive_solver/software-engineering_20260507_093408_007": (
        "setup_failure: segfault during pip install, reproducible at 1 worker"
    ),
}
"""Tasks excluded from the cohort because their own setup does not complete."""

VERIFIER_FAILURES = {
    "contrastive_solver/mathematics_20260507_170244_001": (
        "verifier_failure: tests run but the archive verifier writes no CTRF report"
    ),
    "contrastive_solver/model-training_20260604_144210_001": (
        "verifier_failure: tests crash at collection, no module named torch"
    ),
    "contrastive_solver/software-engineering_20260603_181444_011": (
        "verifier_failure: tests crash at collection, no module named table_format"
    ),
    "contrastive_solver/system-administration_20260420_020307_002": (
        "verifier_failure: tests run but the archive verifier writes no CTRF report"
    ),
    "contrastive_solver/system-administration_20260606_172554_003": (
        "verifier_failure: verifier base ships no Python interpreter for pytest"
    ),
    "contrastive_solver/system-administration_20260610_111702_001": (
        "verifier_failure: verifier base ships no Python interpreter for pytest"
    ),
    "contrastive_solver/software-engineering_20260509_154924_024": (
        "verifier_failure: the archive verifier runs past its own declared 600 s timeout"
    ),
    "multi_solver/software-engineering_20260416_020953_023": (
        "verifier_failure: the archive verifier runs past its own declared 600 s timeout"
    ),
    "contrastive_solver/system-administration_20260604_194036_001": (
        "verifier_failure: tests run but the archive verifier writes no CTRF report"
    ),
    "contrastive_solver/data-processing_20260503_182123_004": (
        "verifier_failure: tests run but the archive verifier writes no CTRF report"
    ),
}
"""Tasks excluded because their verifier fails to produce a CTRF execution receipt within budget."""

PRE_SOLVED = {
    "multi_solver/software-engineering_20260416_020953_009": "pre_solved: the untouched workspace already grades 1.0",
}
"""Tasks excluded because their own fixtures satisfy their verifier."""

REPAIR_IMPORTER_REVISION = "6"
EXECUTABLE_MODE = "0755"
TB2_VERIFIER_PYTHON = "/opt/verifier/bin/python"
TEST_WRAPPER_PATH = "test.sh"
TEST_SOURCE_PATH = "test.source.sh"
VERIFIER_LOG_DIR = "/logs/verifier"
VERIFIER_RECEIPT_PATH = f"{VERIFIER_LOG_DIR}/reward.json"
VERIFIER_REWARD_PATH = f"{VERIFIER_LOG_DIR}/reward.txt"
VERIFIER_CTRF_PATH = f"{VERIFIER_LOG_DIR}/ctrf.json"
VERIFIER_STDOUT_LOG = f"{VERIFIER_LOG_DIR}/test-stdout.txt"
VERIFIER_STDOUT_TAIL_BYTES = 12288


def _tb2_verifier_install(*packages: str) -> str:
    return f"uv pip install --python {TB2_VERIFIER_PYTHON} {' '.join(packages)}"


def _ubuntu_verifier_install(*packages: str) -> str:
    return (
        "apt-get update && apt-get install -y python3-pip"
        f" && pip3 install --no-cache-dir --break-system-packages {' '.join(packages)}"
    )


_BAKE_NUMPY = "numpy==2.2.6"
_UBUNTU_PYTEST_NUMPY = _ubuntu_verifier_install("pytest==8.4.1", "pytest-json-ctrf==0.3.5")


def _tb2_torch_install() -> str:
    # The PyPI 2.5.1 wheel drags in the CUDA stack (9.1 GB with the base), past the
    # provider's 5 GB snapshot cap; these are 2-CPU machines, so the bake pins the
    # same version's CPU wheel from the project's own index instead.
    return (
        "uv pip install --python "
        + TB2_VERIFIER_PYTHON
        + " --extra-index-url https://download.pytorch.org/whl/cpu torch==2.5.1+cpu"
    )


_BAKE_PINS = MappingProxyType({"numpy": _BAKE_NUMPY, "pybind11": "pybind11==2.13.6"})
"""Pins the bake applies to the recipe's own unpinned pip packages it now installs at build time.

apt packages stay unpinned: the digest-pinned base fixes their repository state."""


def _pin_dependency_install(command: str) -> str:
    """Version-pin the pip packages of one moved recipe install when the bake knows them."""
    tokens = command.split()
    installer = tokens[0] if tokens else ""
    if installer not in {"pip", "pip3", "uv"}:
        return command
    pinned = []
    for token in tokens:
        if token in _BAKE_PINS and "=" not in token and not token.startswith("-"):
            pinned.append(_BAKE_PINS[token])
        else:
            pinned.append(token)
    return " ".join(pinned)


# Builds for tasks whose archived test.sh declares these installs at grade time (failing
# silently when pip is absent in tb2-verifier-base-v1 or when grading runs offline). The
# producer bakes each task's packages into its image build (VERIFIER_DEP_BUILD_RECIPES,
# versions pinned) and ships no network install in setup_commands, because qualification
# and the Stage 6 controls deny machine network and a start-time install would fail on a
# cold machine. By contrast, VERIFIER_FAILURES excludes tasks whose test.sh never declared
# the missing package (e.g. model-training_20260604_144210_001), whose base ships no
# Python interpreter at all (the two system-administration tasks), or whose verifier
# writes no CTRF receipt / exceeds its 600 s timeout.
VERIFIER_DEP_BUILD_RECIPES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "contrastive_solver/optimization_20260617_051646_001": (_tb2_verifier_install(_BAKE_NUMPY),),
        "contrastive_solver/model-training_20260605_015435_004": (
            _tb2_verifier_install("pandas==2.2.3", "scikit-learn==1.6.1", "joblib==1.4.2"),
        ),
        "contrastive_solver/model-training_20260611_205750_001": (_tb2_torch_install(),),
        "contrastive_solver/machine-learning_20260601_053159_002": (_tb2_verifier_install(_BAKE_NUMPY),),
        "contrastive_solver/data-querying_20260604_194036_001": (
            _tb2_verifier_install("duckdb==1.2.1", "pyarrow==19.0.1"),
        ),
        "contrastive_solver/mathematics_20260514_134238_003": (_UBUNTU_PYTEST_NUMPY,),
        "multi_solver/debugging_20260416_020953_001": (_UBUNTU_PYTEST_NUMPY,),
        "contrastive_solver/security_20260507_093408_001": (
            _ubuntu_verifier_install("pytest==8.4.1", "pytest-json-ctrf==0.3.5", "pyyaml==6.0.2"),
        ),
    }
)

VERIFIER_DEP_DOCKERFILE = "Dockerfile"
"""The build-context path where a verifier-dependency bake declares its recipe."""


def bake_recipe_dockerfile(base_ref: str, workdir: str, installs: tuple[str, ...]) -> str:
    """The task image build recipe: its pinned base, working directory and dependency installs."""
    return f"FROM {base_ref}\nWORKDIR {workdir}\n" + "".join(f"RUN {install}\n" for install in installs)


def agent_machine_test_wrapper(workdir: str) -> str:
    """Wrapper script that runs ``test.source.sh`` in-place and writes ``reward.json`` when ``reward.txt`` is numeric."""
    quoted_workdir = shlex.quote(workdir)
    return (
        "#!/usr/bin/env bash\n"
        "set -u\n"
        f"mkdir -p {quoted_workdir} {VERIFIER_LOG_DIR}\n"
        f"cd {quoted_workdir} || exit 1\n"
        f'bash "$(dirname "$0")/{TEST_SOURCE_PATH}" > {VERIFIER_STDOUT_LOG} 2>&1\n'
        "status=$?\n"
        f"reward=$(head -n 1 {VERIFIER_REWARD_PATH} 2>/dev/null || true)\n"
        "receipt=1\n"
        'case "$reward" in\n'
        "  ''|*[[:space:]]*) receipt=0 ;;\n"
        "  *) printf '%s\\n' \"$reward\" | grep -Eq '^-?(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][+-]?[0-9]+)?$'"
        " || receipt=0 ;;\n"
        "esac\n"
        'if [ "$receipt" -eq 1 ]; then\n'
        "  total=$(sed -n 's/.*\"tests\": *\\([0-9][0-9]*\\).*/\\1/p'"
        f" {VERIFIER_CTRF_PATH} 2>/dev/null | head -n 1)\n"
        '  case "$total" in\n'
        "    ''|*[!0-9]*) total=0; report=0 ;;\n"
        "    *) report=1 ;;\n"
        "  esac\n"
        '  printf \'{"reward": %s, "total": %s, "report": %s}\\n\' "$reward" "$total" "$report"'
        f" > {VERIFIER_RECEIPT_PATH}\n"
        "fi\n"
        f"tail -c {VERIFIER_STDOUT_TAIL_BYTES} {VERIFIER_STDOUT_LOG} 2>/dev/null\n"
        'exit "$status"\n'
    )


_META_COMMANDS = {"from", "cmd", "entrypoint", "label", "expose", "stopsignal", "healthcheck"}
_INNOCUOUS_RUN = {"mkdir", "chmod", "touch", "ln", "rm"}


class DeferredRebuild(ValueError):
    """A native recipe needs a contract the fixed bases do not serve."""


@dataclass(frozen=True)
class Instruction:
    """One parsed Dockerfile instruction."""

    command: str
    args: list[str]
    flags: list[str]
    json_form: bool
    raw: str = ""
    """The unsplit remainder after the command word, as written in the Dockerfile."""


@dataclass(frozen=True)
class RebuiltTask:
    """A lowered task plus the evidence admission needs."""

    task_binary: bytes
    base_ref: str
    workdir: str
    payload_sha256: str
    setup_sha256: str
    dependency_commands: tuple[str, ...] = ()


def parse_instructions(dockerfile: str) -> list[Instruction]:
    """Parse Dockerfile instructions for the setup compiler.

    Handles line continuations, comments, JSON-form RUN arrays and heredoc
    detection. Heredocs defer; compilation decides which instructions are supported.
    """
    instructions: list[Instruction] = []
    try:
        lines = dockerfile_lines(dockerfile)
    except ValueError as error:
        raise DeferredRebuild("requires_continuation_terminator") from error
    for line in lines:
        if "<<" in line:
            raise DeferredRebuild("requires_heredoc_support")
        words = line.split(None, 1)
        if not words:
            continue
        command = words[0].lower()
        raw_args = words[1] if len(words) > 1 else ""
        json_form = False
        # Dockerfile instruction flags lead the line; anything after content begins
        # (e.g. apt-get's --no-install-recommends) is a shell argument, not a flag.
        flags = []
        while raw_args.startswith("--"):
            flag = raw_args.split(None, 1)[0]
            flags.append(flag)
            raw_args = raw_args[len(flag) :].lstrip()
        if command == "run" and raw_args.lstrip().startswith("["):
            try:
                parsed = json.loads(raw_args)
            except json.JSONDecodeError as error:
                raise DeferredRebuild("requires_run_json_support") from error
            json_form = True
            args = [str(item) for item in parsed]
        else:
            try:
                parts = shlex.split(raw_args, comments=True, posix=True)
            except ValueError as error:
                raise DeferredRebuild("requires_balanced_quotation") from error
            if not parts:
                continue
            args = parts
        instructions.append(Instruction(command=command, args=args, flags=flags, json_form=json_form, raw=raw_args))
    return instructions


def _dependency_run(arguments: list[str]) -> bool:
    """True for package installs and index refreshes the setup script may run at start."""
    if arguments[0] in {"apt-get", "apt"}:
        return "install" in arguments or "update" in arguments
    if arguments[0] in {"pip", "pip3"}:
        return len(arguments) > 1 and arguments[1] == "install"
    if arguments[0] == "python3" and len(arguments) > 3:
        return arguments[1:3] == ["-m", "pip"] and "install" in arguments[3:]
    return False


def _has_shell_metacharacters(arguments: list[str]) -> bool:
    return any(character in argument for argument in arguments for character in SHELL_METACHARACTERS)


@dataclass(frozen=True)
class CompiledRecipe:
    base_ref: str
    workdir: str
    setup_script: str
    payload: bytes
    dependency_commands: tuple[str, ...] = ()


def _pack_tar(files: dict[str, bytes], modes: dict[str, int]) -> bytes:
    """Pack sorted files with native integer modes and zero gzip modification time.

    The default gzip compression level preserves payload digests across rebuilds.
    """
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w") as archive:
        for name in sorted(files):
            content = files[name]
            info = tarfile.TarInfo(name)
            info.size = len(content)
            info.mode = modes.get(name, 0o644)
            archive.addfile(info, io.BytesIO(content))
    return gzip.compress(payload.getvalue(), mtime=0)


def compile_recipe(
    instructions: list[Instruction], files: dict[str, bytes], modes: dict[str, int], *, bake_dependencies: bool = False
) -> CompiledRecipe:
    """Compile a native recipe into a base, workdir, setup script and fixture archive.

    Dependency installs run verbatim, copies come from the fixture payload,
    and ENV assignments persist in the setup script. Task execution supersedes
    container startup directives and metadata. Unsupported build steps defer
    with the reason admission records. A task that bakes its verifier
    dependencies moves the recipe's own dependency installs into its image
    build instead of its start-time setup; everything else keeps them there.
    """
    bases = [item for item in instructions if item.command == "from"]
    if len(bases) != 1:
        raise DeferredRebuild("requires_multistage_support")
    base_ref = _resolved_base(bases[0])
    workdir, steps = _recipe_body(instructions, files, bake_dependencies=bake_dependencies)
    steps.commands.extend(teardown_commands())
    if steps.env_exports:
        steps.commands[2:2] = steps.env_exports
    return CompiledRecipe(
        base_ref,
        workdir,
        "\n".join(steps.commands) + "\n",
        _pack_tar(steps.resources, modes),
        tuple(steps.dependency_commands),
    )


def _resolved_base(from_instruction: Instruction) -> str:
    """The pinned base reference a native recipe's single FROM line maps onto."""
    if len(from_instruction.args) != 1:
        raise DeferredRebuild("requires_multistage_support")
    original_from = from_instruction.args[0]
    base_key, _, original_digest = original_from.partition("@")
    if base_key not in PINNED_BASES:
        raise DeferredRebuild("requires_unmapped_base:" + original_from)
    # The mapped base already carries a digest; a digest-pinned original keeps its own.
    return f"{base_key}@{original_digest}" if original_digest else PINNED_BASES[base_key]


@dataclass
class _RecipeSteps:
    """Setup commands, exports and staged files accumulated while lowering a recipe."""

    commands: list[str] = field(default_factory=list)
    dependency_commands: list[str] = field(default_factory=list)
    env_exports: list[str] = field(default_factory=list)
    resources: dict[str, bytes] = field(default_factory=dict)
    copied_files: set[str] = field(default_factory=set)


def _recipe_body(
    instructions: list[Instruction], files: dict[str, bytes], *, bake_dependencies: bool = False
) -> tuple[str, _RecipeSteps]:
    """Lower the recipe's steps, returning the final workdir and accumulated steps."""
    steps = _RecipeSteps(commands=list(SETUP_SCRIPT_PREAMBLE))
    workdir = "/"
    for item in instructions:
        if item.command in _META_COMMANDS:
            continue
        if item.command == "env":
            _extend_env_exports(item, steps)
        elif item.command == "arg":
            raise DeferredRebuild("requires_arg_support")
        elif item.command == "workdir":
            workdir = _enter_workdir(item, workdir, steps)
        elif item.command == "run":
            for is_dependency, setup_command, build_command in _run_commands(item, workdir, steps.copied_files):
                if is_dependency and bake_dependencies:
                    steps.dependency_commands.append(build_command)
                else:
                    steps.commands.append(setup_command)
        elif item.command == "copy":
            _stage_copy(item, workdir, files, steps)
        else:
            raise DeferredRebuild("requires_instruction_support:" + item.command)
    return workdir, steps


def _extend_env_exports(item: Instruction, steps: _RecipeSteps) -> None:
    if item.json_form or item.flags:
        raise DeferredRebuild("requires_env_flags_support")
    if not item.args or any("=" not in argument for argument in item.args) or _has_shell_metacharacters(item.args):
        raise DeferredRebuild("requires_env_support")
    steps.env_exports.extend("export " + shlex.quote(argument) for argument in item.args)


def _enter_workdir(item: Instruction, workdir: str, steps: _RecipeSteps) -> str:
    value = item.args[0]
    if "$" in value or ".." in PurePosixPath(value).parts:
        raise DeferredRebuild("requires_dynamic_workdir_support")
    workdir = str(PurePosixPath(workdir) / value)
    steps.commands.append("mkdir -p " + shlex.quote(workdir))
    return workdir


def _run_commands(item: Instruction, workdir: str, copied_files: set[str]) -> list[tuple[bool, str, str]]:
    """The commands one RUN's segments become, or a deferral when one cannot be expressed.

    Each result carries whether the segment is a network dependency install, its
    start-time setup form and its bare build form. The lowering keeps dependency
    installs out of the start-time setup when a task bakes them into its image.
    """
    if item.flags:
        raise DeferredRebuild("requires_run_flags_support")
    if item.json_form:
        segments = [item.args]
    else:
        segments: list[list[str]] = [[]]
        for token in item.raw.split():
            if token in {"&&", ";"}:
                segments.append([])
            elif token in {"|", "<", ">", "&"}:
                raise DeferredRebuild("requires_pipeline_support")
            else:
                segments[-1].append(token)
    lowered: list[tuple[bool, str]] = []
    for raw_segment in segments:
        if not raw_segment:
            raise DeferredRebuild("requires_empty_run")
        inline_env = ""
        while raw_segment and re.match(r"^[A-Za-z_][A-Za-z_0-9]*=", raw_segment[0]):
            inline_env += raw_segment[0] + " "
            raw_segment = raw_segment[1:]
        arguments = raw_segment
        if _dependency_run(arguments) or arguments[0] in _INNOCUOUS_RUN or fixture_generator(arguments, copied_files):
            if "`" in " ".join(raw_segment):
                raise DeferredRebuild("requires_command_substitution_support")
            prefix = inline_env
            if arguments[0] in {"apt-get", "apt"} and "DEBIAN_FRONTEND" not in inline_env:
                prefix = "DEBIAN_FRONTEND=noninteractive " + prefix
            # Emit the segment verbatim: globs and variables keep their shell
            # semantics at sandbox start (the recipe is the task's own content).
            is_dependency = _dependency_run(arguments)
            command = f"{prefix}{' '.join(raw_segment)}"
            lowered.append((is_dependency, command))
            continue
        raise DeferredRebuild("requires_unsupported_run:" + arguments[0])
    return [
        (
            is_dependency,
            f"(cd {shlex.quote(workdir)} && {command})",
            command,
        )
        for is_dependency, command in lowered
    ]


def _stage_copy(item: Instruction, workdir: str, files: dict[str, bytes], steps: _RecipeSteps) -> None:
    """Stage one COPY's sources into the fixture payload and emit its copy commands.

    The rebuild must faithfully reproduce every COPY the recipe makes: sources
    come from the tar's bytes, the destination resolves against the recipe's
    active workdir, and every staged file lands in the fixture archive the
    setup script unpacks. A COPY that cannot be expressed defers.
    """
    if item.flags:
        raise DeferredRebuild("requires_copy_flags_support")
    *sources, destination = item.args
    for source_name in sources:
        dynamic = dynamic_copy_error(destination, source_name)
        if dynamic is not None:
            raise DeferredRebuild(dynamic)
    target, directory_target = copy_target(workdir, destination, len(sources))
    for source_name in sources:
        prefix = source_name.rstrip("/") + "/"
        matches = [name for name in files if name == source_name or name.startswith(prefix)]
        if not matches:
            raise DeferredRebuild("missing_source:" + source_name)
        is_directory = any(name != source_name and name.startswith(prefix) for name in matches)
        if is_directory:
            directory_source = source_name.rstrip("/")
            for name in matches:
                # Every file under a directory source must reach the setup payload;
                # the script copies the staged directory, not the build context.
                steps.resources[name] = files[name]
                steps.copied_files.add(str(PurePosixPath(target) / name[len(prefix) :]))
            steps.commands.extend(
                copy_commands('"$stage"/' + shlex.quote(directory_source), target, into_directory=True)
            )
            continue
        name = matches[0]
        steps.resources[name] = files[name]
        file_target = str(PurePosixPath(target) / PurePosixPath(name).name) if directory_target else target
        steps.copied_files.add(file_target)
        steps.commands.extend(copy_commands('"$stage"/' + shlex.quote(name), file_target, into_directory=False))


def rebuild_task(task_binary: bytes, bake_dependencies: bool = False) -> RebuiltTask:
    """Lower one native task tar onto the fixed base set.

    A task that bakes its verifier dependencies moves its recipe's dependency
    installs into the image build; every other task keeps them in its setup.
    """
    with open_task_tar(task_binary) as archive:
        files: dict[str, bytes] = {}
        modes: dict[str, int] = {}
        environment_modes: dict[str, int] = {}
        for member in archive.getmembers():
            if member.isdir() or member.issym():
                if member.issym():
                    raise DeferredRebuild("requires_symlink_support")
                continue
            files[member.name] = archive.extractfile(member).read()
            modes[member.name] = member.mode
            if member.name.startswith(ENVIRONMENT_PREFIX):
                environment_modes[member.name[len(ENVIRONMENT_PREFIX) :]] = member.mode
    dockerfile = files.pop(ENVIRONMENT_DOCKERFILE, None)
    if dockerfile is None:
        raise DeferredRebuild("missing_environment_dockerfile")
    instructions = parse_instructions(dockerfile.decode(errors="replace"))
    context_files = {
        name[len(ENVIRONMENT_PREFIX) :]: content
        for name, content in files.items()
        if name.startswith(ENVIRONMENT_PREFIX)
    }
    recipe = compile_recipe(instructions, context_files, environment_modes, bake_dependencies=bake_dependencies)
    base_ref, workdir = recipe.base_ref, recipe.workdir
    setup_script, payload = recipe.setup_script, recipe.payload
    output_files = {name: content for name, content in files.items() if not name.startswith(ENVIRONMENT_PREFIX)}
    output_files["task.toml"] = _rewrite_task_toml(files.get("task.toml"), base_ref, workdir)
    output_files[ENVIRONMENT_DOCKERFILE] = f"FROM {base_ref}\nWORKDIR {workdir}\n".encode()
    output_files[f"setup_files/{FIXTURE_ARCHIVE}"] = payload
    output_files[f"setup_files/{SETUP_SCRIPT}"] = setup_script.encode()
    return RebuiltTask(
        task_binary=_pack_tar(output_files, modes),
        base_ref=base_ref,
        workdir=workdir,
        payload_sha256=hashlib.sha256(payload).hexdigest(),
        setup_sha256=hashlib.sha256(setup_script.encode()).hexdigest(),
        dependency_commands=recipe.dependency_commands,
    )


def _rewrite_task_toml(original: bytes | None, base_ref: str, workdir: str) -> bytes:
    """Rewrite task.toml onto the fixed base with a setup-at-start hook.

    The machine shape is normalized so the cohort's snapshots collapse to one
    per base image; a task that declares more than the normalized shape defers.
    """
    if original is None:
        raise DeferredRebuild("missing_task_toml")
    config = tomllib.loads(original.decode(errors="replace"))
    environment = config.get("environment")
    if not isinstance(environment, dict):
        raise DeferredRebuild("missing_environment_section")
    if "setup" in environment:
        raise DeferredRebuild("existing_setup_hook")
    declared = EnvironmentConfig(**environment)
    if declared.gpus or declared.tpu:
        raise DeferredRebuild("requires_accelerator_machine")
    if (declared.cpus or 0) > NORMALIZED_CPUS:
        raise DeferredRebuild("requires_larger_machine_shape")
    if (declared.memory_mb or 0) > NORMALIZED_MEMORY_MB:
        raise DeferredRebuild("requires_larger_machine_shape")
    if (declared.storage_mb or 0) > NORMALIZED_STORAGE_MB:
        raise DeferredRebuild("requires_larger_machine_shape")
    document = tomlkit.parse(original.decode(errors="replace"))
    table = document["environment"]
    assert isinstance(table, Table)
    table["docker_image"] = base_ref
    table["workdir"] = workdir
    table["cpus"] = NORMALIZED_CPUS
    table["memory"] = f"{NORMALIZED_MEMORY_MB // 1024}G"
    table["storage"] = f"{NORMALIZED_STORAGE_MB // 1024}G"
    table["setup"] = {"command": f"sh {SETUP_ROOT}/{SETUP_SCRIPT}"}
    return tomlkit.dumps(document).encode()


LOWERED_RUNTIME = MachineShape(cpus=NORMALIZED_CPUS, memory_mb=NORMALIZED_MEMORY_MB, storage_mb=NORMALIZED_STORAGE_MB)
"""The machine shape every lowered task declares."""

DEFAULT_VERIFIER_TIMEOUT = 600.0
"""The grader timeout when the archive's task.toml declares no verifier timeout."""


def _native_verifier_timeout(document: dict) -> float:
    """The archive's own verifier timeout, or the lowering's default when it declares none."""
    declared = (document.get("verifier") or {}).get("timeout_sec")
    if declared is None:
        return DEFAULT_VERIFIER_TIMEOUT
    if not isinstance(declared, (int, float)) or isinstance(declared, bool):
        raise DeferredRebuild("requires_numeric_verifier_timeout")
    return float(declared)


def lowered_task_spec(task_id: str, task_binary: bytes, dependency_commands: tuple[str, ...]) -> LoweredSpec:
    """Lower a rebuilt task into the rollout envelope preserving its workspace, setup and verifier.

    The task is a workspace task graded in-place in the agent's machine (``AgentMachine``):
    the agent works through the harness shell tool, its answer is the machine's final
    state (including files and running services outside the working directory), and the
    staged verifier runs behind a wrapper that preserves exit status, records the CTRF
    executed-test receipt, and emits the trailing verifier stdout.

    A verifier-dependency task ships an image build instead of start-time installs: the
    recipe's own dependency RUNs (``dependency_commands``) and the packages its archived
    ``test.sh`` installs at grade time both execute during the build, on the pinned base,
    so grading works under the controls' denied network policy.
    """
    with open_task_tar(task_binary) as archive:
        files = {member.name: archive.extractfile(member).read() for member in archive.getmembers() if member.isfile()}
    document = tomllib.loads(files["task.toml"].decode())
    environment = document["environment"]
    base_ref = environment["docker_image"]
    workdir = environment.get("workdir") or DEFAULT_WORKDIR
    if workdir == "/":
        raise DeferredRebuild("requires_explicit_output_workspace")
    setup_script = setup_script_name((environment.get("setup") or {}).get("command", ""))
    verifier_timeout = _native_verifier_timeout(document)

    def resource(path: str, content: bytes, mode: str | None = None) -> TaskResource:
        payload = base64.b64encode(content).decode()
        return TaskResource(path=path, source=InlineFile(content_base64=payload), mode=mode)

    def script_mode(content: bytes) -> str | None:
        return EXECUTABLE_MODE if content.startswith(b"#!") else None

    dep_installs = VERIFIER_DEP_BUILD_RECIPES.get(task_id, ())
    if dep_installs:
        # The verifier's packages and the recipe's own dependency RUNs are baked into
        # the task image build so the machine works under the controls' denied network;
        # setup keeps only the fixture staging. Moved recipe installs get the bake's
        # pins; apt packages stay on the digest-pinned base's repository state.
        pinned_recipe = tuple(_pin_dependency_install(command) for command in dependency_commands)
        requirements = EnvironmentRequirements(
            capabilities=("shell", "filesystem"),
            command_semantics=CommandSemantics.LINUX_PROCESS,
            docker_build=DockerBuildContext(
                files=(
                    resource(
                        VERIFIER_DEP_DOCKERFILE,
                        bake_recipe_dockerfile(base_ref, workdir, (*pinned_recipe, *dep_installs)).encode(),
                    ),
                )
            ),
            working_directory=workdir,
            setup_commands=(f"sh {SETUP_ROOT}/{setup_script}",),
        )
    else:
        requirements = EnvironmentRequirements(
            capabilities=("shell", "filesystem"),
            command_semantics=CommandSemantics.LINUX_PROCESS,
            docker_image=base_ref,
            working_directory=workdir,
            setup_commands=(f"sh {SETUP_ROOT}/{setup_script}",),
        )

    # Verifier resources stage under /tests, so strip the archive's tests/ prefix and
    # stage the original test.sh as test.source.sh behind the in-place receipt wrapper.
    verifier: list[TaskResource] = []
    for path in sorted(files):
        if not path.startswith("tests/"):
            continue
        staged = path.removeprefix("tests/")
        if staged == TEST_WRAPPER_PATH:
            content = files[path]
            verifier.append(resource(TEST_SOURCE_PATH, content, script_mode(content)))
        else:
            verifier.append(resource(staged, files[path]))
    verifier.append(resource(TEST_WRAPPER_PATH, agent_machine_test_wrapper(workdir).encode(), EXECUTABLE_MODE))
    setup = tuple(
        resource(path, files[path], script_mode(files[path]))
        for path in sorted(files)
        if path.startswith("setup_files/")
    )
    spec = TaskSpec(
        id=task_id,
        context=ConversationInput(events=(TextMessage(role="user", content=files["instruction.md"].decode()),)),
        environment_requirements=requirements,
        answer_type=AnswerType.WORKSPACE_STATE,
        answer_format=PlainText(),
        grader=ScriptGrader(
            argv=("bash", "/tests/test.sh"),
            cwd=workdir,
            placement=AgentMachine(),
            answer_path=None,
            timeout=verifier_timeout,
            reward=PACKAGE_REWARD,
        ),
        source=Source(
            dataset="smartie-calibforge-rebuilt", revision="1", row=task_id, importer_revision=REPAIR_IMPORTER_REVISION
        ),
        resources=ResourceGroups(verifier=tuple(verifier), all=setup),
    )
    return LoweredSpec(spec, LOWERED_RUNTIME, LOWERED_RUNTIME)


@dataclass(frozen=True)
class TaskEvidence:
    """One cohort task's rebuild outcome, as the evidence manifest records it."""

    task_id: str
    status: str
    source_archive_sha256: str | None = None
    reason: str | None = None
    base_ref: str | None = None
    workdir: str | None = None
    payload_sha256: str | None = None
    setup_sha256: str | None = None
    archive_sha256: str | None = None
    verifier_dep_repaired: bool = False

    def to_dict(self) -> dict:
        """The manifest row: only the fields this task's status carries."""
        if self.status in (EXCLUDED_DECONTAMINATION, EXCLUDED_PRE_SOLVED):
            return {"task_id": self.task_id, "status": self.status}
        if self.status in (EXCLUDED_SETUP_FAILURE, EXCLUDED_VERIFIER_FAILURE, DEFERRED):
            return {"task_id": self.task_id, "status": self.status, "reason": self.reason}
        return {
            "task_id": self.task_id,
            "status": self.status,
            "source_archive_sha256": self.source_archive_sha256,
            "base_ref": self.base_ref,
            "workdir": self.workdir,
            "payload_sha256": self.payload_sha256,
            "setup_sha256": self.setup_sha256,
            "archive_sha256": self.archive_sha256,
            "verifier_dep_repaired": self.verifier_dep_repaired,
        }


@dataclass(frozen=True)
class _RebuildOutcome:
    """One rebuild run's staged tasks, lowered specs, evidence rows and base refs."""

    records: list[dict]
    lowered: list[dict]
    evidence: list[TaskEvidence]
    base_refs: list[str]


def _rebuild_cohort(cohort: Path, excluded: set[str]) -> _RebuildOutcome:
    """Rebuild each unexcluded task, staging its payload and lowered spec."""
    records: list[dict] = []
    lowered: list[dict] = []
    evidence: list[TaskEvidence] = []
    base_refs: list[str] = []
    for path, raw in iter_task_payloads(cohort):
        if path in excluded:
            evidence.append(TaskEvidence(task_id=path, status=EXCLUDED_DECONTAMINATION))
            continue
        if path in SETUP_FAILURES:
            evidence.append(TaskEvidence(task_id=path, status=EXCLUDED_SETUP_FAILURE, reason=SETUP_FAILURES[path]))
            continue
        if path in VERIFIER_FAILURES:
            evidence.append(TaskEvidence(task_id=path, status=EXCLUDED_VERIFIER_FAILURE, reason=VERIFIER_FAILURES[path]))
            continue
        if path in PRE_SOLVED:
            evidence.append(TaskEvidence(task_id=path, status=EXCLUDED_PRE_SOLVED, reason=PRE_SOLVED[path]))
            continue
        source_sha256 = hashlib.sha256(raw).hexdigest()
        try:
            rebuilt = rebuild_task(raw, bake_dependencies=path in VERIFIER_DEP_BUILD_RECIPES)
            spec = lowered_task_spec(path, rebuilt.task_binary, rebuilt.dependency_commands)
        except DeferredRebuild as error:
            evidence.append(TaskEvidence(task_id=path, status=DEFERRED, reason=str(error)))
            continue
        base_refs.append(rebuilt.base_ref)
        evidence.append(
            TaskEvidence(
                task_id=path,
                status=REBUILT,
                source_archive_sha256=source_sha256,
                base_ref=rebuilt.base_ref,
                workdir=rebuilt.workdir,
                payload_sha256=rebuilt.payload_sha256,
                setup_sha256=rebuilt.setup_sha256,
                archive_sha256=hashlib.sha256(rebuilt.task_binary).hexdigest(),
                verifier_dep_repaired=path in VERIFIER_DEP_BUILD_RECIPES,
            )
        )
        records.append({"path": path, "source": path, "task_binary": rebuilt.task_binary})
        lowered.append({"path": path, LOWERED_TASK_SPEC_COLUMN: json.dumps(spec.envelope())})
    return _RebuildOutcome(records, lowered, evidence, base_refs)


def _evidence_manifest(
    cohort: Path, excluded: Path, records: list[dict], evidence: list[TaskEvidence], base_refs: list[str]
) -> dict:
    """The admission-facing summary of one rebuild run."""
    return {
        "cohort_sha256": hashlib.sha256(cohort.read_bytes()).hexdigest(),
        "excluded_sha256": hashlib.sha256(excluded.read_bytes()).hexdigest(),
        "cohort_count": len(evidence),
        "excluded_count": sum(1 for row in evidence if row.status == EXCLUDED_DECONTAMINATION),
        "setup_failure_count": sum(1 for row in evidence if row.status == EXCLUDED_SETUP_FAILURE),
        "verifier_failure_count": sum(1 for row in evidence if row.status == EXCLUDED_VERIFIER_FAILURE),
        "pre_solved_count": sum(1 for row in evidence if row.status == EXCLUDED_PRE_SOLVED),
        "rebuilt_count": len(records),
        "verifier_dep_repaired_count": sum(1 for row in evidence if row.verifier_dep_repaired),
        "deferred_count": sum(1 for row in evidence if row.status == DEFERRED),
        # The Atlas counter measures the snapshot identities from these refs; the
        # rebuild itself stays free of the Harbor measurement environment.
        "snapshot_identity_count": None,
        "base_refs": sorted(set(base_refs)),
        "digest_pinned": True,
        # The cohort ships no oracle solutions; these record the outcome of
        # no_oracle_qualification over the lowered specs. Rebuild alone knows neither.
        "admission": "not_run",
        "oracle_validation": "skipped",
        "tasks": [row.to_dict() for row in evidence],
    }


def main() -> None:
    """Rebuild a native cohort parquet: staged tasks + evidence manifest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True, help="native cohort parquet (path, task_binary)")
    parser.add_argument("--excluded", type=Path, required=True, help="decontamination exclusion list (json array)")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    excluded = set(json.loads(args.excluded.read_text()))
    outcome = _rebuild_cohort(args.cohort, excluded)
    schema = pa.schema([("path", pa.string()), ("source", pa.string()), ("task_binary", pa.binary())])
    pq.write_table(pa.Table.from_pylist(outcome.records, schema=schema), args.output / "pending-tasks.parquet")
    lowered_schema = pa.schema([("path", pa.string()), (LOWERED_TASK_SPEC_COLUMN, pa.string())])
    pq.write_table(pa.Table.from_pylist(outcome.lowered, schema=lowered_schema), args.output / "lowered-tasks.parquet")
    manifest = _evidence_manifest(args.cohort, args.excluded, outcome.records, outcome.evidence, outcome.base_refs)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({key: value for key, value in manifest.items() if key != "tasks"}))


if __name__ == "__main__":
    main()
