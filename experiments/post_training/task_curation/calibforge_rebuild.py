# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Rebuild CalibForge V1 as a snapshot-safe cohort.

The native cohort bakes per-task data and dependencies into 2,181 distinct
build contexts. The rebuild lowers every decontaminated task onto a small
fixed set of base images, moving the task's files and dependency installs
into a setup script that runs at sandbox start — so a whole cohort needs a
handful of snapshots instead of one per task. Anything the fixed bases
cannot serve is deferred with an explicit reason, never silently altered.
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
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import pyarrow as pa
import pyarrow.parquet as pq
import tomlkit
from harbor_config.models.task.config import EnvironmentConfig
from shellbox.image import InlineFile, TaskResource
from shellbox.machine import CommandSemantics
from taskcompendium.models import (
    AnswerType,
    ArtifactKind,
    ConversationInput,
    EnvironmentRequirements,
    FileReward,
    GraderMachine,
    PlainText,
    ResourceGroups,
    RewardFile,
    RewardFileFormat,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
    VerifierArtifact,
    VerifierCommand,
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
    # Every graded attempt at these tasks executed zero tests: the receipt wrapper
    # reads the executed-test count from the archive verifier's CTRF report, and
    # no attempt ever reported one, on any base the rebuild serves (evidence: the
    # #105 control-arm traces, recorded on #12730). Four of them crash before any
    # test runs (two bases ship no Python interpreter for the verifier's pytest,
    # one image never installs the torch the tests import, one tests a module the
    # prompt's deliverables never produce); two run their tests but write no CTRF
    # report, so their receipts cannot carry the executed-test count.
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
    # The v3 positive control (recorded on #12730) added three: two whose verifiers
    # exceed their own declared timeout, so grading fails closed at the native budget
    # the lowering binds, and one that writes no CTRF report even when a working agent
    # changes the workspace (Leg B: 32 tool calls, a changed workspace, still no report).
    "contrastive_solver/software-engineering_20260509_154924_024": (
        "verifier_failure: the archive verifier runs past its own declared 600 s timeout"
    ),
    "multi_solver/software-engineering_20260416_020953_023": (
        "verifier_failure: the archive verifier runs past its own declared 600 s timeout"
    ),
    "contrastive_solver/system-administration_20260604_194036_001": (
        "verifier_failure: tests run but the archive verifier writes no CTRF report"
    ),
}
"""Tasks excluded because their verifier never executes a test in the rebuilt environment."""

PRE_SOLVED = {
    # The archive's own tests pass against the task's untouched workspace: all seven
    # #105 attempts at this task graded reward 1.0 with zero tool calls, so no agent
    # work separates it from the reward and it trains nothing.
    "multi_solver/software-engineering_20260416_020953_009": "pre_solved: the untouched workspace already grades 1.0",
}
"""Tasks excluded because their own fixtures satisfy their verifier."""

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


def compile_recipe(instructions: list[Instruction], files: dict[str, bytes], modes: dict[str, int]) -> CompiledRecipe:
    """Compile a native recipe into a base, workdir, setup script and fixture archive.

    Dependency installs run verbatim, copies come from the fixture payload,
    and ENV assignments persist in the setup script. Task execution supersedes
    container startup directives and metadata. Unsupported build steps defer
    with the reason admission records.
    """
    bases = [item for item in instructions if item.command == "from"]
    if len(bases) != 1:
        raise DeferredRebuild("requires_multistage_support")
    base_ref = _resolved_base(bases[0])
    workdir, steps = _recipe_body(instructions, files)
    steps.commands.extend(teardown_commands())
    if steps.env_exports:
        steps.commands[2:2] = steps.env_exports
    return CompiledRecipe(base_ref, workdir, "\n".join(steps.commands) + "\n", _pack_tar(steps.resources, modes))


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
    env_exports: list[str] = field(default_factory=list)
    resources: dict[str, bytes] = field(default_factory=dict)
    copied_files: set[str] = field(default_factory=set)


def _recipe_body(instructions: list[Instruction], files: dict[str, bytes]) -> tuple[str, _RecipeSteps]:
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
            steps.commands.extend(_run_commands(item, workdir, steps.copied_files))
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


def _run_commands(item: Instruction, workdir: str, copied_files: set[str]) -> list[str]:
    """The setup commands one RUN's segments become, or a deferral when one cannot be expressed."""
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
    lowered: list[str] = []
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
            lowered.append(f"(cd {shlex.quote(workdir)} && {prefix}{' '.join(raw_segment)})")
            continue
        raise DeferredRebuild("requires_unsupported_run:" + arguments[0])
    return lowered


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


def rebuild_task(task_binary: bytes) -> RebuiltTask:
    """Lower one native task tar onto the fixed base set."""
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
    recipe = compile_recipe(instructions, context_files, environment_modes)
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

VERIFIER_RECEIPT_PATH = "/logs/verifier/reward.json"
"""The structured execution receipt beside the archive's numeric reward file."""

VERIFIER_REWARD_PATH = "/logs/verifier/reward.txt"

SOURCE_TEST_SH = "test.source.sh"
"""The archive's own verifier, staged beside the wrapper that reports its execution."""

WORKSPACE_ARCHIVE = "/tmp/calibforge-workspace.tar"
"""Where the collect command archives the agent's working directory on its own machine.

The path sits outside any declared output workspace so the archive never captures
itself, and the grading machine receives it as a file artifact at the same path."""

VERIFIER_STDOUT_LOG = "/logs/verifier/test-stdout.txt"
"""The archive verifier's own output, written beside its receipt for the truncated capture.

The grader command's stdout capture keeps only its first 16 KiB (DIAGNOSTIC_OUTPUT_BYTES),
and the archive verifiers routinely spend that budget on apt-get and tool downloads
before pytest prints a single line. Redirecting the archive verifier's output to a log
and emitting only the log's tail keeps the test summary inside the capture."""

VERIFIER_STDOUT_TAIL_BYTES = 12288
"""The trailing stdout bytes the wrapper emits after the receipt: apt noise from the
archive verifier's own installs stays in the log file, and the test summary lands
inside the 16 KiB head-capture the grader command's diagnostics keep."""

DEFAULT_VERIFIER_TIMEOUT = 600.0
"""The grader timeout when the archive's task.toml declares no verifier timeout."""

REPAIR_IMPORTER_REVISION = "5"
"""The repaired lowering's version, distinguishing this receipt-bearing,
workspace-state rebuild in published cohorts from the releases it replaces."""


def workspace_collect_command(workdir: str) -> VerifierCommand:
    """Archive the agent's whole working directory for the grading machine.

    Runs as root on the agent's machine before artifacts are copied, so files the
    agent made private still travel. The tar dereferences no links and its own
    size is what the artifact budget bounds: a directory artifact would stage the
    agent's tree as an overlay over the grading machine's provisioned workspace,
    resurrecting files the agent deleted, so the wrapper needs the tree in one
    archive it can extract itself over a replaced workspace.
    """
    return VerifierCommand(
        argv=(
            "tar",
            "-cf",
            WORKSPACE_ARCHIVE,
            "-C",
            workdir,
            "--",
            ".",
        )
    )


def workspace_wrapper(workdir: str) -> str:
    """Replace the grading machine's workspace with the agent's, then grade and report.

    The grading machine provisions the task's fixtures itself (its environment runs the
    same setup), so replacing rather than overlaying the workspace is what carries
    agent-side deletions into the verifier's view. The archive's members are workspace
    entries (the collect command runs tar with ``-C workdir -- .``), so extraction
    happens with the workspace as target. The archive's own verifier then runs unchanged
    as test.source.sh with its output redirected to a log, and the wrapper reports the
    structured execution receipt (reward from the archive's reward file, executed-test
    count from its CTRF report) and the log's tail, preserving the original script's
    exit status throughout.

    The grader runs this script with ``cwd`` at the workspace itself, so the script
    leaves that directory before removing it (a process keeps a deleted directory as
    its working directory otherwise) and re-enters the replaced one before the
    verifier runs, and a missing or unreadable archive fails the script instead of
    grading the machine's initial fixtures.
    """
    return f"""#!/usr/bin/env bash
set -u
mkdir -p {shlex.quote(workdir)} /logs/verifier
# Leave the workspace before replacing it: the grader starts this script with the
# workspace as its working directory, and a process that deletes its own working
# directory keeps running in the deleted inode, where the verifier's relative paths
# would read and write a directory no longer reachable by its path.
cd / || exit 1
# Replace the freshly provisioned workspace with the agent's final one: setup re-created
# the task's initial fixtures on the grading machine, and an overlay would resurrect
# whatever the agent deleted. rm runs as the grading user inside its own workspace.
rm -rf {shlex.quote(workdir)} || exit 1
mkdir -p {shlex.quote(workdir)} || exit 1
# Fail closed on a missing or corrupt archive: an extraction failure must not grade
# the machine's initial fixtures as a legitimate attempt.
tar -xf {WORKSPACE_ARCHIVE} -C {shlex.quote(workdir)} || exit 1
cd {shlex.quote(workdir)} || exit 1
bash "$(dirname "$0")/{SOURCE_TEST_SH}" > {VERIFIER_STDOUT_LOG} 2>&1
status=$?
reward=$(head -n 1 {VERIFIER_REWARD_PATH} 2>/dev/null || true)
receipt=1
case "$reward" in
  ''|*[[:space:]]*) receipt=0 ;;
  *) printf '%s\\n' "$reward" | grep -Eq '^-?(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][+-]?[0-9]+)?$' || receipt=0 ;;
esac
if [ "$receipt" -eq 1 ]; then
  # A missing or unparseable CTRF report reads as zero tests but sets report=0, so the
  # receipt distinguishes "no evidence" from "tests ran and none executed" and the
  # no-op control can assert executed tests on it.
  total=$(sed -n 's/.*"tests": *\\([0-9][0-9]*\\).*/\\1/p' /logs/verifier/ctrf.json 2>/dev/null | head -n 1)
  case "$total" in
    ''|*[!0-9]*) total=0; report=0 ;;
    *) report=1 ;;
  esac
  printf '{{"reward": %s, "total": %s, "report": %s}}\\n' "$reward" "$total" "$report" > {VERIFIER_RECEIPT_PATH}
fi
tail -c {VERIFIER_STDOUT_TAIL_BYTES} {VERIFIER_STDOUT_LOG} 2>/dev/null
exit "$status"
"""


def _native_verifier_timeout(document: dict) -> float:
    """The archive's own verifier timeout, or the lowering's default when it declares none.

    The native task.toml declares ``[verifier] timeout_sec``; honoring it keeps a slow
    verifier from being cut at the lowering's flat default when the session budget
    allows it. The effective limit remains the minimum of this and the session's
    verifier timeout.
    """
    declared = (document.get("verifier") or {}).get("timeout_sec")
    if declared is None:
        return DEFAULT_VERIFIER_TIMEOUT
    if not isinstance(declared, (int, float)) or isinstance(declared, bool):
        raise DeferredRebuild("requires_numeric_verifier_timeout")
    return float(declared)


def lowered_task_spec(task_id: str, task_binary: bytes) -> LoweredSpec:
    """Lower a rebuilt task into the rollout envelope preserving its workspace, setup and verifier.

    The task is a workspace task in the SWE-importer shape: the agent works through the
    harness shell tool (``capabilities`` advertises it), its answer is the machine's final
    workspace state, and grading runs in a fresh machine that receives that state through
    the collect command and artifact its grader placement declares.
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

    requirements = EnvironmentRequirements(
        capabilities=("shell", "filesystem"),
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image=base_ref,
        working_directory=workdir,
        setup_commands=(f"sh {SETUP_ROOT}/{setup_script}",),
    )
    # Verifier resources stage under the /tests grader root (runtime grading stages
    # resources.verifier at f"/tests/{path}"), so a native archive's tests/ prefix must
    # not repeat: "tests/test.sh" would land at /tests/tests/test.sh and the grader's
    # "bash /tests/test.sh" would exit 127 with the file missing. The archive's own
    # verifier runs unchanged as test.source.sh behind a wrapper that also reports a
    # structured execution receipt when the archive's reward file parses as a JSON
    # number; otherwise the wrapper writes no receipt and the numeric reward file's
    # fallback keeps the grading failure the archive's own semantics produced.
    verifier = []
    for path in sorted(files):
        if not path.startswith("tests/"):
            continue
        staged = path.removeprefix("tests/")
        if staged == "test.sh":
            verifier.append(resource(SOURCE_TEST_SH, files[path], "0755" if files[path].startswith(b"#!") else None))
        else:
            verifier.append(resource(staged, files[path]))
    verifier.append(resource("test.sh", workspace_wrapper(workdir).encode()))
    setup = tuple(
        resource(path, files[path], "0755" if files[path].startswith(b"#!") else None)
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
            placement=GraderMachine(
                environment=requirements,
                collect=(workspace_collect_command(workdir),),
                artifacts=(
                    VerifierArtifact(source=WORKSPACE_ARCHIVE, target=WORKSPACE_ARCHIVE, kind=ArtifactKind.FILE),
                ),
            ),
            answer_path=None,
            timeout=verifier_timeout,
            reward=FileReward(
                files=(
                    RewardFile(path=VERIFIER_RECEIPT_PATH, format=RewardFileFormat.JSON_METRICS),
                    RewardFile(path=VERIFIER_REWARD_PATH, format=RewardFileFormat.NUMBER),
                )
            ),
        ),
        source=Source(
            dataset="smartie-calibforge-rebuilt", revision="1", row=task_id, importer_revision=REPAIR_IMPORTER_REVISION
        ),
        resources=ResourceGroups(verifier=verifier, all=setup),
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
            rebuilt = rebuild_task(raw)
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
            )
        )
        records.append({"path": path, "source": path, "task_binary": rebuilt.task_binary})
        lowered.append(
            {
                "path": path,
                LOWERED_TASK_SPEC_COLUMN: json.dumps(lowered_task_spec(path, rebuilt.task_binary).envelope()),
            }
        )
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
