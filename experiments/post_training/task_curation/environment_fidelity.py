# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Keep a task's specified environment as part of its data.

A task must run in the environment its archive specifies.
``environment_unused`` flags a task whose archive defines an environment its
spec does not carry, which happens when a conversion replaces it.

The rule applies to agentic tasks: a conversation-only task needs no machine.
"""

import json
import posixpath
import re
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import NamedTuple

from shellbox.image import DOCKERFILE, DockerBuildContext
from shellbox.machine import CommandSemantics
from taskcompendium.models import EnvironmentRequirements, TaskSpec
from taskcompendium.runtime.resources import inline_resource

from experiments.post_training.task_curation.environment import dockerfile_lines

FROM = re.compile(r"^\s*FROM\s+(\S+)", re.IGNORECASE | re.MULTILINE)
ENVIRONMENT_PREFIX = "environment/"
"""The tar prefix under which a native task archive carries its environment."""

ENVIRONMENT_DOCKERFILE = f"{ENVIRONMENT_PREFIX}Dockerfile"

COPY_GLOB_CHARACTERS = "$*?["
"""Shell glob syntax a Docker COPY treats as a pattern rather than a literal path."""
SETUP_ROOT = "/setup_files"
"""Where Harbor and TaskCompendium stage per-task setup files."""
EXTERNAL_IMAGE_COPY_SUPPORT = "requires_external_image_copy_support"
"""Why a package copies files from an external image stage the overlay cannot replay."""
RAW_BUILD_REQUIRED = "requires_raw_build"
"""Why a package keeps its pinned Docker build context instead of a setup overlay."""
UNSAFE_SETSID_BASES = ("opensearchproject/opensearch",)
"""Image repositories whose base lacks the setsid utility Shellbox requires at sandbox start."""
SETUP_NETWORK_RE = re.compile(
    r"\b(?:apt-get|apt|pip|pip3|uv\s+pip|conda|micromamba|mamba|dnf|microdnf|yum|apk|npm|npx|curl|wget|git)\b"
)
"""Setup commands that fetch packages or sources from the network."""

ENVIRONMENT_EXPANSION_DEFAULTS = MappingProxyType(
    {
        "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "PYTHONPATH": "",
        "HOME": "/root",
    }
)
_BASE_IMAGE_ENVIRONMENTS = MappingProxyType(
    {
        "mambaorg/micromamba:1.5.8-jammy": MappingProxyType(
            {
                "LANG": "C.UTF-8",
                "LC_ALL": "C.UTF-8",
                "ENV_NAME": "base",
                "MAMBA_ROOT_PREFIX": "/opt/conda",
                "MAMBA_EXE": "/bin/micromamba",
                "MAMBA_USER": "mambauser",
                "MAMBA_USER_ID": "57439",
                "MAMBA_USER_GID": "57439",
            }
        )
    }
)
_ENV_VARIABLE = re.compile(r"(?<!\\)\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}|(?<!\\)\$([A-Za-z_][A-Za-z0-9_]*)")
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_ENV_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*")
_HEREDOC = re.compile(r"(?<!<)<<(?!<)(-?)[ \t]*(?:'([^']+)'|\"([^\"]+)\"|\\?([A-Za-z_][A-Za-z0-9_]*))")
_META_INSTRUCTIONS = frozenset({"CMD", "ENTRYPOINT", "LABEL", "EXPOSE", "STOPSIGNAL", "HEALTHCHECK", "MAINTAINER"})
_ROOT_USERS = frozenset({"root", "0", "0:0"})


class EnvironmentLoweringError(ValueError):
    """A Dockerfile step that cannot be reproduced as a base image plus start-time setup."""


@dataclass(frozen=True)
class DockerfileInstruction:
    """One logical Dockerfile instruction, with any heredoc body kept on ``script_arguments``."""

    keyword: str
    arguments: str
    script_arguments: str
    heredoc: bool


@dataclass(frozen=True)
class FixtureFile:
    """One build-context file staged for a COPY command."""

    content: bytes
    mode: int
    path: Path | None = None


@dataclass(frozen=True)
class PackageOverlay:
    """A Dockerfile lowered to a shared base image plus a start-time setup overlay."""

    base_reference: str
    workdir: str
    environment_variables: Mapping[str, str]
    setup_script: str
    fixture_files: Mapping[str, FixtureFile]
    execution_user: str | None = None
    needs_network: bool = False


def copy_target(workdir: str, destination: str, source_count: int) -> tuple[str, bool]:
    """Where Docker places one COPY inside the workdir, and whether it fills a directory.

    A trailing slash or more than one source means Docker copies into the
    destination directory rather than onto the destination path.
    """
    target = str(PurePosixPath(workdir) / destination)
    return target, destination.endswith("/") or source_count > 1


def copy_commands(staged: str, target: str, *, into_directory: bool) -> tuple[str, ...]:
    """The setup lines that place one staged source at its target, hard-linking when possible."""
    if into_directory:
        source = staged + "/."
        destination = shlex.quote(target + "/")
        return (
            "mkdir -p " + shlex.quote(target),
            f"cp -al {source} {destination} 2>/dev/null || cp -a {source} {destination}",
        )
    source = staged
    destination = shlex.quote(target)
    return (
        "mkdir -p " + shlex.quote(str(PurePosixPath(target).parent)),
        f"cp -al {source} {destination} 2>/dev/null || cp -a {source} {destination}",
    )


def parse_dockerfile_instructions(text: str) -> tuple[DockerfileInstruction, ...]:
    """Split a Dockerfile into instructions, dropping comments and keeping heredoc bodies intact."""
    lines = text.splitlines()
    instructions: list[DockerfileInstruction] = []
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        if not stripped or stripped.startswith("#"):
            index += 1
            continue
        parts: list[str] = []
        while index < len(lines):
            line = lines[index].rstrip("\r")
            if line.lstrip().startswith("#"):
                index += 1
                continue
            index += 1
            line = line.rstrip()
            if line.endswith("\\"):
                parts.append(line[:-1])
                continue
            parts.append(line)
            break
        else:
            raise EnvironmentLoweringError("requires_continuation_terminator")
        logical = "".join(parts).strip()
        if not logical:
            continue
        keyword, _, arguments = logical.partition(" ")
        keyword = keyword.upper()
        bodies: list[str] = []
        if keyword in {"RUN", "COPY", "ADD"}:
            for match in _HEREDOC.finditer(arguments):
                dash, single, double, bare = match.groups()
                marker = single or double or bare
                collected: list[str] = []
                while index < len(lines):
                    body_line = lines[index].rstrip("\r")
                    index += 1
                    collected.append(body_line)
                    candidate = body_line.lstrip("\t") if dash else body_line
                    if candidate == marker:
                        break
                else:
                    raise EnvironmentLoweringError("requires_heredoc_terminator")
                bodies.append("\n".join(collected))
        script_arguments = arguments if not bodies else arguments + "\n" + "\n".join(bodies)
        instructions.append(DockerfileInstruction(keyword, arguments, script_arguments, bool(bodies)))
    return tuple(instructions)


def _expand_overlay_environment(value: str, environment: Mapping[str, str]) -> str:
    def replace(match: re.Match[str]) -> str:
        name = match.group(1) or match.group(3)
        default = match.group(2)
        if name in environment:
            return environment[name]
        if default is not None:
            return default
        return ""

    return _ENV_VARIABLE.sub(replace, value)


def _parse_overlay_environment(arguments: str) -> list[tuple[str, str]]:
    try:
        tokens = shlex.split(arguments, comments=False, posix=True)
    except ValueError as error:
        raise EnvironmentLoweringError("requires_balanced_quotation") from error
    if not tokens:
        raise EnvironmentLoweringError("requires_env_support")
    if "=" in tokens[0]:
        pairs: list[tuple[str, str]] = []
        for token in tokens:
            key, separator, value = token.partition("=")
            if not separator or _ENV_KEY.fullmatch(key) is None:
                raise EnvironmentLoweringError("requires_env_support")
            pairs.append((key, value))
        return pairs
    key = tokens[0]
    if _ENV_KEY.fullmatch(key) is None:
        raise EnvironmentLoweringError("requires_env_support")
    value = arguments.strip()[len(key) :].strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
        value = value[1:-1]
    return [(key, value)]


class StagedCopy(NamedTuple):
    """Setup commands, staged fixture files, and the destination paths they create."""

    commands: list[str]
    fixtures: dict[str, FixtureFile]
    copied_files: set[str]


def _reject_reserved_target(target: str) -> None:
    if target == SETUP_ROOT or target.startswith(SETUP_ROOT + "/"):
        raise EnvironmentLoweringError("requires_reserved_setup_path_support")


def stage_copy_files(
    sources: Sequence[str],
    destination: str,
    workdir: str,
    files: Mapping[str, FixtureFile],
    modes: Mapping[str, int] | None = None,
    directories: set[str] | None = None,
) -> StagedCopy:
    """Stage Docker COPY sources and emit commands that materialize them at their destination.

    Returns the setup commands, the fixture files the archive must carry, and the paths the copy
    creates.
    """
    for source in sources:
        deferred = dynamic_copy_error(destination, source)
        if deferred is not None:
            raise EnvironmentLoweringError(deferred)
    target, directory_target = copy_target(workdir, destination, len(sources))
    _reject_reserved_target(target)
    commands: list[str] = []
    staged: dict[str, FixtureFile] = {}
    copied_files: set[str] = set()
    for source in sources:
        if source in {".", "./"}:
            matches = sorted(files)
            if not matches:
                raise EnvironmentLoweringError("missing_source:" + source)
            for name in matches:
                staged[name] = files[name]
                copied_files.add(str(PurePosixPath(target) / name))
            commands.extend(copy_commands('"$stage"', target, into_directory=True))
            continue
        normalized_source = source.rstrip("/")
        prefix = normalized_source + "/"
        matches = sorted(name for name in files if name == normalized_source or name.startswith(prefix))
        known_directories = directories or set()
        directory_exists = normalized_source in known_directories or any(
            name.startswith(prefix) for name in known_directories
        )
        if not matches and not directory_exists:
            raise EnvironmentLoweringError("missing_source:" + source)
        if not matches:
            commands.append("mkdir -p " + shlex.quote(target))
            copied_files.add(target)
            continue
        is_directory = any(name != normalized_source and name.startswith(prefix) for name in matches) or directory_exists
        if is_directory:
            directory_source = source.rstrip("/")
            for name in matches:
                staged[name] = files[name]
                copied_files.add(str(PurePosixPath(target) / name[len(prefix) :]))
            commands.extend(copy_commands('"$stage"/' + shlex.quote(directory_source), target, into_directory=True))
            continue
        name = matches[0]
        staged[name] = files[name]
        file_target = str(PurePosixPath(target) / PurePosixPath(name).name) if directory_target else target
        copied_files.add(file_target)
        commands.extend(copy_commands('"$stage"/' + shlex.quote(name), file_target, into_directory=False))
    return StagedCopy(commands, staged, copied_files)


def _dockerignore_patterns(text: str) -> list[tuple[str, bool]]:
    patterns: list[tuple[str, bool]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        pattern = line[1:].strip() if negated else line
        patterns.append((pattern, negated))
    return patterns


def _dockerignored(relative: str, patterns: Sequence[tuple[str, bool]]) -> bool:
    ignored = False
    for pattern, negated in patterns:
        directory_only = pattern.endswith("/")
        normalized = pattern.strip("/")
        if not normalized:
            continue
        matched = fnmatchcase(relative, normalized) or relative.startswith(normalized + "/")
        if not matched and "/" not in normalized:
            matched = any(fnmatchcase(part, normalized) for part in relative.split("/"))
        if matched and directory_only and relative == normalized:
            matched = False
        if matched:
            ignored = not negated
    return ignored


def _parse_copy_tokens(arguments: str) -> tuple[dict[str, str], list[str]]:
    stripped = arguments.strip()
    flags: dict[str, str] = {}
    while stripped.startswith("--"):
        token, separator, rest = stripped.partition(" ")
        if not separator:
            raise EnvironmentLoweringError("requires_copy_support")
        name, equals, value = token[2:].partition("=")
        if not equals or name not in {"from", "chown", "chmod"} or not value:
            raise EnvironmentLoweringError("requires_copy_flags_support")
        flags[name] = value
        stripped = rest.strip()
    if stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as error:
            raise EnvironmentLoweringError("requires_balanced_quotation") from error
        if not isinstance(parsed, list) or any(not isinstance(item, str) for item in parsed):
            raise EnvironmentLoweringError("requires_copy_support")
        tokens = list(parsed)
    else:
        try:
            tokens = shlex.split(stripped)
        except ValueError as error:
            raise EnvironmentLoweringError("requires_balanced_quotation") from error
        if any(token.startswith("--") for token in tokens):
            raise EnvironmentLoweringError("requires_copy_flags_support")
    return flags, tokens


def _apply_copy_flags(commands: list[str], target: str, flags: Mapping[str, str]) -> None:
    if chown := flags.get("chown"):
        commands.append(f"chown -R {shlex.quote(chown)} {shlex.quote(target)}")
    if chmod := flags.get("chmod"):
        commands.append(f"chmod -R {shlex.quote(chmod)} {shlex.quote(target)}")


def _copy_from_stage_commands(
    from_reference: str,
    sources: Sequence[str],
    destination: str,
    workdir: str,
    flags: Mapping[str, str],
    stage_workdirs: Mapping[int, str],
    stage_aliases: Mapping[str, int],
) -> list[str]:
    reference = from_reference.lower()
    if reference in stage_aliases:
        source_stage = stage_aliases[reference]
    elif from_reference.isdigit() and int(from_reference) in stage_workdirs:
        source_stage = int(from_reference)
    else:
        raise EnvironmentLoweringError(EXTERNAL_IMAGE_COPY_SUPPORT)
    source_root = stage_workdirs[source_stage]
    target, directory_target = copy_target(workdir, destination, len(sources))
    _reject_reserved_target(target)
    commands: list[str] = []
    for source in sources:
        if any(character in source for character in COPY_GLOB_CHARACTERS):
            resolved = source if source.startswith("/") else posixpath.normpath(posixpath.join(source_root, source))
            if directory_target or source.endswith("/"):
                commands.append(f"mkdir -p {shlex.quote(target)}")
                commands.append(f"cp -a {resolved} {shlex.quote(target + '/')}")
            else:
                commands.append(f"mkdir -p {shlex.quote(str(PurePosixPath(target).parent))}")
                commands.append(f"cp -a {resolved} {shlex.quote(target)}")
            continue
        resolved = source if source.startswith("/") else posixpath.normpath(posixpath.join(source_root, source))
        if posixpath.normpath(resolved) == posixpath.normpath(target):
            continue
        quoted = shlex.quote(resolved)
        quoted_target = shlex.quote(target)
        if directory_target or source.endswith("/"):
            commands.append(
                f"if [ -d {quoted} ]; then mkdir -p {quoted_target} && cp -a {quoted}/. {quoted_target}/; "
                f"else mkdir -p {quoted_target} && cp -a {quoted} {quoted_target}/; fi"
            )
        else:
            parent = shlex.quote(str(PurePosixPath(target).parent))
            commands.append(
                f"if [ -d {quoted} ]; then mkdir -p {quoted_target} && cp -a {quoted}/. {quoted_target}/; "
                f"else mkdir -p {parent} && cp -a {quoted} {quoted_target}; fi"
            )
    _apply_copy_flags(commands, target, flags)
    return commands


def _expand_context_globs(
    sources: Sequence[str],
    files: Mapping[str, bytes],
    directories: set[str],
) -> list[str]:
    expanded: list[str] = []
    for source in sources:
        if not any(character in source for character in COPY_GLOB_CHARACTERS):
            expanded.append(source)
            continue
        if PurePosixPath(source).is_absolute() or ".." in PurePosixPath(source).parts:
            raise EnvironmentLoweringError("requires_dynamic_source_support")
        prefix = source.rstrip("/") + "/"
        candidates = [*sorted(files), *sorted(directories)]
        matches = sorted({name for name in candidates if fnmatchcase(name, source) or name.startswith(prefix)})
        expanded.extend(matches)
    return expanded


def _copy_overlay_commands(
    arguments: str,
    workdir: str,
    context: Mapping[str, FixtureFile],
    fixture_files: dict[str, FixtureFile],
    *,
    environment: Mapping[str, str] | None = None,
    directories: set[str] | None = None,
    stage_workdirs: Mapping[int, str] | None = None,
    stage_aliases: Mapping[str, int] | None = None,
    extract_archives: bool = False,
) -> list[str]:
    if environment is not None:
        arguments = _expand_overlay_environment(arguments, environment)
    flags, tokens = _parse_copy_tokens(arguments)
    if len(tokens) < 2:
        raise EnvironmentLoweringError("requires_copy_support")
    *sources, destination = tokens
    known_directories = directories or set()
    if "from" in flags:
        return _copy_from_stage_commands(
            flags.pop("from"),
            sources,
            destination,
            workdir,
            flags,
            stage_workdirs or {},
            stage_aliases or {},
        )
    sources = _expand_context_globs(sources, {name: b"" for name in context}, known_directories)
    if not sources:
        raise EnvironmentLoweringError("requires_copy_support")
    if extract_archives and len(sources) == 1 and sources[0] in context and _is_tar_archive(sources[0]):
        source = sources[0]
        target, _ = copy_target(workdir, destination, 1)
        _reject_reserved_target(target)
        fixture_files[source] = context[source]
        commands = [
            "mkdir -p " + shlex.quote(target),
            f'tar -xf "$stage"/{shlex.quote(source)} -C {shlex.quote(target)}',
        ]
        _apply_copy_flags(commands, target, flags)
        return commands
    commands, staged, _ = stage_copy_files(sources, destination, workdir, context, directories=known_directories)
    fixture_files.update(staged)
    target, _ = copy_target(workdir, destination, len(sources))
    _apply_copy_flags(commands, target, flags)
    return commands


def _is_tar_archive(name: str) -> bool:
    return name.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz"))


def _collect_context(
    environment_dir: Path,
    ignore_patterns: Sequence[tuple[str, bool]],
) -> tuple[dict[str, FixtureFile], set[str]]:
    context: dict[str, FixtureFile] = {}
    directories: set[str] = set()
    stack: list[tuple[Path, str, tuple[str, ...]]] = [(environment_dir, "", ())]
    while stack:
        directory, prefix, ancestors = stack.pop()
        resolved_directory = directory.resolve()
        if str(resolved_directory) in ancestors:
            continue
        next_ancestors = (*ancestors, str(resolved_directory))
        entries = sorted(directory.iterdir(), key=lambda item: item.name)
        for path in entries:
            relative = f"{prefix}{path.name}" if not prefix else f"{prefix}/{path.name}"
            if relative == ".dockerignore":
                continue
            if path.is_symlink():
                resolved = path.resolve()
                if resolved.is_dir():
                    source_directory = resolved
                elif resolved.is_file():
                    if _dockerignored(relative, ignore_patterns):
                        continue
                    mode = 0o755 if resolved.stat().st_mode & 0o111 else 0o644
                    context[relative] = FixtureFile(b"", mode, resolved)
                    continue
                else:
                    continue
                if _dockerignored(relative, ignore_patterns):
                    continue
                directories.add(relative)
                stack.append((source_directory, relative, next_ancestors))
                continue
            if _dockerignored(relative, ignore_patterns):
                continue
            if path.is_dir():
                directories.add(relative)
                stack.append((path, relative, next_ancestors))
                continue
            if not path.is_file():
                continue
            if relative == "Dockerfile":
                continue
            mode = 0o755 if path.stat().st_mode & 0o111 else 0o644
            context[relative] = FixtureFile(b"", mode, path)
    dockerfile = environment_dir / "Dockerfile"
    if dockerfile.is_file() and not _dockerignored("Dockerfile", ignore_patterns):
        context["Dockerfile"] = FixtureFile(b"", 0o644, dockerfile)
    return context, directories


def _parse_from_arguments(arguments: str) -> tuple[str, str | None]:
    try:
        tokens = shlex.split(arguments)
    except ValueError as error:
        raise EnvironmentLoweringError("requires_balanced_quotation") from error
    while tokens and tokens[0].startswith("--"):
        tokens.pop(0)
    if not tokens:
        raise EnvironmentLoweringError("requires_multistage_support")
    base = tokens[0]
    if "$" in base:
        raise EnvironmentLoweringError("requires_base_arg_support")
    if len(tokens) == 1:
        return base, None
    if len(tokens) == 3 and tokens[1].lower() == "as":
        return base, tokens[2]
    raise EnvironmentLoweringError("requires_multistage_support")


def compile_package_environment(
    environment_dir: Path,
    *,
    archive_name: str,
    script_name: str,
) -> PackageOverlay:
    """Compile a Harbor package's Dockerfile into a base reference, setup script and fixtures."""
    dockerfile = environment_dir / "Dockerfile"
    if not dockerfile.is_file():
        raise EnvironmentLoweringError("missing_environment_dockerfile")
    ignore = environment_dir / ".dockerignore"
    ignore_patterns = _dockerignore_patterns(ignore.read_text(encoding="utf-8")) if ignore.is_file() else []
    context, directories = _collect_context(environment_dir, ignore_patterns)

    instructions = parse_dockerfile_instructions(dockerfile.read_text())
    from_instructions = [instruction for instruction in instructions if instruction.keyword == "FROM"]
    if not from_instructions:
        raise EnvironmentLoweringError("requires_multistage_support")
    first_base, _ = _parse_from_arguments(from_instructions[0].arguments)
    base_reference = first_base
    from_positions = [index for index, instruction in enumerate(instructions) if instruction.keyword == "FROM"]
    stage_bases = [_parse_from_arguments(instruction.arguments)[0] for instruction in from_instructions]
    if len(from_positions) > 1 and (
        any(base != first_base for base in stage_bases)
        or not any(
            instruction.keyword in {"RUN", "COPY", "ADD"}
            for instruction in instructions[from_positions[0] + 1 : from_positions[1]]
        )
    ):
        raise EnvironmentLoweringError(RAW_BUILD_REQUIRED)
    if first_base.split("@", 1)[0].startswith(UNSAFE_SETSID_BASES):
        raise EnvironmentLoweringError(RAW_BUILD_REQUIRED)

    expansion_environment = {
        **ENVIRONMENT_EXPANSION_DEFAULTS,
        **_BASE_IMAGE_ENVIRONMENTS.get(first_base.split("@", 1)[0], {}),
    }
    explicit_environment: dict[str, str] = {}
    workdir = "/"
    shell = ["/bin/sh", "-c"]
    stage_index = -1
    stage_workdirs: dict[int, str] = {}
    stage_aliases: dict[str, int] = {}
    execution_user: str | None = None
    commands = [
        "#!/bin/sh",
        "set -eu",
        "stage=$(mktemp -d /tmp/harbor-overlay.XXXXXXXX)",
        "trap 'rm -rf \"$stage\"' EXIT",
        f'tar -xzf {SETUP_ROOT}/{archive_name} -C "$stage"',
    ]
    fixture_files: dict[str, FixtureFile] = {}

    for instruction in instructions:
        keyword = instruction.keyword
        arguments = instruction.arguments
        if keyword == "FROM":
            _, alias = _parse_from_arguments(arguments)
            stage_index += 1
            workdir = "/"
            stage_workdirs[stage_index] = workdir
            if alias:
                stage_aliases[alias.lower()] = stage_index
            if stage_index > 0:
                continue
        elif keyword == "SHELL":
            if not arguments.lstrip().startswith("["):
                raise EnvironmentLoweringError("requires_shell_support")
            try:
                parsed_shell = json.loads(arguments)
            except json.JSONDecodeError as error:
                raise EnvironmentLoweringError("requires_shell_support") from error
            if (
                not isinstance(parsed_shell, list)
                or not parsed_shell
                or any(not isinstance(item, str) or not item for item in parsed_shell)
            ):
                raise EnvironmentLoweringError("requires_shell_support")
            shell = list(parsed_shell)
        elif keyword == "ENV":
            for key, raw_value in _parse_overlay_environment(arguments):
                value = _expand_overlay_environment(raw_value, expansion_environment)
                expansion_environment[key] = value
                explicit_environment[key] = value
                if _ENV_NAME.fullmatch(key):
                    commands.append(f"export {key}={shlex.quote(value)}")
        elif keyword == "ARG":
            try:
                tokens = shlex.split(arguments)
            except ValueError as error:
                raise EnvironmentLoweringError("requires_balanced_quotation") from error
            if not tokens:
                raise EnvironmentLoweringError("requires_arg_support")
            for token in tokens:
                key, separator, raw_value = token.partition("=")
                if _ENV_NAME.fullmatch(key) is None:
                    raise EnvironmentLoweringError("requires_arg_support")
                value = (
                    _expand_overlay_environment(raw_value, expansion_environment)
                    if separator
                    else expansion_environment.get(key, "")
                )
                expansion_environment[key] = value
                commands.append(f"export {key}={shlex.quote(value)}")
        elif keyword == "WORKDIR":
            try:
                tokens = shlex.split(arguments)
            except ValueError as error:
                raise EnvironmentLoweringError("requires_balanced_quotation") from error
            value = tokens[0] if len(tokens) == 1 else arguments.strip()
            value = _expand_overlay_environment(value, expansion_environment)
            if not value or ".." in PurePosixPath(value).parts:
                raise EnvironmentLoweringError("requires_dynamic_workdir_support")
            workdir = posixpath.normpath(posixpath.join(workdir, value))
            stage_workdirs[stage_index] = workdir
            commands.append(f"mkdir -p {shlex.quote(workdir)}")
        elif keyword == "RUN":
            if SETUP_ROOT in instruction.script_arguments:
                raise EnvironmentLoweringError("requires_reserved_setup_path_support")
            raw = instruction.script_arguments.replace(
                "--retry 5 --retry-delay 2",
                "--retry 10 --retry-delay 10",
            )
            stripped = raw.lstrip()
            if stripped.startswith("["):
                try:
                    parsed_run = json.loads(stripped)
                except json.JSONDecodeError:
                    parsed_run = None
                if isinstance(parsed_run, list) and parsed_run and all(isinstance(item, str) for item in parsed_run):
                    command = shlex.join(parsed_run)
                else:
                    command = shlex.join([*shell, raw])
            else:
                command = shlex.join([*shell, raw])
            commands.append(f"(cd {shlex.quote(workdir)} && {command})")
        elif keyword in {"COPY", "ADD"}:
            commands.extend(
                _copy_overlay_commands(
                    arguments,
                    workdir,
                    context,
                    fixture_files,
                    environment=expansion_environment,
                    directories=directories,
                    stage_workdirs=stage_workdirs,
                    stage_aliases=stage_aliases,
                    extract_archives=keyword == "ADD",
                )
            )
        elif keyword == "USER":
            raw_user = _expand_overlay_environment(arguments.strip(), expansion_environment)
            if not raw_user:
                raise EnvironmentLoweringError("requires_non_root_user")
            if raw_user in _ROOT_USERS or raw_user.split(":", 1)[0] in {"root", "0"}:
                execution_user = None
            else:
                execution_user = raw_user.split(":", 1)[0]
        elif keyword in _META_INSTRUCTIONS or keyword == "VOLUME":
            continue
        else:
            raise EnvironmentLoweringError("requires_instruction_support:" + keyword.lower())

    commands.extend(
        (
            f"rm -f {SETUP_ROOT}/{archive_name} {SETUP_ROOT}/{script_name}",
            f"rmdir {SETUP_ROOT} 2>/dev/null || true",
        )
    )
    return PackageOverlay(
        base_reference=base_reference,
        workdir=workdir,
        environment_variables=explicit_environment,
        setup_script="\n".join(commands) + "\n",
        fixture_files=fixture_files,
        execution_user=execution_user,
        needs_network=any(SETUP_NETWORK_RE.search(command) for command in commands),
    )


def dynamic_copy_error(destination: str, source: str) -> str | None:
    """Why Docker could not copy this COPY pair literally, or None when it would."""
    if any(character in destination for character in COPY_GLOB_CHARACTERS) or ".." in PurePosixPath(destination).parts:
        return "requires_dynamic_destination_support"
    if (
        any(character in source for character in COPY_GLOB_CHARACTERS)
        or PurePosixPath(source).is_absolute()
        or ".." in PurePosixPath(source).parts
    ):
        return "requires_dynamic_source_support"
    return None


DEFAULT_WORKDIR = "/app"
"""The workdir a task gets when neither the recipe nor the spec declares one."""


def _utf8_dockerfile(dockerfile: bytes) -> str:
    try:
        return dockerfile.decode()
    except UnicodeDecodeError as error:
        raise UnlowerableRecipe("archive environment/Dockerfile is not UTF-8") from error


def environment_unused(task: TaskSpec, dockerfile: bytes | None) -> str | None:
    """Why a converted task ignores its archive's environment, if it does.

    An archive that defines an environment Dockerfile must be declared as a
    build context or replayed as lowered steps, working directory and variables
    on the matching digest-pinned base.
    """
    if dockerfile is None:
        return None
    requirements = task.environment_requirements
    build = requirements.docker_build
    if build is None:
        # A spec may use the archive's environment by replaying its steps on a pinned
        # base instead of declaring a build context. Anything else replaced it.
        try:
            lowered = lower_environment(_utf8_dockerfile(dockerfile), PINNED_BASES)
        except UnlowerableRecipe as error:
            return f"archive environment is not lowered: {error}"
        if requirements.docker_image != lowered.base_ref:
            return "spec does not use the archive's base image"
        if tuple(requirements.setup_commands or ()) != lowered.setup_commands:
            return "spec does not replay the archive's steps"
        if requirements.working_directory != lowered.working_directory:
            return "spec does not use the archive's working directory"
        if (requirements.environment_variables or {}) != lowered.environment_variables:
            return "spec does not retain the archive's environment variables"
        return None
    paths = {resource.path for resource in build.files or ()}
    if "Dockerfile" not in paths:
        return "build context does not carry the archive's Dockerfile"
    return None


def missing_environment(task: TaskSpec) -> str | None:
    """Why an agentic task cannot be admitted, if it declares no environment.

    A task that declares nothing resolves to the host image at run time, which is
    not the environment the task defines. It is rejected rather than run.
    """
    requirements = task.environment_requirements
    declared = (
        requirements.docker_image,
        requirements.docker_build,
        requirements.packages_lock,
        requirements.package_spec,
    )
    if any(item is not None for item in declared):
        return None
    if not requirements.capabilities:
        return None
    return "agentic task declares no environment"


@dataclass(frozen=True)
class LoweredEnvironment:
    """A recipe expressed as a pinned base image plus the commands that configure it."""

    base_ref: str
    working_directory: str
    setup_commands: tuple[str, ...]
    environment_variables: dict[str, str]


class UnlowerableRecipe(ValueError):
    """A recipe step that cannot be expressed as setup commands without changing the task."""


UNSUPPORTED_DIRECTIVES = frozenset({"COPY", "ADD", "USER", "VOLUME", "ENTRYPOINT", "CMD", "ARG", "SHELL", "HEALTHCHECK"})


_PYTHON_311_SLIM_BOOKWORM = (
    "python:3.11-slim-bookworm@sha256:e8c69d86735f6df3efa06b324694fe51f0422785f83a3bd463052636c2421944"
)
_PYTHON_311_SLIM = "python:3.11-slim@sha256:7032841967d07aa3353905945dc186901c89b6b319c61425f4439f677a4a8a34"
"""Its own trixie digest: the unsuffixed slim tags moved to trixie before the cohort's
task dates, so a bookworm digest would change those tasks' Debian release."""

PINNED_BASES = {
    "aweaiteam/calibforge:tb2-verifier-base-v1": (
        "aweaiteam/calibforge:tb2-verifier-base-v1@sha256:"
        "0f61b2776c40231d5d868278ed6042295ddbc9d24b036cd72f0b88ebe9bd621a"
    ),
    # Digest-pinned references for the bases a conversion may lower onto. A tag would let
    # the environment drift under a published cohort; changing one is a deliberate edit.
    "ubuntu:24.04": "ubuntu:24.04@sha256:78d4744ead1f5b19b04d0df558ab182a5300903900755e515b2ca4d10eb2044d",
    "python:3.13-slim-bookworm": (
        "python:3.13-slim-bookworm@sha256:f3dac913ab53b78c64f26d5518fcd7043d5a1a46522d6a493b598c3ed12f62a6"
    ),
    "python:3.12-slim": "python:3.12-slim@sha256:05a994d2344eb364cc186910f4fc8786a38215f39f00d0acc25bff33a08f4177",
    "python:3.12-slim-bookworm": (
        "python:3.12-slim-bookworm@sha256:0f086103b026048cc50cb5da25ec435c023c5241a83fc44daea593377abc61c4"
    ),
    "python:3.11-slim-bookworm": _PYTHON_311_SLIM_BOOKWORM,
    "python:3.11-slim": _PYTHON_311_SLIM,
    "python:3.10-slim": "python:3.10-slim@sha256:7b6bd969dda3ecfca0655524e338b57a8b8cd692a9362e3d55b5a3ef49b07256",
    "python:3.10-slim-bookworm": (
        "python:3.10-slim-bookworm@sha256:db6ee5170ebce0f4d165af242e8e77addc08bd9ffc37e8b1815752cf027aa4f8"
    ),
    "debian:12-slim": "debian:12-slim@sha256:c67e92c8099ba22853ab4cfda7cfb494d253d6012ca82dee98ba8976772af018",
    "debian:13.0-slim": "debian:13.0-slim@sha256:f2306da7a8fb6440535937baed0ce0018736742d6dc5beec9d6a31355b259726",
}
"""The digest-pinned bases a conversion may lower onto."""


def lower_environment(dockerfile: str, bases: Mapping[str, str]) -> LoweredEnvironment:
    """Express a recipe as a pinned base plus setup commands, or refuse it.

    The base must be one of ``bases``, whose values are digest-pinned references; every
    ``RUN`` becomes a setup command run from the active ``WORKDIR`` with the recipe's
    ``ENV`` applied. Anything that installs files from the build context, changes the
    user or declares an entrypoint is refused: expressing it as a command would change
    what the task's environment is.
    """
    froms = FROM.findall(dockerfile)
    if len(froms) != 1:
        raise UnlowerableRecipe(f"expected one FROM, found {len(froms)}")
    base = froms[0]
    if base not in bases:
        raise UnlowerableRecipe(f"unmapped base: {base}")
    base_ref = bases[base]
    if "@sha256:" not in base_ref:
        raise UnlowerableRecipe(f"base is not digest-pinned: {base_ref}")

    workdir = "/"
    environment: list[str] = []
    variables: dict[str, str] = {}
    commands: list[str] = []
    for line in dockerfile_lines(dockerfile):
        directive, _, body = line.partition(" ")
        directive = directive.upper()
        if directive == "FROM":
            continue
        if directive in UNSUPPORTED_DIRECTIVES:
            raise UnlowerableRecipe(f"unsupported step: {directive}")
        if directive == "WORKDIR":
            workdir = body.strip()
            commands.append(f"mkdir -p {shlex.quote(workdir)}")
            continue
        if directive == "ENV":
            # One ENV line may set several variables: ENV A=1 B=2.
            for assignment in shlex.split(body):
                key, separator, value = assignment.partition("=")
                if not separator or not key or "$" in value or "`" in value:
                    raise UnlowerableRecipe(f"unsupported ENV form: {body!r}")
                environment.append(f"{key}={shlex.quote(value)}")
                variables[key] = value
            continue
        if directive == "RUN":
            prefix = f"export {' '.join(environment)}; " if environment else ""
            commands.append(f"(cd {shlex.quote(workdir)} && {prefix}{body.strip()})")
            continue
        raise UnlowerableRecipe(f"unknown step: {directive}")
    return LoweredEnvironment(
        base_ref=base_ref,
        working_directory=workdir,
        setup_commands=tuple(commands),
        environment_variables=variables,
    )


_NETWORK_SETUP_RE = re.compile(r"\b(apt-get|apt|pip|pip3|uv\s+pip|conda|npm|curl|wget)\b")


def _pin_dockerfile_from(dockerfile: str, base_ref: str) -> str:
    return FROM.sub(f"FROM {base_ref}", dockerfile, count=1)


def archive_environment(dockerfile: bytes | None):
    """A TaskTrove archive's own environment, lowered onto a pinned base.

    The archive defines how the task's machine is built; using anything else would run the
    task somewhere it never specified. A recipe the lowering cannot express raises, so the
    row is refused rather than quietly given a different environment.
    """
    if dockerfile is None:
        raise ValueError("archive defines no environment/Dockerfile")
    raw_df = _utf8_dockerfile(dockerfile)
    lowered = lower_environment(raw_df, PINNED_BASES)
    if any(_NETWORK_SETUP_RE.search(cmd) for cmd in lowered.setup_commands):
        pinned_df = _pin_dockerfile_from(raw_df, lowered.base_ref)
        return EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS,
            docker_build=DockerBuildContext(files=(inline_resource(DOCKERFILE, pinned_df.encode("utf-8")),)),
            working_directory=lowered.working_directory,
            environment_variables=lowered.environment_variables,
        )
    return EnvironmentRequirements(
        command_semantics=CommandSemantics.LINUX_PROCESS,
        docker_image=lowered.base_ref,
        working_directory=lowered.working_directory,
        setup_commands=lowered.setup_commands,
        environment_variables=lowered.environment_variables,
    )
