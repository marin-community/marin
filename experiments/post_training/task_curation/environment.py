# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grader environment declarations and where the pipeline runs them."""

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path, PurePosixPath

from shellbox.requirements import DOCKER_IMAGE_PATTERN

PINNED_IMAGE = re.compile(DOCKER_IMAGE_PATTERN)
REQUIREMENT_NAME = r"[A-Za-z0-9][A-Za-z0-9._-]*(\[[A-Za-z0-9._,-]+\])?"
PINNED_REQUIREMENT = re.compile(REQUIREMENT_NAME + r"==[^\s=;@]+")
"""An exact ``name==version`` pin, optionally with extras."""
ARCHIVE_REQUIREMENT = re.compile(REQUIREMENT_NAME + r" @ https://\S*(?<![0-9a-f])[0-9a-f]{40}(?![0-9a-f])\S*")
"""A direct URL requirement whose URL names the commit it archives."""
SHA256 = re.compile(r"[0-9a-f]{64}")
VARIABLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
APT_PACKAGE = re.compile(r"[a-z0-9][a-z0-9+.-]+")

FRAGMENT_INSTRUCTIONS = frozenset({"ARG", "ENV", "RUN"})
"""The Dockerfile instructions a fragment may use.

A fragment is spliced between the generated apt step and the lock sync, so an instruction that
changes the base image, the user, the working directory, the shell, the entrypoint, or the build
context would break or redirect the generated steps that follow it. ``ENV`` persists on purpose: it
is how a fragment puts its toolchain on ``PATH`` for the grader.
"""

WORKER_IMAGE_APT = frozenset(
    {
        "build-essential",
        "ca-certificates",
        "curl",
        "ffmpeg",
        "git",
        "libjemalloc2",
        "lldb",
        "openssh-client",
        "unzip",
    }
)
"""Debian packages the Zephyr worker image installs: the ``task`` stage of lib/iris/Dockerfile.

An environment that needs only these runs in the worker; update this set when that stage changes.
"""


@dataclass(frozen=True)
class Archive:
    """A pinned archive whose ``member`` (a file or directory inside it) is placed at an absolute path.

    ``url`` is an https URL of a zip or tar archive and ``sha256`` the digest of the archive's bytes.
    """

    url: str
    sha256: str
    member: str

    def __post_init__(self) -> None:
        if not self.url.startswith("https://"):
            raise ValueError(f"An archive URL must be https: {self.url}")
        if SHA256.fullmatch(self.sha256) is None:
            raise ValueError(f"An archive digest must be 64 lowercase hex digits: {self.sha256}")
        member = PurePosixPath(self.member)
        if not self.member or member.is_absolute() or ".." in member.parts:
            raise ValueError(f"An archive member must be a relative path inside the archive: {self.member}")


def _relative_or_escaping(path: str) -> bool:
    parts = PurePosixPath(path)
    return not parts.is_absolute() or ".." in parts.parts


def _under_another(path: str, paths: Iterable[str]) -> bool:
    return any(other != path and PurePosixPath(path).is_relative_to(other) for other in paths)


@dataclass(frozen=True)
class Environment:
    """What a grader machine must provide; the build resolves it and the pipeline decides where to run it.

    ``requirements`` are the direct Python requirements, each an exact ``name==version`` pin or a direct
    URL requirement whose URL names a commit; the build compiles them to a hash lock. ``apt`` names
    Debian packages. ``files`` places pinned archive members at absolute paths: the same path in a built
    image and in the worker, where Shellbox mounts it read-only. ``env`` sets environment variables
    for graders in both placements. ``image`` is a digest-pinned image used as-is and excludes every
    other field. ``dockerfile`` is a checked-in,
    self-contained Dockerfile fragment that installs a toolchain the packages cannot provide, such as
    Lean and Mathlib; the environment's image build runs it after the apt step. It may use only
    ``FRAGMENT_INSTRUCTIONS``.
    """

    requirements: tuple[str, ...] = ()
    apt: tuple[str, ...] = ()
    files: Mapping[str, Archive] = field(default_factory=dict)
    env: Mapping[str, str] = field(default_factory=dict)
    image: str | None = None
    dockerfile: Path | None = None
    context_files: Mapping[str, Path] = field(default_factory=dict)
    """Checked-in files placed at absolute paths in a built image's build context."""
    base_image: str | None = None
    """Frozen base image for a built recipe; ``None`` uses the pinned iris-task base."""
    wheelhouse: str | None = None
    """Absolute path of an offline Python wheel cache to build from the lock, when declared."""
    exclude_newer: str | None = None
    """Optional per-recipe uv release cutoff; ``None`` uses the build default."""
    exclude_newer_package: Mapping[str, str] = field(default_factory=dict)
    """Upload-date cutoffs that override the recipe cutoff for individual packages."""

    def __post_init__(self) -> None:
        if self.image is not None:
            if PINNED_IMAGE.fullmatch(self.image) is None:
                raise ValueError(f"An environment image must be pinned by digest: {self.image}")
            if (
                self.requirements
                or self.apt
                or self.files
                or self.context_files
                or self.env
                or self.dockerfile is not None
                or self.base_image is not None
                or self.wheelhouse is not None
                or self.exclude_newer is not None
                or self.exclude_newer_package
            ):
                raise ValueError(
                    "An environment image is used as-is; declare no requirements, apt, files, env or dockerfile:"
                    f" {self.image}"
                )
        unpinned = [
            requirement
            for requirement in self.requirements
            if PINNED_REQUIREMENT.fullmatch(requirement) is None and ARCHIVE_REQUIREMENT.fullmatch(requirement) is None
        ]
        if unpinned:
            raise ValueError(
                f"Requirements must be exact name==version pins or name @ https://... URLs naming a commit: {unpinned}"
            )
        invalid = [package for package in self.apt if APT_PACKAGE.fullmatch(package) is None]
        if invalid:
            raise ValueError(f"apt entries must be Debian package names: {invalid}")
        all_paths = {**self.files, **self.context_files}
        misplaced = [path for path in all_paths if _relative_or_escaping(path)]
        if misplaced:
            raise ValueError(f"files are placed at absolute paths: {misplaced}")
        nested = [path for path in all_paths if _under_another(path, all_paths)]
        if nested:
            raise ValueError(f"files cannot be placed inside another placed file; the worker mounts each one: {nested}")
        missing_context = [str(source) for source in self.context_files.values() if not source.is_file()]
        if missing_context:
            raise ValueError(f"context files must be checked-in regular files: {missing_context}")
        if self.base_image is not None and (not self.base_image or self.base_image != self.base_image.strip()):
            raise ValueError(f"A base image must be a nonempty reference: {self.base_image!r}")
        if self.wheelhouse is not None and (
            not self.wheelhouse.startswith("/") or ".." in PurePosixPath(self.wheelhouse).parts
        ):
            raise ValueError(f"A wheelhouse path must be an absolute normalized path: {self.wheelhouse!r}")
        invalid_names = [name for name in self.env if VARIABLE_NAME.fullmatch(name) is None]
        if invalid_names:
            raise ValueError(f"env names must be environment variable names: {invalid_names}")
        if self.dockerfile is not None:
            if not self.dockerfile.is_file():
                raise ValueError(f"Dockerfile fragment does not exist: {self.dockerfile}")
            forbidden = sorted(set(dockerfile_instructions(self.dockerfile.read_text())) - FRAGMENT_INSTRUCTIONS)
            if forbidden:
                raise ValueError(
                    f"A Dockerfile fragment may use only {sorted(FRAGMENT_INSTRUCTIONS)}, not {forbidden}:"
                    f" {self.dockerfile}"
                )


def dockerfile_instructions(text: str) -> list[str]:
    """The instruction keyword of each logical line of a Dockerfile, skipping comments and blank lines."""
    return [line.split(maxsplit=1)[0].upper() for line in dockerfile_lines(text)]


HEREDOC = re.compile(r"<<(?!<)(-?)[ \t]*(?:'([^']+)'|\"([^\"]+)\"|\\?([A-Za-z_][A-Za-z0-9_]*))")
"""A Dockerfile heredoc marker with its optional strip-tabs flag and delimiter."""


def dockerfile_lines(dockerfile: str) -> list[str]:
    """Recipe lines with backslash continuations joined, comments, blanks and heredoc bodies dropped."""
    lines: list[str] = []
    buffer: str | None = None
    heredocs: list[tuple[str, bool]] = []
    for raw in dockerfile.splitlines():
        if heredocs:
            delimiter, strip_tabs = heredocs[0]
            candidate = raw.lstrip("\t") if strip_tabs else raw
            if candidate == delimiter:
                heredocs.pop(0)
            continue
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if buffer is None:
            buffer = ""
        if line.endswith("\\"):
            buffer += line[:-1].rstrip() + " "
            continue
        buffer += line
        logical = buffer.strip()
        lines.append(logical)
        buffer = None
        keyword, _, arguments = logical.partition(" ")
        # An exec-form instruction carries any "<<term" inside one JSON string, with escaped
        # newlines; Docker has no heredoc body to consume there.
        if keyword.upper() in {"RUN", "COPY", "ADD"} and arguments.lstrip().startswith("["):
            continue
        for match in HEREDOC.finditer(logical):
            delimiter = match.group(2) or match.group(3) or match.group(4)
            heredocs.append((delimiter, match.group(1) == "-"))
    if buffer:
        raise ValueError("unterminated Dockerfile continuation")
    if heredocs:
        raise ValueError("unterminated Dockerfile heredoc")
    return lines


class Placement(StrEnum):
    """Where the pipeline runs an environment."""

    IMAGE = "image"
    """A sandbox of the declared image."""
    BUILT_IMAGE = "built_image"
    """A sandbox of the image built for a fragment, custom base, context files, wheelhouse, or apt packages the
    worker image lacks."""
    WORKER = "worker"
    """A bubblewrap sandbox on the Zephyr worker, in a uv environment built from the lock."""


def placement(environment: Environment) -> Placement:
    """Use an explicit image, build for a fragment, custom base, context files, wheelhouse, or missing system
    packages, or prepare the rest of the environment in Local.

    Placed ``files`` ride along with a Local build, so they alone do not select a built image. Local assumes the
    worker provides WORKER_IMAGE_APT; it does not probe the host.
    """
    if environment.image is not None:
        return Placement.IMAGE
    if (
        environment.dockerfile is not None
        or environment.context_files
        or environment.base_image is not None
        or environment.wheelhouse is not None
        or set(environment.apt) - WORKER_IMAGE_APT
    ):
        return Placement.BUILT_IMAGE
    return Placement.WORKER
