# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""ProgramGym/programgym-1648's 1,648 pinned Harbor packages, lowered onto shared base images.

Every package is a reverse-engineering task: ``environment/Dockerfile`` ships one compiled binary and
its documentation, and ``tests/test.sh`` recreates the binary's observed behavior with the package's
own ``/tests/programgym_task.json`` metadata. The release builds those two images from three bases
(``ubuntu:22.04`` 527, ``ubuntu:24.04`` 818, ``rust:1.97.1-bookworm`` 303) in 33 distinct Dockerfiles.

The pinned release declares ``[environment].network_mode = "public"`` and
``[agent].network_mode = "allowlist"`` with ``allowed_hosts = ["api.anthropic.com", "api.openai.com"]``
on all 1,648 packages. The allowlist names the model endpoints ProgramGym's own agent loop calls from
inside its sandbox; this repository's harness drives the model outside the task machine and runs only
the shell tool inside it, and no instruction names either host. The measured population backs the
offline reading: no ``tests/test.sh`` fetches anything, and every package-manager instruction lives in
the two Dockerfiles, so dependency traffic stays at image build time. The packages' Compose ``build``
mappings pass only host-templated mirror settings whose Dockerfile ``ARG`` defaults are identical.

Conversion therefore rewrites every phase's network declaration to ``no-network`` before lowering, and
lowers each Dockerfile to its digest-pinned base image plus a start-time setup overlay that replays the
Dockerfile's own ``ENV``/``ARG``/``WORKDIR``/``RUN``/``COPY``/``ADD`` in order. A Dockerfile whose setup
installs packages keeps the network for setup and goes offline afterwards, so neither the agent nor the
grader reaches the network while it works. The package's own sandbox sizes are kept rather than
normalized, because three shared bases mean no image is shared by size. A package that allowlists a host
its own work needs is deferred instead, because that access cannot be lowered.
"""

import base64
import io
import re
import tarfile
import tomllib
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import httpx
import tomlkit
from shellbox.image import InlineFile, TaskResource
from shellbox.machine import NetworkPolicy
from taskcompendium.convert.answers import unsupported
from taskcompendium.importers.harbor.config import TASK_CONFIG, NetworkMode
from taskcompendium.models import EnvironmentRequirements, GraderMachine, TaskSpec
from taskcompendium.pipeline.inputs import BlobPublisher, ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow

from experiments.post_training.task_curation.datasets import harbor_cohorts
from experiments.post_training.task_curation.environment_fidelity import (
    CONTEXT_DIR,
    EnvironmentLoweringError,
    PackageOverlay,
    compile_package_environment,
)
from experiments.post_training.task_curation.harbor_packages import extract_package
from experiments.post_training.task_curation.resource_blobs import resource_source

AGENT_API_HOSTS = frozenset({"api.anthropic.com", "api.openai.com"})
"""The model endpoints ProgramGym's in-sandbox agent loop calls; the harness calls them from the host."""
ALLOWLIST_KEY = "allowed_hosts"
ALLOWLIST_REASON = "agent_allowlist_hosts"
"""Why a package that allowlists task-relevant hosts is deferred: the machines cannot express it."""
TESTS_DIR = "tests"
OVERLAY_ARCHIVE = "harbor-environment-fixtures.tar.gz"
"""The agent overlay's fixture archive name, which the cohort lowering fixes."""
OVERLAY_SCRIPT = "harbor-environment-setup.sh"
"""The agent overlay's setup script name, which the cohort lowering fixes."""
F_OVERLAY_SETUP = "sh /setup_files/harbor-environment-setup.sh"
VERIFIER_SETUP_ROOT = "/tests"
VERIFIER_OVERLAY_ARCHIVE = "programgym-verifier-fixtures.tar.gz"
VERIFIER_OVERLAY_SCRIPT = "programgym-verifier-setup.sh"
V_FOVERLAY_SETUP = f"sh {VERIFIER_SETUP_ROOT}/{VERIFIER_OVERLAY_SCRIPT}"
V_WORKSPACE_WRITABLE = "chmod -R u+w /workspace 2>/dev/null || true"
"""Go writes its module cache 0555; the captured submission must be able to replace those files."""
DEPENDENCY_UNAVAILABLE = "dependency_unavailable"
"""Why a package whose own download URL is gone is deferred: it cannot set up at all."""
SIZE_FIELDS = ("cpus", "memory_mb", "storage_mb")


def _offline_section(section: dict[str, Any] | None, name: str) -> str | None:
    """Set one phase's network declaration to offline; return a rejection reason for an unusable allowlist."""
    if section is None:
        return None
    hosts = {str(host) for host in section.pop(ALLOWLIST_KEY, ())}
    if section.get("network_mode") == NetworkMode.ALLOWLIST and not hosts <= AGENT_API_HOSTS:
        return f"{name} allowlist names {', '.join(sorted(hosts - AGENT_API_HOSTS))}"
    section["network_mode"] = NetworkMode.NO_NETWORK.value
    if "allow_internet" in section:
        section["allow_internet"] = False
    return None


def _offline_network(config: dict[str, Any]) -> str | None:
    """Rewrite the agent, environment and verifier network declarations to offline.

    Harbor's default policy is public, so a verifier environment that declares none is rewritten too;
    only a table the package already has is touched, because declaring ``[verifier.environment]``
    would turn a shared verifier into a separate machine.
    """
    reasons = (
        _offline_section(config.get("agent"), "agent"),
        _offline_section(config.get("environment"), "environment"),
        _offline_section(config.get("verifier"), "verifier"),
        _offline_section((config.get("verifier") or {}).get("environment"), "verifier.environment"),
    )
    return next((reason for reason in reasons if reason is not None), None)


DOWNLOAD_URL = re.compile(r"https?://[^\s'\"<>]+")
GONE_STATUS_CODES = frozenset({404, 410})
"""A URL the upstream now answers as gone; a transient error is not a source defect."""


@cache
def url_is_gone(url: str) -> bool:
    """Whether the upstream answers this URL as gone, so a package that fetches it cannot set up."""
    try:
        response = httpx.head(url, timeout=10.0, follow_redirects=True)
    except httpx.HTTPError:
        return False
    return response.status_code in GONE_STATUS_CODES


def gone_download_url(directory: Path) -> str | None:
    """The first URL a package's own download script fetches that the upstream no longer serves."""
    for relative in ("environment/download.sh", "tests/download.sh"):
        script = directory / relative
        if not script.is_file():
            continue
        for url in DOWNLOAD_URL.findall(script.read_text(encoding="utf-8", errors="replace")):
            if url_is_gone(url):
                return url
    return None


APT_PIN = re.compile(r"(?<![\w.+-])([A-Za-z0-9][A-Za-z0-9.+-]*)=([0-9][^\s'\"]*)(?=[\s'\"\\]|$)")
"""An exact Debian revision inside an ``apt-get install`` argument list."""


def relax_apt_pins(directory: Path) -> None:
    """Drop the exact Debian revisions a package pins, keeping every package name.

    The release was built against a mirror that carried those revisions; the current mirror has moved
    on, so ``apt-get install ca-certificates=20250419~deb12u1`` fails with "version not found" before
    the task can even grade. The packages themselves are unchanged, and only tooling comes from apt.
    """
    for relative in ("environment/Dockerfile", "tests/Dockerfile"):
        path = directory / relative
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        lines = [
            APT_PIN.sub(r"\1", line) if ("apt-get install" in line or "apt install" in line) else line
            for line in text.splitlines(keepends=True)
        ]
        path.write_text("".join(lines), encoding="utf-8")


def prepare_offline_network(directory: Path) -> None:
    """Rewrite one extracted package's network declarations to offline."""
    path = directory / TASK_CONFIG
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    rejection = _offline_network(config)
    if rejection is not None:
        raise ValueError(rejection)
    path.write_text(tomlkit.dumps(config), encoding="utf-8")


def _fixtures_archive(overlay: PackageOverlay) -> bytes:
    """Pack the overlay's fixture files with their modes and deterministic tar headers."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name in sorted(overlay.fixture_files):
            fixture = overlay.fixture_files[name]
            info = tarfile.TarInfo(name)
            info.mode = fixture.mode
            content = fixture.path.read_bytes() if fixture.path is not None else fixture.content
            info.size = len(content)
            archive.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


def _overlay_resources(overlay: PackageOverlay, blobs: BlobPublisher | None) -> tuple[TaskResource, ...]:
    """The setup context and script a verifier machine replays before its tests run.

    Verifier resource paths are relative to the grading root ``/tests`` the harness stages them under.
    """
    if blobs is None:
        context: tuple[TaskResource, ...] = (
            TaskResource(
                path=VERIFIER_OVERLAY_ARCHIVE,
                source=resource_source(_fixtures_archive(overlay), None),
                mode="0644",
            ),
        )
    else:
        context = tuple(
            TaskResource(
                path=f"{CONTEXT_DIR}/{name}",
                source=resource_source(
                    fixture.path.read_bytes() if fixture.path is not None else fixture.content, blobs
                ),
                mode=f"{fixture.mode:o}",
            )
            for name, fixture in sorted(overlay.fixture_files.items())
        )
    return (
        *context,
        TaskResource(
            path=VERIFIER_OVERLAY_SCRIPT,
            source=InlineFile(content_base64=base64.b64encode(overlay.setup_script.encode()).decode("ascii")),
            mode="0644",
        ),
    )


def _overlaid_verifier(task: TaskSpec, overlay: PackageOverlay, blobs: BlobPublisher | None) -> TaskSpec:
    """Grade on the verifier's own base image plus the overlay that replays its ``tests/`` Dockerfile."""
    placement = task.grader.placement
    if not isinstance(placement, GraderMachine):
        raise EnvironmentLoweringError("requires_shared_verifier_overlay_support")
    environment: EnvironmentRequirements = placement.environment
    needs_network = overlay.needs_network or any(
        harbor_cohorts.SETUP_NETWORK_RE.search(command) for command in environment.setup_commands
    )
    verifier_environment = environment.model_copy(
        update={
            "docker_image": harbor_cohorts.pinner(
                {overlay.base_reference: harbor_cohorts.image_digest(overlay.base_reference)}
            )(overlay.base_reference),
            "docker_build": None,
            "working_directory": environment.working_directory or overlay.workdir,
            "setup_commands": (V_FOVERLAY_SETUP, *environment.setup_commands, V_WORKSPACE_WRITABLE),
            "environment_variables": {**overlay.environment_variables, **environment.environment_variables},
            "network": NetworkPolicy.ALLOW if needs_network else NetworkPolicy.DENY,
            "offline_after_setup": needs_network,
        }
    )
    return task.model_copy(
        update={
            "grader": task.grader.model_copy(
                update={"placement": placement.model_copy(update={"environment": verifier_environment})}
            ),
            "resources": task.resources.model_copy(
                update={"verifier": (*task.resources.verifier, *_overlay_resources(overlay, blobs))}
            ),
        }
    )


def keep_declared_sizes(task: TaskSpec, directory: Path) -> TaskSpec:
    """Keep the package's own sandbox sizes instead of the cohort's normalized shape."""
    declared = tomllib.loads((directory / TASK_CONFIG).read_text(encoding="utf-8")).get("environment") or {}
    sizes = {name: declared[name] for name in SIZE_FIELDS if declared.get(name) is not None}
    if not sizes:
        return task
    agent = task.environment_requirements.model_copy(update=sizes)
    placement = task.grader.placement
    if not isinstance(placement, GraderMachine):
        return task.model_copy(update={"environment_requirements": agent})
    environment = placement.environment.model_copy(
        update={name: sizes.get(name, getattr(placement.environment, name)) for name in SIZE_FIELDS}
    )
    return task.model_copy(
        update={
            "environment_requirements": agent,
            "grader": task.grader.model_copy(
                update={"placement": placement.model_copy(update={"environment": environment})}
            ),
        }
    )


def lower_package(directory: Path, row: RawRow, *, blobs: BlobPublisher | None = None) -> TaskSpec | ImportRejection:
    """Lower one extracted package onto its shared bases, keeping the package's own sizes."""
    try:
        prepare_offline_network(directory)
    except ValueError as error:
        return unsupported(ALLOWLIST_REASON, f"{row.id}: {error}")
    relax_apt_pins(directory)
    gone = gone_download_url(directory)
    if gone is not None:
        return unsupported(DEPENDENCY_UNAVAILABLE, f"{row.id}: {gone} is gone")
    task = harbor_cohorts.lower_overlay_package(directory, row, blobs=blobs)
    if isinstance(task, ImportRejection) or task.environment_requirements.docker_build is not None:
        return task
    try:
        verifier_overlay = compile_package_environment(
            directory / TESTS_DIR,
            archive_name=VERIFIER_OVERLAY_ARCHIVE,
            script_name=VERIFIER_OVERLAY_SCRIPT,
            context_dir=CONTEXT_DIR if blobs is not None else None,
            setup_root=VERIFIER_SETUP_ROOT,
        )
    except EnvironmentLoweringError as error:
        return unsupported("verifier_overlay", f"{row.id}: {error}")
    return keep_declared_sizes(_overlaid_verifier(task, verifier_overlay, blobs), directory)


def convert(row: RawRow, context: ConversionContext) -> TaskSpec | ImportRejection:
    """Lower one row's Harbor package as an offline task on shared base images."""
    with TemporaryDirectory(prefix="programgym-") as root:
        directory = Path(root) / row.data["name"]
        extract_package(row.data["archive"], directory)
        return lower_package(directory, row, blobs=context.blobs)
