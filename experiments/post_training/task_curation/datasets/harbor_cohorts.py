# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Atlas Harbor cohorts declared on the repository's Harbor package path.

Every source pins one upstream release and lowers its packages with ``taskcompendium.importers.harbor``:
Harbor's instruction, environment, tests, solution and timeouts become the task unchanged, and a task
whose package declares something the importer cannot run is deferred as an unsupported feature. A
release that stages package archives is read as one archive per row, in the shape
``harbor_packages.package_rows`` yields; ``laion/rts-1k-rootless-apptainer`` holds one package directory
per task, so ``HarborRepoSource`` stages it. ``Zhongzhi1228/Recursive-Task-Synthesis`` shards its
37,484 packages into repository tars, so ``HfSource`` reads one package archive per row through
``harbor_packages.staged_tar_package_rows``.
``PrimeIntellect/Scale-SWE-Verified`` ships verified rows rather than packages, so its converter writes
the package its row describes before lowering it.

Each image a package names is pinned to the digest the registry serves when the conversion runs, through
the importer's ``resolve_image_digest``; ``image_digest`` keeps one resolution per reference per process.
A conversion job therefore needs egress to ``REGISTRY_HOSTS``, which the declarations grant as
``web_hosts``.
"""

import base64
import io
import json
import shutil
import tarfile
import tomllib
from collections.abc import Callable, Mapping
from contextlib import contextmanager
from enum import StrEnum
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import tomlkit
from finestore.rl.curation import huggingface_dataset_url
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from shellbox.image import InlineFile, TaskResource
from shellbox.machine import NetworkPolicy
from taskcompendium.importers.harbor.compose import COMPOSE_FILENAMES, read_compose
from taskcompendium.importers.harbor.config import TASK_CONFIG, HarborTaskConfig, UnsupportedHarborFeature
from taskcompendium.importers.harbor.images import resolve_image_digest
from taskcompendium.importers.harbor.package import JobSettings, PackageTests, image_references, lower_package
from taskcompendium.importers.harbor.sources import DOCKERFILE, pinner
from taskcompendium.models import EnvironmentRequirements, TaskSpec
from taskcompendium.pipeline.inputs import BlobPublisher, ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection, IntendedUse, RawRow

from experiments.post_training.task_curation.calibforge_fixtures import (
    NORMALIZED_CPUS,
    NORMALIZED_MEMORY_MB,
    NORMALIZED_STORAGE_MB,
    write_tar_gz,
)
from experiments.post_training.task_curation.environment_fidelity import (
    CONTEXT_DIR,
    EXTERNAL_IMAGE_COPY_SUPPORT,
    RAW_BUILD_REQUIRED,
    SETUP_NETWORK_RE,
    SETUP_ROOT,
    EnvironmentLoweringError,
    FixtureFile,
    PackageOverlay,
    compile_package_environment,
)
from experiments.post_training.task_curation.harbor_packages import (
    extract_package,
    package_rows,
    staged_tar_package_rows,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, HarborRepoSource, HfSource, process_rows
from experiments.post_training.task_curation.resource_blobs import resource_source
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat
from experiments.post_training.task_curation.task_tars import open_task_tar

VERSION = "2026.12.22.1"
REGISTRY_HOSTS = ("auth.docker.io", "registry-1.docker.io", "ghcr.io")
"""Registries the pinned packages build from or run, which a conversion job reads digests from."""

FWEINDEL = "FWeindel/validated-tasks"
FWEINDEL_REVISION = "317659ac88c8b706d318020c5fc3813a931fb6ec"
FWEINDEL_RELEASES = (
    ("facet_v2", "FACET v2 terminal tasks", "terminal"),
    ("facet_v3", "FACET v3 terminal tasks", "terminal"),
    ("fineenvs_v2", "FineEnvs v2 packaged-data tasks", "terminal"),
    ("fineenvs_v3", "FineEnvs v3 packaged-data tasks", "terminal"),
)
"""Each release's folder, which is also the catalog subset, with its upstream name and task family."""
PDBTHINK = "open-athena/pdbthink-coordinate-tasks"
PDBTHINK_REVISION = "3734406cb97b1702844319f9a5d860cbbf8fe660"
SCALE_SWE = "PrimeIntellect/Scale-SWE-Verified"
SCALE_SWE_REVISION = "2c29b67e0ea4d7819f60d8a10d7475a7ad89ccd6"
RST = "laion/rts-1k-rootless-apptainer"
RST_REVISION = "6dbb24eedc0d7ffe5431e1b052b0de8e19eaf6fe"
RTS_UPSTREAM = "Zhongzhi1228/Recursive-Task-Synthesis"
RTS_UPSTREAM_REVISION = "be44f96808d5a9b599d5cb024341ff00091adeb7"
RTS_UPSTREAM_SOURCE = f"Zhongzhi1228:{RTS_UPSTREAM}"
"""The full upstream release the laion RTS-1K subset is drawn from."""
RTS_UPSTREAM_LICENSE_SHA256 = "d557539df68e771cc1eedcc91d13f70fca930e508d11eedcafa4b15db49e3744"
RTS_UPSTREAM_LICENSE_QUOTE = "Creative Commons Attribution 4.0 International"
"""The pinned release's licence document, its digest and the line that names the licence."""
RTS_UPSTREAM_SNAPSHOT_COUNT = 85
RTS_UPSTREAM_SNAPSHOT_BASIS = (
    "Shellbox snapshot_identity over the overlay-consolidated rows: distinct digest-pinned base "
    f"images at the normalized {NORMALIZED_CPUS} CPU / {NORMALIZED_MEMORY_MB} MiB / "
    f"{NORMALIZED_STORAGE_MB} MiB task shape"
)
RTS_UPSTREAM_RECIPE_VERSION = "2026.12.23.1"

OVERLAY_ARCHIVE = "harbor-environment-fixtures.tar.gz"
OVERLAY_SCRIPT = "harbor-environment-setup.sh"
SETUP_RESOURCE_PREFIX = SETUP_ROOT.lstrip("/")
"""The per-task setup archive and script staged under the Harbor setup root."""
HOST_VALUE = "${"
"""A Harbor ``${VAR}`` reference is resolved on the host that starts the trial, never inside a sandbox."""


def host_verifier_variables(config: HarborTaskConfig) -> list[str]:
    """The verifier variables whose value is read from the host that starts the trial."""
    variables = dict(config.verifier.env)
    if config.verifier.environment is not None:
        variables.update(config.verifier.environment.env)
    return sorted(name for name, value in variables.items() if HOST_VALUE in value)


def package_config(payload: bytes) -> HarborTaskConfig:
    """A package archive's ``task.toml``, parsed without checking that the importer can lower it."""
    with open_task_tar(payload) as package:
        declared = package.extractfile(TASK_CONFIG)
        if declared is None:
            raise ValueError(f"package has no {TASK_CONFIG}")
        return HarborTaskConfig.model_validate(tomllib.loads(declared.read().decode("utf-8")))


def package_member_paths(payload: bytes) -> frozenset[str]:
    """Every member path of a package archive."""
    with open_task_tar(payload) as package:
        return frozenset(package.getnames())


class OverlayFallback(StrEnum):
    """Whether an overlay lowering failure keeps the pinned build context or defers the row."""

    DEFER = "defer"
    KEEP_PINNED_BUILD = "keep-pinned-build"


class SetupCommandPlacement(StrEnum):
    """Whether the package's setup commands stay separate or run inside the overlay script."""

    SEPARATE = "separate"
    IN_OVERLAY = "in-overlay"


SCALE_SWE_SETUP_TIMEOUT = 1800.0
SCALE_SWE_AGENT_TIMEOUT = 7200.0
SCALE_SWE_VERIFIER_TIMEOUT = 7200.0
SCALE_SWE_PATH = (
    "/opt/miniconda3/envs/testbed/bin:/opt/miniconda3/bin:"
    "/opt/conda/envs/testbed/bin:/opt/conda/bin:"
    "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
)
SCALE_SWE_PREAMBLE = """\
You must not search for, open, fetch, view, or copy anything that could reveal this task's reference solution \
or upstream fix. This includes the upstream repository, mirrors, forks, issues, pull requests, commits, branches, \
diffs, release notes, changelogs, CI logs, mailing-list discussions, pages summarizing the fix, queries likely to \
surface the exact bug or patch, or installing a newer release that already contains the fix. Rule of thumb: if a \
search has a meaningful chance of handing you the fix, do not run it.

The same applies to the repository's own history: work from the checked-out tree and its current-branch history. \
Do not copy or infer the fix from other branches, tags, remotes, reflogs, stashes, or broad history walks such as \
`git log --all`. Ordinary git usage such as `git status`, `git diff`, and current-branch `git log` is fine.
"""
SCALE_SWE_RESTORE = """\
git checkout "$base" -- tests/ test/ Test/ Tests/ 2>/dev/null || true
git ls-tree -r --name-only "$base" 2>/dev/null | while IFS= read -r path; do
  case "$path" in
    test_*.py|*/test_*.py|*_test.py|*/*_test.py|conftest.py|*/conftest.py)
      git checkout "$base" -- "$path" 2>/dev/null || true ;;
  esac
done
git ls-files --cached --others --exclude-standard 2>/dev/null | while IFS= read -r path; do
  case "$path" in
    tests/*|test/*|Test/*|Tests/*|test_*.py|*/test_*.py|*_test.py|*/*_test.py|conftest.py|*/conftest.py)
      if ! git cat-file -e "$base:$path" 2>/dev/null; then
        rm -f -- "$path"; git rm -q --cached -- "$path" 2>/dev/null || true
      fi ;;
  esac
done
"""
SCALE_SWE_TEST_SCRIPT = "#!/bin/bash\nset -uo pipefail\nmkdir -p /logs/verifier\npython /tests/grade.py\n"
SCALE_SWE_GRADE = '''\
"""Restore the source tests, run the released ids and write the reward the importer reads."""

import json
import os
import subprocess
import xml.etree.ElementTree as ElementTree
from pathlib import Path

CONFIG = json.loads(Path("/tests/config.json").read_text(encoding="utf-8"))
REWARD = Path("/logs/verifier/reward.txt")
REPORT = Path("/tmp/scaleswe-junit.xml")


def normalize(pytest_id: str) -> str:
    path = pytest_id.replace(".py", "").replace("::", ".").replace("/", ".")
    return ".".join(part for part in path.split(".") if part)


def every_id_passed(expected: list[str]) -> bool:
    try:
        report = ElementTree.parse(REPORT).getroot()
    except (OSError, ElementTree.ParseError):
        return False
    outcomes = {}
    for case in report.iter("testcase"):
        if case.find("skipped") is not None:
            continue
        failed = case.find("failure") is not None or case.find("error") is not None
        outcomes[f"{case.get('classname', '')}.{case.get('name', '')}"] = not failed
    return bool(expected) and all(outcomes.get(normalize(pytest_id)) is True for pytest_id in expected)


def main() -> None:
    workdir = Path(CONFIG["workdir"])
    environment = {**os.environ, "PATH": CONFIG["path"], "base": CONFIG["parent_commit"]}
    subprocess.run(["sh", "-c", CONFIG["restore"]], cwd=workdir, env=environment, check=False)
    if CONFIG["f2p_patch"].strip():
        patch = Path("/tmp/scaleswe-f2p.patch")
        patch.write_text(CONFIG["f2p_patch"], encoding="utf-8")
        for command in (
            ["git", "apply", "--verbose", str(patch)],
            ["git", "apply", "--verbose", "--ignore-space-change", "--ignore-whitespace", str(patch)],
            ["patch", "--batch", "--fuzz=5", "-p1", "-i", str(patch)],
        ):
            if subprocess.run(command, cwd=workdir, env=environment, check=False).returncode == 0:
                break
    if CONFIG["f2p_script"]:
        (workdir / "test_fail_to_pass.py").write_text(CONFIG["f2p_script"], encoding="utf-8")
    ids = json.loads(CONFIG["tests"])
    reward = 0
    if ids:
        pytest = subprocess.run(
            ["python", "-m", "pytest", "-q", f"--junitxml={REPORT}", "-o", "addopts=", *ids],
            cwd=workdir,
            env=environment,
            check=False,
        )
        reward = 1 if pytest.returncode == 0 and every_id_passed(ids) else 0
    REWARD.write_text(str(reward), encoding="utf-8")


if __name__ == "__main__":
    main()
'''


@cache
def image_digest(reference: str) -> str:
    """The digest a package's image reference names; a reference already pinned to a digest is kept as is."""
    return resolve_image_digest(reference)


def archived_package(row: dict[str, Any], _context: ConversionContext) -> dict[str, Any]:
    """Decode one cohort row into the package ``convert_package`` lowers."""
    return {"name": row["path"], "archive": row["task_binary"]}


def lower_directory(
    directory: Path,
    row: RawRow,
    job: JobSettings = JobSettings(),
    *,
    blobs: BlobPublisher | None = None,
) -> TaskSpec | ImportRejection:
    """Lower the package at ``directory`` as an equivalent Harbor job runs it, graded by its own tests."""
    try:
        return lower_package(
            directory,
            task_id=row.id,
            source=row.source,
            rule=PackageTests(),
            image_digests={reference: image_digest(reference) for reference in image_references(directory)},
            job=job,
            blobs=blobs,
        ).task
    except UnsupportedHarborFeature as error:
        return ImportRejection(kind=ImportFailureKind.UNSUPPORTED, reason="harbor_feature", detail=error.reason)


def healthcheck_as_setup(environment: dict[str, Any]) -> float | None:
    """Move a package's one-time start healthcheck into ``[environment].setup``.

    Some releases write their whole one-time setup into ``[environment.healthcheck]`` and set
    ``retries = 0``, which Harbor reads as a single start check. The importer models a healthcheck as
    a bounded start-readiness poll, which cannot express zero retries, and such a check is idempotent
    setup rather than a readiness probe. An existing setup command stays first and keeps the larger
    timeout. Returns the resulting setup timeout, or ``None`` when the package declares no setup.
    """
    healthcheck = environment.pop("healthcheck", None)
    setup = environment.get("setup")
    command = str(setup["command"]) if isinstance(setup, dict) else None
    timeout = float(setup["timeout_sec"]) if isinstance(setup, dict) else None
    if healthcheck is not None:
        check = str(healthcheck["command"])
        command = check if command is None else f"{command}\n{check}"
        timeout = max(timeout or 0.0, float(healthcheck.get("timeout_sec") or 600.0))
    if command is not None:
        environment["setup"] = {"command": command, "timeout_sec": timeout}
    return timeout


def migrate_healthcheck_setup(directory: Path) -> float | None:
    """Replay a package's start healthcheck as its setup command and return its declared setup timeout."""
    path = directory / "task.toml"
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    timeout = healthcheck_as_setup(config.setdefault("environment", {}))
    path.write_text(tomlkit.dumps(config), encoding="utf-8")
    return timeout


def _normalized_requirements(requirements: EnvironmentRequirements) -> EnvironmentRequirements:
    """Place the task on the cohort's one shape so each base image is one snapshot identity.

    Shellbox names a snapshot after its image and its rounded resources, so the cohort
    pins every task to ``NORMALIZED_CPUS``, ``NORMALIZED_MEMORY_MB`` and
    ``NORMALIZED_STORAGE_MB`` and admits a package's larger declaration at that shape.
    """
    return requirements.model_copy(
        update={
            "cpus": NORMALIZED_CPUS,
            "memory_mb": NORMALIZED_MEMORY_MB,
            "storage_mb": NORMALIZED_STORAGE_MB,
        }
    )


def _fixture_archive(files: Mapping[str, FixtureFile]) -> bytes:
    """Pack fixture files with modes and deterministic tar headers, streaming file bytes."""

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


def _setup_resources(overlay: PackageOverlay, blobs: BlobPublisher | None) -> tuple[TaskResource, ...]:
    """The agent overlay's build context: one archive, or one published resource per fixture file."""
    if blobs is None:
        return (
            TaskResource(
                path=f"{SETUP_RESOURCE_PREFIX}/{OVERLAY_ARCHIVE}",
                source=resource_source(_fixture_archive(overlay.fixture_files), None),
                mode="0644",
            ),
        )
    return tuple(
        TaskResource(
            path=f"{SETUP_RESOURCE_PREFIX}/{CONTEXT_DIR}/{name}",
            source=resource_source(fixture.path.read_bytes() if fixture.path is not None else fixture.content, blobs),
            mode=f"{fixture.mode:o}",
        )
        for name, fixture in sorted(overlay.fixture_files.items())
    )


def _overlay_task(
    task: TaskSpec,
    overlay: PackageOverlay,
    *,
    setup_command_placement: SetupCommandPlacement = SetupCommandPlacement.SEPARATE,
    blobs: BlobPublisher | None = None,
) -> TaskSpec:
    requirements = task.environment_requirements
    reference = overlay.base_reference
    pinned = pinner({reference: image_digest(reference)})(reference)
    setup_command = f"sh {SETUP_ROOT}/{OVERLAY_SCRIPT}"
    setup_commands = tuple(requirements.setup_commands)
    setup_script = overlay.setup_script
    if setup_command_placement is SetupCommandPlacement.IN_OVERLAY:
        if setup_commands:
            setup_script = setup_script.rstrip("\n") + "\n" + "\n".join(setup_commands) + "\n"
        setup_commands = (setup_command,)
    else:
        setup_commands = (setup_command, *setup_commands)
    needs_network = overlay.needs_network or any(
        SETUP_NETWORK_RE.search(command) for command in requirements.setup_commands
    )
    network_update: dict[str, Any] = {}
    if needs_network and requirements.network is NetworkPolicy.DENY:
        network_update = {"network": NetworkPolicy.ALLOW, "offline_after_setup": True}
    setup_resources = (
        *_setup_resources(overlay, blobs),
        TaskResource(
            path=f"{SETUP_RESOURCE_PREFIX}/{OVERLAY_SCRIPT}",
            source=InlineFile(content_base64=base64.b64encode(setup_script.encode()).decode("ascii")),
            mode="0644",
        ),
    )
    reserved = {resource.path for resource in setup_resources}
    if any(resource.path in reserved for resource in task.resources.worker):
        raise EnvironmentLoweringError("requires_reserved_setup_path_support")
    environment = _normalized_requirements(requirements).model_copy(
        update={
            "docker_image": pinned,
            "docker_build": None,
            "working_directory": requirements.working_directory or overlay.workdir,
            "setup_commands": setup_commands,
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
    resources = task.resources.model_copy(update={"worker": (*task.resources.worker, *setup_resources)})
    return task.model_copy(update={"environment_requirements": environment, "resources": resources})


@contextmanager
def _stash_environment_context(environment_dir: Path):
    """Hide build-context files while the Harbor importer lowers an overlay-backed package.

    The overlay compiler reads the files itself; the importer would otherwise base64 the whole
    build context into a DockerBuildContext that the overlay discards.
    """
    if not (environment_dir / DOCKERFILE).is_file():
        yield
        return
    compose = read_compose(environment_dir)
    if compose is not None and any(service.build is not None for service in compose.sidecars.values()):
        yield
        return
    keep = {DOCKERFILE, ".dockerignore", *COMPOSE_FILENAMES}
    stash = environment_dir.parent / ".stashed-environment"
    moved: list[tuple[Path, Path]] = []
    for path in sorted(environment_dir.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(environment_dir).as_posix()
        if relative in keep:
            continue
        target = stash / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(target))
        moved.append((target, path))
    try:
        yield
    finally:
        for source, destination in moved:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(destination))


def _lower_directory_package(
    directory: Path,
    row: RawRow,
    *,
    prepare: Callable[[Path], None] | None,
    overlay_fallback: OverlayFallback,
    setup_command_placement: SetupCommandPlacement,
    blobs: BlobPublisher | None = None,
) -> TaskSpec | ImportRejection:
    try:
        if prepare is not None:
            prepare(directory)
        with _stash_environment_context(directory / "environment"):
            task = lower_directory(directory, row, blobs=blobs)
    except UnsupportedHarborFeature as error:
        return ImportRejection(kind=ImportFailureKind.UNSUPPORTED, reason="harbor_feature", detail=error.reason)
    if isinstance(task, ImportRejection):
        return task
    if task.environment_requirements.docker_build is None:
        environment = _normalized_requirements(task.environment_requirements)
        return task.model_copy(update={"environment_requirements": environment})
    try:
        overlay = compile_package_environment(
            directory / "environment",
            archive_name=OVERLAY_ARCHIVE,
            script_name=OVERLAY_SCRIPT,
            context_dir=CONTEXT_DIR if blobs is not None else None,
        )
        result = _overlay_task(
            task,
            overlay,
            setup_command_placement=setup_command_placement,
            blobs=blobs,
        )
    except EnvironmentLoweringError as error:
        if overlay_fallback is OverlayFallback.KEEP_PINNED_BUILD and str(error) in {
            EXTERNAL_IMAGE_COPY_SUPPORT,
            RAW_BUILD_REQUIRED,
        }:
            raw = lower_directory(directory, row, blobs=blobs)
            if isinstance(raw, ImportRejection):
                return raw
            environment = _normalized_requirements(raw.environment_requirements)
            result = raw.model_copy(update={"environment_requirements": environment})
        else:
            return ImportRejection(
                kind=ImportFailureKind.UNSUPPORTED,
                reason="harbor_feature",
                detail=f"environment_overlay:{error}",
            )
    return result


def convert_package_with_shared_bases(
    row: RawRow,
    _context: ConversionContext,
    *,
    prepare: Callable[[Path], None] | None = None,
    overlay_fallback: OverlayFallback = OverlayFallback.DEFER,
    setup_command_placement: SetupCommandPlacement = SetupCommandPlacement.SEPARATE,
    blobs: BlobPublisher | None = None,
) -> TaskSpec | ImportRejection:
    """Lower one package onto its shared pinned base and per-task setup overlay.

    A package that already names a prebuilt image keeps it and only normalizes the task shape.
    ``prepare`` rewrites the extracted package before lowering. ``overlay_fallback`` chooses
    whether a Dockerfile that needs an external image stage or a raw build keeps its pinned build
    context; other lowering failures defer the row.
    ``setup_command_placement`` either keeps the declared environment setup commands separate
    or runs them at the end of the overlay script so start probes only validate the base image.
    """
    with TemporaryDirectory(prefix="harbor-cohort-") as root:
        directory = Path(root) / row.data["name"]
        extract_package(row.data["archive"], directory)
        return _lower_directory_package(
            directory,
            row,
            prepare=prepare,
            overlay_fallback=overlay_fallback,
            setup_command_placement=setup_command_placement,
            blobs=blobs,
        )


def lower_overlay_package(
    directory: Path,
    row: RawRow,
    *,
    prepare: Callable[[Path], None] | None = None,
    blobs: BlobPublisher | None = None,
) -> TaskSpec | ImportRejection:
    """Lower one extracted package onto its shared bases, deferring what the overlay cannot replay."""
    return _lower_directory_package(
        directory,
        row,
        prepare=prepare,
        overlay_fallback=OverlayFallback.DEFER,
        setup_command_placement=SetupCommandPlacement.SEPARATE,
        blobs=blobs,
    )


def convert_package(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    """Lower one row's Harbor package as its release serves it."""
    with TemporaryDirectory(prefix="harbor-cohort-") as root:
        directory = Path(root) / row.data["name"]
        extract_package(row.data["archive"], directory)
        return lower_directory(directory, row)


def scale_swe_package(row: RawRow, directory: Path) -> Path:
    """Write the Harbor package a Scale-SWE row describes: its image, repository state and released tests."""
    workdir = row.data["workdir"]
    setup = "cd " + workdir + "\n" + row.data["pre_commands"]
    instruction = SCALE_SWE_PREAMBLE + "\n\n" + row.data["problem_statement"]
    config = {
        "version": "1.2",
        "verifier": {"timeout_sec": SCALE_SWE_VERIFIER_TIMEOUT},
        "agent": {"timeout_sec": SCALE_SWE_AGENT_TIMEOUT},
        "environment": {
            "workdir": workdir,
            "cpus": 4,
            "memory_mb": 4096,
            "storage_mb": 10240,
            "allow_internet": True,
            "setup": {"command": setup, "timeout_sec": SCALE_SWE_SETUP_TIMEOUT},
        },
    }
    tests = [*json.loads(row.data["FAIL_TO_PASS"]), *json.loads(row.data["PASS_TO_PASS"])]
    files = {
        "instruction.md": instruction.encode(),
        "task.toml": tomlkit.dumps(config).encode(),
        "environment/Dockerfile": (f"FROM {row.data['image_url']}\nWORKDIR {workdir}\n").encode(),
        "tests/test.sh": SCALE_SWE_TEST_SCRIPT.encode(),
        "tests/grade.py": SCALE_SWE_GRADE.encode(),
        "tests/config.json": (
            json.dumps(
                {
                    "workdir": workdir,
                    "path": SCALE_SWE_PATH,
                    "parent_commit": row.data["parent_commit"],
                    "restore": SCALE_SWE_RESTORE,
                    "f2p_patch": row.data["f2p_patch"],
                    "f2p_script": row.data["f2p_script"],
                    "tests": json.dumps(tests),
                }
            ).encode()
        ),
        "solution/solution.patch": row.data["patch"].encode(),
        "solution/solve.sh": (
            ("#!/bin/sh\nset -eu\ncd " + workdir + "\ngit apply --verbose /solution/solution.patch\n").encode()
        ),
    }
    for name, content in files.items():
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        if name.endswith(".sh"):
            path.chmod(0o755)
    return directory


def convert_scale_swe(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    """Lower one verified Scale-SWE row as the Harbor package its harness runs."""
    with TemporaryDirectory(prefix="scale-swe-") as root:
        package = scale_swe_package(row, Path(root) / row.data["instance_id"])
        return lower_directory(package, row, JobSettings(setup_timeout=SCALE_SWE_SETUP_TIMEOUT))


def _fweindel_release(subset: str, upstream_name: str, family: str) -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.FWEINDEL,
            upstream_dataset="validated-tasks",
            upstream_name=upstream_name,
            upstream_url=f"https://huggingface.co/datasets/{FWEINDEL}/tree/{FWEINDEL_REVISION}/{subset}",
            subset=subset,
            family=family,
            task_format=TaskFormat.HARBOR,
            build_path="Harbor packages lowered from the release's task archive column",
            tags=("agentic", "harbor", "terminal"),
            notes=(
                f"The release's kept tasks at the {FWEINDEL} pin, each lowered from its native package archive "
                "with Harbor's own instruction, environment, tests and timeouts."
            ),
        ),
        config=CurationRecipe(
            name="harbor-" + subset.replace("_", "-"),
            version=VERSION,
            source=HfSource(
                FWEINDEL, FWEINDEL_REVISION, (f"{subset}/tasks.parquet",), SourceFormat.PARQUET, decode=archived_package
            ),
            convert=convert_package,
            intended_use=IntendedUse.TRAIN,
            web_hosts=REGISTRY_HOSTS,
        ),
        pipeline=process_rows,
    )


def _pdbthink() -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.OPENATHENA,
            upstream_dataset="pdbthink-coordinate-tasks",
            upstream_name="PDBThink v1.3.0 coordinate tasks",
            upstream_url=f"https://huggingface.co/datasets/{PDBTHINK}/tree/{PDBTHINK_REVISION}",
            family="protein-coordinate",
            task_format=TaskFormat.HARBOR,
            build_path="Harbor packages lowered from the training split's task archive column",
            tags=("agentic", "harbor", "protein-coordinate"),
            notes=(
                "The training split's tool-free coordinate tasks at the PDBThink pin, lowered from their "
                "native packages; the released verifier scores exact correctness with its own tolerances."
            ),
        ),
        config=CurationRecipe(
            name="harbor-pdbthink-coordinate-train",
            version=VERSION,
            source=HfSource(
                PDBTHINK, PDBTHINK_REVISION, ("data/train-*.parquet",), SourceFormat.PARQUET, decode=archived_package
            ),
            convert=convert_package,
            intended_use=IntendedUse.TRAIN,
            web_hosts=REGISTRY_HOSTS,
        ),
        pipeline=process_rows,
    )


def _scale_swe() -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.PRIME_INTELLECT,
            upstream_dataset=SCALE_SWE,
            upstream_name="Scale-SWE-Verified",
            upstream_url=f"https://huggingface.co/datasets/{SCALE_SWE}/tree/{SCALE_SWE_REVISION}",
            family="swe-repo",
            task_format=TaskFormat.HARBOR,
            build_path="Harbor package per verified row: the row's image, repository state and released tests",
            tags=("agentic", "harbor", "swe"),
            notes=(
                "The verified Scale-SWE rows at the Prime Intellect pin. Each row becomes the package its own "
                "harness describes: a per-task repository image, the parent commit's state, and the released "
                "fail-to-pass and pass-to-pass ids that every attempt must pass."
            ),
        ),
        config=CurationRecipe(
            name="harbor-scale-swe",
            version=VERSION,
            source=HfSource(SCALE_SWE, SCALE_SWE_REVISION, ("data/train-*.parquet",), SourceFormat.PARQUET),
            convert=convert_scale_swe,
            intended_use=IntendedUse.TRAIN,
            web_hosts=REGISTRY_HOSTS,
        ),
        pipeline=process_rows,
    )


def _rst() -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.RST,
            upstream_dataset=RST,
            upstream_name="Recursive Task Synthesis validated RTS-1K",
            upstream_url=f"https://huggingface.co/datasets/{RST}/tree/{RST_REVISION}",
            family="terminal",
            task_format=TaskFormat.HARBOR,
            build_path="Harbor package directories staged from the pinned repository",
            tags=("agentic", "harbor", "recursive-task-synthesis"),
            notes=(
                "The validated RTS-1K packages at the laion pin, each task directory staged as a package "
                "archive and lowered with the source's own environment, verifier and reward file."
            ),
        ),
        config=CurationRecipe(
            name="harbor-rts-validated",
            version=VERSION,
            source=HarborRepoSource(RST, RST_REVISION, read=package_rows, root="tasks"),
            convert=convert_package,
            intended_use=IntendedUse.TRAIN,
            web_hosts=REGISTRY_HOSTS,
        ),
        pipeline=process_rows,
    )


def rts_upstream_license_receipt() -> LicenseReceipt:
    """The upstream release's own CC BY 4.0 document at the pinned commit."""
    return LicenseReceipt(
        source_id=RTS_UPSTREAM_SOURCE,
        dataset_id=RTS_UPSTREAM,
        revision=RTS_UPSTREAM_REVISION,
        resolved_at="2026-12-22T23:10:00+00:00",
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{RTS_UPSTREAM}/blob/{RTS_UPSTREAM_REVISION}/LICENSE",
                kind="licence_file",
                sha256=RTS_UPSTREAM_LICENSE_SHA256,
                license_ids=["cc-by-4.0"],
                quoted_lines=[RTS_UPSTREAM_LICENSE_QUOTE],
            )
        ],
        bundled_third_party=False,
        model_generated_outputs=True,
    )


def _rts_upstream() -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.ZHONGZHI1228,
            upstream_dataset=RTS_UPSTREAM,
            upstream_name="Recursive Task Synthesis validated command-line tasks",
            upstream_url=huggingface_dataset_url(RTS_UPSTREAM, RTS_UPSTREAM_REVISION),
            family="terminal",
            task_format=TaskFormat.HARBOR,
            build_path="Harbor packages staged from each shard of the pinned repository tars",
            tags=("agentic", "harbor", "recursive-task-synthesis"),
            license_receipt=rts_upstream_license_receipt(),
            daytona_snapshot_count=RTS_UPSTREAM_SNAPSHOT_COUNT,
            daytona_count_basis=RTS_UPSTREAM_SNAPSHOT_BASIS,
            notes=(
                "The 37,484 command-line task packages the publisher released through recursive synthesis "
                "and executable validation, each lowered exactly as the laion RTS-1K subset it contains. "
                "Each Dockerfile build is replayed as a digest-pinned base image plus a per-task setup "
                "overlay, collapsing the release's build contexts onto its shared base images."
            ),
        ),
        config=CurationRecipe(
            name="harbor-rts-upstream",
            version=RTS_UPSTREAM_RECIPE_VERSION,
            source=HfSource(
                RTS_UPSTREAM,
                RTS_UPSTREAM_REVISION,
                ("data/tasks-*.tar",),
                SourceFormat.GENERATED,
                read=staged_tar_package_rows,
            ),
            convert=convert_package_with_shared_bases,
            intended_use=IntendedUse.TRAIN,
            web_hosts=REGISTRY_HOSTS,
        ),
        pipeline=process_rows,
    )


def sources() -> list[RlDataSource[CurationRecipe]]:
    return [
        *(_fweindel_release(*release) for release in FWEINDEL_RELEASES),
        _pdbthink(),
        _scale_swe(),
        _rst(),
        _rts_upstream(),
    ]
