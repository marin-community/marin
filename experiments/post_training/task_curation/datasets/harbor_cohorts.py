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
import re
import shutil
import tarfile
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
from taskcompendium.importers.harbor.config import UnsupportedHarborFeature
from taskcompendium.importers.harbor.images import resolve_image_digest
from taskcompendium.importers.harbor.package import JobSettings, PackageTests, image_references, lower_package
from taskcompendium.importers.harbor.sources import DOCKERFILE, pinner
from taskcompendium.models import EnvironmentRequirements, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection, IntendedUse, RawRow

from experiments.post_training.task_curation.calibforge_fixtures import (
    NORMALIZED_CPUS,
    NORMALIZED_MEMORY_MB,
    NORMALIZED_STORAGE_MB,
    write_tar_gz,
)
from experiments.post_training.task_curation.environment_fidelity import (
    EXTERNAL_IMAGE_COPY_SUPPORT,
    RAW_BUILD_REQUIRED,
    SETUP_NETWORK_RE,
    SETUP_ROOT,
    EnvironmentLoweringError,
    FixtureFile,
    PackageOverlay,
    compile_package_environment,
)
from experiments.post_training.task_curation.harbor_packages import package_rows, staged_tar_package_rows
from experiments.post_training.task_curation.pipeline import CurationRecipe, HarborRepoSource, HfSource, process_rows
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


class RuntimeShape(StrEnum):
    """Whether a package keeps its Harbor services or matches the single-container runtime."""

    STANDARD = "standard"
    SINGLE_CONTAINER = "single-container"


class ExternalImageCopy(StrEnum):
    """Whether an external-image COPY keeps the pinned build context or defers the row."""

    DEFER = "defer"
    KEEP_PINNED_BUILD = "keep-pinned-build"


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


def lower_directory(directory: Path, row: RawRow, job: JobSettings = JobSettings()) -> TaskSpec | ImportRejection:
    """Lower the package at ``directory`` as an equivalent Harbor job runs it, graded by its own tests."""
    try:
        return lower_package(
            directory,
            task_id=row.id,
            source=row.source,
            rule=PackageTests(),
            image_digests={reference: image_digest(reference) for reference in image_references(directory)},
            job=job,
        ).task
    except UnsupportedHarborFeature as error:
        return ImportRejection(kind=ImportFailureKind.UNSUPPORTED, reason="harbor_feature", detail=error.reason)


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


def _overlay_task(
    task: TaskSpec,
    overlay: PackageOverlay,
    *,
    normalize_resources: bool = True,
    fold_setup_commands: bool = False,
) -> TaskSpec:
    requirements = task.environment_requirements
    reference = overlay.base_reference
    pinned = pinner({reference: image_digest(reference)})(reference)
    setup_command = f"sh {SETUP_ROOT}/{OVERLAY_SCRIPT}"
    setup_commands = tuple(requirements.setup_commands)
    setup_script = overlay.setup_script
    if fold_setup_commands:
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
    archive_resource = TaskResource(
        path=f"{SETUP_RESOURCE_PREFIX}/{OVERLAY_ARCHIVE}",
        source=InlineFile(content_base64=base64.b64encode(_fixture_archive(overlay.fixture_files)).decode("ascii")),
        mode="0644",
    )
    script_resource = TaskResource(
        path=f"{SETUP_RESOURCE_PREFIX}/{OVERLAY_SCRIPT}",
        source=InlineFile(content_base64=base64.b64encode(setup_script.encode()).decode("ascii")),
        mode="0644",
    )
    reserved = {archive_resource.path, script_resource.path}
    if any(resource.path in reserved for resource in task.resources.worker):
        raise EnvironmentLoweringError("requires_reserved_setup_path_support")
    base_environment = _prepare_resources(requirements, normalize_resources=normalize_resources)
    environment = base_environment.model_copy(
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
    resources = task.resources.model_copy(update={"worker": (*task.resources.worker, archive_resource, script_resource)})
    return task.model_copy(update={"environment_requirements": environment, "resources": resources})


def _single_container_environment(
    requirements: EnvironmentRequirements, *, working_directory: str | None
) -> EnvironmentRequirements:
    service_names = [service.name for service in requirements.services]
    environment_variables = dict(requirements.environment_variables)
    for name in service_names:
        pattern = re.compile(rf"(?<=//){re.escape(name)}(?=[:/]|$)|^{re.escape(name)}(?=:)")
        for key, value in environment_variables.items():
            environment_variables[key] = pattern.sub("127.0.0.1", value)
    environment_variables.setdefault("MAKEFLAGS", "-j8")
    environment_variables.setdefault("CMAKE_BUILD_PARALLEL_LEVEL", "8")
    environment_variables.setdefault("AWS_MAX_ATTEMPTS", "1")
    environment_variables.setdefault("AWS_METADATA_SERVICE_TIMEOUT", "1")
    environment_variables.setdefault("AWS_METADATA_SERVICE_NUM_ATTEMPTS", "1")
    return requirements.model_copy(
        update={
            "services": (),
            "readiness": None,
            "execution_user": "root",
            "working_directory": working_directory,
            "environment_variables": environment_variables,
        }
    )


def _finalize_task(task: TaskSpec, runtime_shape: RuntimeShape, *, working_directory: str | None = None) -> TaskSpec:
    """Normalize a task to the single-container shape.

    ``working_directory`` is the directory the overlay replayed from the package's Dockerfile. An
    overlay's base image carries no such directory, so the caller passes it and the task keeps it; a
    package that keeps its own image or build context passes None so the image's own workdir applies.
    """
    if runtime_shape is RuntimeShape.STANDARD:
        return task
    return task.model_copy(
        update={
            "environment_requirements": _single_container_environment(
                task.environment_requirements, working_directory=working_directory
            )
        }
    )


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


def _prepare_resources(requirements: EnvironmentRequirements, *, normalize_resources: bool) -> EnvironmentRequirements:
    return _normalized_requirements(requirements) if normalize_resources else requirements


def _lower_directory_package(
    directory: Path,
    row: RawRow,
    *,
    prepare: Callable[[Path], None] | None,
    external_image_copy: ExternalImageCopy,
    runtime_shape: RuntimeShape,
    normalize_resources: bool,
    fold_setup_commands: bool = False,
) -> TaskSpec | ImportRejection:
    if prepare is not None:
        try:
            prepare(directory)
        except UnsupportedHarborFeature as error:
            return ImportRejection(kind=ImportFailureKind.UNSUPPORTED, reason="harbor_feature", detail=error.reason)
    with _stash_environment_context(directory / "environment"):
        task = lower_directory(directory, row)
    if isinstance(task, ImportRejection):
        return task
    if task.environment_requirements.docker_build is None:
        environment = _prepare_resources(task.environment_requirements, normalize_resources=normalize_resources)
        return _finalize_task(task.model_copy(update={"environment_requirements": environment}), runtime_shape)
    try:
        overlay = compile_package_environment(
            directory / "environment",
            archive_name=OVERLAY_ARCHIVE,
            script_name=OVERLAY_SCRIPT,
        )
        result = _overlay_task(
            task,
            overlay,
            normalize_resources=normalize_resources,
            fold_setup_commands=fold_setup_commands,
        )
    except EnvironmentLoweringError as error:
        if external_image_copy is ExternalImageCopy.KEEP_PINNED_BUILD and str(error) in {
            EXTERNAL_IMAGE_COPY_SUPPORT,
            RAW_BUILD_REQUIRED,
        }:
            raw = lower_directory(directory, row)
            if isinstance(raw, ImportRejection):
                return raw
            environment = _prepare_resources(raw.environment_requirements, normalize_resources=normalize_resources)
            result = raw.model_copy(update={"environment_requirements": environment})
        else:
            return ImportRejection(
                kind=ImportFailureKind.UNSUPPORTED,
                reason="harbor_feature",
                detail=f"environment_overlay:{error}",
            )
        return _finalize_task(result, runtime_shape)
    return _finalize_task(result, runtime_shape, working_directory=result.environment_requirements.working_directory)


def convert_package_with_shared_bases(
    row: RawRow,
    _context: ConversionContext,
    *,
    prepare: Callable[[Path], None] | None = None,
    external_image_copy: ExternalImageCopy = ExternalImageCopy.DEFER,
    runtime_shape: RuntimeShape = RuntimeShape.STANDARD,
    normalize_resources: bool = True,
    fold_setup_commands: bool = False,
) -> TaskSpec | ImportRejection:
    """Lower one package onto its shared pinned base and per-task setup overlay.

    A package that already names a prebuilt image keeps it and only normalizes the task shape.
    ``prepare`` rewrites the extracted package before lowering. ``external_image_copy`` chooses
    whether an external-image COPY keeps its pinned build context or defers the row, and
    ``runtime_shape`` chooses whether services, readiness and non-root execution are kept.
    ``normalize_resources`` pins the task to the cohort's normalized machine shape; False keeps
    the release's declared resources. ``fold_setup_commands`` runs the declared environment setup
    commands at the end of the task's setup script so start probes only validate the base image.
    """
    source_directory = row.data.get("directory")
    if source_directory is not None:
        return _lower_directory_package(
            Path(source_directory),
            row,
            prepare=prepare,
            external_image_copy=external_image_copy,
            runtime_shape=runtime_shape,
            normalize_resources=normalize_resources,
            fold_setup_commands=fold_setup_commands,
        )
    with TemporaryDirectory(prefix="harbor-cohort-") as root:
        directory = Path(root) / row.data["name"]
        with open_task_tar(row.data["archive"]) as package:
            package.extractall(directory, filter="data")
        return _lower_directory_package(
            directory,
            row,
            prepare=prepare,
            external_image_copy=external_image_copy,
            runtime_shape=runtime_shape,
            normalize_resources=normalize_resources,
            fold_setup_commands=fold_setup_commands,
        )


def convert_package(row: RawRow, _context: ConversionContext) -> TaskSpec | ImportRejection:
    """Lower one row's Harbor package as its release serves it."""
    with TemporaryDirectory(prefix="harbor-cohort-") as root:
        directory = Path(root) / row.data["name"]
        with open_task_tar(row.data["archive"]) as package:
            package.extractall(directory, filter="data")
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
