# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Nvidia Nemotron-Terminal-Synthetic-Tasks: the mixed skill-based Harbor task tarballs.

The pinned repository ships nested task directories inside gzipped tarballs under
``skill_based/mixed/``. ``nested_tar_package_rows`` streams each tarball, finds the task
directories that hold ``task.toml`` and yields one reproducible package archive per task in the
shape ``harbor_packages.package_rows`` yields. ``prepare_nemotron_terminal`` removes the private
``environment.docker_image`` reference so the package's public Dockerfile is lowered onto its
digest-pinned base image plus a setup overlay.
"""

from __future__ import annotations

import re
import shlex
import tarfile
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import tomlkit
from finestore.rl.curation import source_identifier
from finestore.rl.licenses import LICENSE_RESOLVER_VERSION, LicenseEvidence, LicenseReceipt
from finestore.rl.status_taxonomy import DataRestriction
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.datasets.harbor_cohorts import (
    REGISTRY_HOSTS,
    convert_package_with_shared_bases,
)
from experiments.post_training.task_curation.harbor_packages import (
    TASK_CONFIG,
    _package_member_path,
    package_archive_row,
)
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

VERSION = "2027.01.01.3"
RESOLVED_AT = "2027-01-01T15:00:00+00:00"
REPO = "nvidia/Nemotron-Terminal-Synthetic-Tasks"
REVISION = "7e53648e183cee7bcb0aed623cc91a121d37fa38"
README_SHA256 = "9890af8f9185184fd7ecfd5147f713f054ffcc62e8131e3ba53fae91dbf7310b"
SUBSET = "mixed"
FILES = ("skill_based/mixed/*.tar.gz",)
SOURCE_ID = source_identifier(SourceOrigin.NVIDIA, "Nemotron-Terminal-Synthetic-Tasks", SUBSET, None)


def license_receipt() -> LicenseReceipt:
    """CC-BY-4.0 on the pinned card."""
    return LicenseReceipt(
        source_id=SOURCE_ID,
        dataset_id=REPO,
        revision=REVISION,
        resolved_at=RESOLVED_AT,
        resolver_version=LICENSE_RESOLVER_VERSION,
        evidence=[
            LicenseEvidence(
                url=f"https://huggingface.co/datasets/{REPO}/blob/{REVISION}/README.md",
                kind="readme_license",
                sha256=README_SHA256,
                license_ids=["cc-by-4.0"],
                quoted_lines=["license: cc-by-4.0"],
            )
        ],
        bundled_third_party=True,
        model_generated_outputs=False,
    )


def _test_dependencies(directory: Path) -> list[str]:
    """The test runner packages the task's test.sh installs, plus its declared requirements."""
    packages = ["pytest", "pytest-json-ctrf"]
    requirements = directory / "tests" / "test_requirements.txt"
    if requirements.is_file():
        for line in requirements.read_text().splitlines():
            package = line.strip()
            if package and not package.startswith("#"):
                packages.append(package)
    return packages


def prepare_nemotron_terminal(directory: Path) -> None:
    """Make the package's test dependencies part of its environment setup.

    The pinned task.toml names a private registry image; dropping that field lowers the package's
    public Dockerfile instead. Its tests/test.sh installs pytest and the task's test requirements
    with pip during grading, which the Atlas offline grading contract cannot reach. The packages
    move into a best-effort Dockerfile RUN executed online during environment setup, so a test
    requirement missing from the public image does not fail the whole build and any failure is
    visible in the build log. test.sh replaces its first ``set -e`` with ``set +e`` (so errexit
    stays off for the rest of the script) and turns the online pip calls into no-ops, letting it
    reach its reward-writing contract offline.
    """
    config = directory / "task.toml"
    document = tomlkit.parse(config.read_text())
    environment = document.get("environment")
    if isinstance(environment, dict) and "docker_image" in environment:
        del environment["docker_image"]
        config.write_text(tomlkit.dumps(document))
    dockerfile = directory / "environment" / "Dockerfile"
    if dockerfile.is_file():
        packages = _test_dependencies(directory)
        install = (
            "python3 -m pip install --break-system-packages --quiet "
            + " ".join(shlex.quote(package) for package in packages)
            + " || true"
        )
        text = dockerfile.read_text()
        dockerfile.write_text(text.rstrip("\n") + f"\n\nRUN {install}\n")
    test_script = directory / "tests" / "test.sh"
    if test_script.is_file():
        text = test_script.read_text()
        text = text.replace("set -e\n", "set +e\n", 1)
        text = re.sub(
            r"^pip install --break-system-packages --quiet pytest pytest-json-ctrf\s*$",
            ": # test packages are installed during environment setup",
            text,
            flags=re.MULTILINE,
        )
        text = text.replace(
            'pip install --break-system-packages "$package"',
            ": # requirement is installed during environment setup",
        )
        test_script.write_text(text)


def nested_tar_package_rows(path: StoragePath | Path, _context: ConversionContext) -> Iterator[dict[str, Any]]:
    """One row per task directory inside a nested skill-based task tarball.

    Task directories sit at several depths (``root/category/task`` or ``category/task``). The tar
    is scanned for the directories that hold ``task.toml``, then streamed again to stage each
    package and yield one reproducible archive row.
    """
    with TemporaryDirectory(prefix="harbor-nested-tar-") as root:
        scratch = Path(root)
        with path.open("rb") as stream, tarfile.open(fileobj=stream, mode="r|*") as archive:
            task_dirs: set[str] = set()
            for member in archive:
                relative = _package_member_path(member.name).as_posix()
                if member.isfile() and relative.rsplit("/", 1)[-1] == TASK_CONFIG:
                    task_dirs.add(relative.rsplit("/", 1)[0])
        if not task_dirs:
            raise ValueError(f"{path.name} has no Harbor task directory")
        current: str | None = None
        staged_dir: Path | None = None

        def finish() -> dict[str, Any] | None:
            nonlocal staged_dir
            if staged_dir is None:
                return None
            row = package_archive_row(staged_dir)
            staged_dir = None
            return row

        with path.open("rb") as stream, tarfile.open(fileobj=stream, mode="r|*") as archive:
            for member in archive:
                relative = _package_member_path(member.name).as_posix()
                parts = relative.split("/")
                task_dir = None
                for index in range(len(parts) - 1, 0, -1):
                    candidate = "/".join(parts[:index])
                    if candidate in task_dirs:
                        task_dir = candidate
                        break
                if task_dir is None:
                    continue
                if task_dir != current:
                    row = finish()
                    if row is not None:
                        yield row
                    current = task_dir
                    staged_dir = scratch / task_dir.rsplit("/", 1)[-1]
                assert staged_dir is not None
                relative_in_package = relative[len(task_dir) + 1 :]
                if not relative_in_package:
                    continue
                target = staged_dir / relative_in_package
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    archive.extract(
                        member.replace(name=f"{staged_dir.name}/{relative_in_package}"),
                        scratch,
                        filter="data",
                    )
        row = finish()
        if row is not None:
            yield row


def _nemotron_terminal() -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            origin=SourceOrigin.NVIDIA,
            upstream_dataset="Nemotron-Terminal-Synthetic-Tasks",
            upstream_name="Nemotron-Terminal-Synthetic-Tasks",
            subset=SUBSET,
            upstream_url=f"https://huggingface.co/datasets/{REPO}/tree/{REVISION}/skill_based/{SUBSET}",
            family="terminal",
            task_format=TaskFormat.HARBOR,
            build_path="Harbor packages staged from the release's nested skill-based task tarballs",
            tags=("rlvr", "agentic", "multi-turn", "harbor", "terminal", "license:cc-by-4.0"),
            license_receipt=license_receipt(),
            notes=(
                "The mixed skill-based tarballs of the pinned release: data-processing, data-science, "
                "debugging, file-operations, scientific-computing and security tasks, each a Harbor package "
                "lowered with its own instruction, Dockerfile, tests and solution note. The pinned task.toml "
                "names a private gitlab-master.nvidia.com image; the declaration drops that field so the "
                "package's public Dockerfile is lowered onto its digest-pinned base image plus a setup overlay."
            ),
        ),
        config=CurationRecipe(
            name="harbor-nemotron-terminal-mixed",
            version=VERSION,
            source=HfSource(REPO, REVISION, FILES, SourceFormat.GENERATED, read=nested_tar_package_rows),
            convert=partial(convert_package_with_shared_bases, prepare=prepare_nemotron_terminal),
            intended_use=IntendedUse.TRAIN,
            web_hosts=REGISTRY_HOSTS,
        ),
        pipeline=process_rows,
    )


def sources() -> list[RlDataSource[Any]]:
    return [_nemotron_terminal()]
