# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""FineEnvs Repo2RLEnv declarations lower their task directories through the Harbor importer."""

import io
import tarfile
from collections.abc import Mapping

import pytest
from finestore.rl.licenses import LicenseCheckVerdict, LicenseClass, check_license
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.datasets import fineenvs_repo2rlenv, harbor_cohorts
from experiments.post_training.task_curation.datasets.fineenvs_repo2rlenv import RELEASES
from experiments.post_training.task_curation.datasets.harbor_cohorts import OVERLAY_SCRIPT
from experiments.post_training.task_curation.environment_fidelity import SETUP_ROOT
from experiments.post_training.task_curation.harbor_packages import package_archive
from experiments.post_training.task_curation.pipeline import HarborRepoSource
from experiments.post_training.task_curation.source import TaskFormat
from experiments.post_training.task_curation.tests.conversion import converted_task

DIGEST = "sha256:" + "a" * 64
PACKAGE = {
    "instruction.md": "Repair the fixture repository.\n",
    "task.toml": (
        'version = "1.0"\n\n[verifier]\ntimeout_sec = 90.0\n\n[agent]\ntimeout_sec = 30.0\n\n'
        '[environment]\nworkdir = "/workspace"\n'
    ),
    "environment/Dockerfile": "FROM python:3.12-slim\nWORKDIR /workspace\nRUN echo built > build.txt\n",
    "tests/test.sh": "#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n",
    "solution/solve.sh": "#!/bin/sh\necho solution\n",
}
APACHE_IDS = frozenset(
    {"FineEnvs:repo2rlenv-cve-patches", "FineEnvs:repo2rlenv-equivalence-tests", "FineEnvs:repo2rlenv-pr-diff"}
)
MIXED_IDS = frozenset({"FineEnvs:repo2rlenv-dataarc", "FineEnvs:repo2rlenv-endless-terminals"})


def archive(files: Mapping[str, str]) -> bytes:
    """One package archive with its files at the root, as ``package_rows`` yields it."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as bundle:
        for name, content in sorted(files.items()):
            payload = content.encode()
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            member.mode = 0o755 if name.endswith(".sh") else 0o644
            bundle.addfile(member, io.BytesIO(payload))
    return buffer.getvalue()


def package_row(files: Mapping[str, str] = PACKAGE) -> dict:
    """One reader-shaped raw row, as ``package_rows`` yields it."""
    return {"name": "task_000010", "archive": archive(files)}


def test_each_declaration_pins_its_release_task_directories():
    sources = fineenvs_repo2rlenv.sources()

    assert {source.info.id for source in sources} == APACHE_IDS | MIXED_IDS
    for source, release in zip(sources, RELEASES, strict=True):
        assert source.info.task_format is TaskFormat.HARBOR
        assert source.config.intended_use is IntendedUse.TRAIN
        assert isinstance(source.config.source, HarborRepoSource)
        assert (source.config.source.name, source.config.source.revision) == (release.dataset, release.revision)
        assert source.config.source.root == "tasks"


@pytest.mark.parametrize("release", RELEASES, ids=lambda release: release.dataset)
def test_a_task_directory_lowers_onto_the_shared_base_with_a_setup_overlay(monkeypatch, release):
    monkeypatch.setattr(harbor_cohorts, "image_digest", lambda reference: DIGEST)
    task = converted_task(fineenvs_repo2rlenv._release(release).config, package_row())

    assert task.context.events[0].content == PACKAGE["instruction.md"]
    requirements = task.environment_requirements
    assert requirements.docker_build is None
    assert requirements.docker_image == f"python:3.12-slim@{DIGEST}"
    assert requirements.setup_commands[0] == f"sh {SETUP_ROOT}/{OVERLAY_SCRIPT}"
    assert [resource.path for resource in task.resources.verifier] == ["test.sh"]


@pytest.mark.parametrize("release", RELEASES, ids=lambda release: release.dataset)
def test_the_staged_package_archive_reads_back_as_one_task(release, tmp_path):
    """``HarborRepoSource`` writes one reproducible archive per task directory, which the reader yields."""
    directory = tmp_path / "tasks" / "task_000010"
    directory.mkdir(parents=True)
    for name, content in PACKAGE.items():
        path = directory / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    staged = tmp_path / "tasks" / "task_000010.tar.gz"
    staged.write_bytes(package_archive(directory))

    source = fineenvs_repo2rlenv._release(release)
    rows = list(source.config.source.read(StoragePath(str(staged)), ConversionContext({}, None)))

    assert [row["name"] for row in rows] == ["task_000010"]
    task = converted_task(source.config, rows[0])
    assert task.context.events[0].content == PACKAGE["instruction.md"]


def test_apache_releases_pass_the_license_policy():
    for source in fineenvs_repo2rlenv.sources():
        if source.info.id not in APACHE_IDS:
            continue
        source.require_license()
        receipt = source.info.license_receipt
        assert receipt is not None
        assert receipt.classification is LicenseClass.PERMISSIVE
        assert check_license(receipt).verdict is LicenseCheckVerdict.PASS


def test_mixed_source_releases_are_held_for_license_review():
    for source in fineenvs_repo2rlenv.sources():
        if source.info.id not in MIXED_IDS:
            continue
        receipt = source.info.license_receipt
        assert receipt is not None
        assert receipt.classification is LicenseClass.UNKNOWN
        assert check_license(receipt).verdict is not LicenseCheckVerdict.PASS
        with pytest.raises(ValueError, match="blocks ingest"):
            source.require_license()
