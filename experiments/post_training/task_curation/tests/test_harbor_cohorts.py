# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The Atlas Harbor cohort declarations lower packages through the Harbor importer."""

import base64
import io
import json
import tarfile
from collections.abc import Mapping

import pytest
from finestore.rl.curation import SourceUse
from finestore.rl.licenses import LicenseCheckVerdict, check_license
from rigging.filesystem.storage_path import StoragePath
from shellbox.machine import NetworkPolicy
from taskcompendium.models import Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, IntendedUse, RawRow

from experiments.post_training.task_curation.datasets import harbor_cohorts
from experiments.post_training.task_curation.datasets.harbor_cohorts import (
    RTS_UPSTREAM,
    RTS_UPSTREAM_REVISION,
    RTS_UPSTREAM_SOURCE,
    convert_package,
    convert_scale_swe,
    scale_swe_package,
)
from experiments.post_training.task_curation.harbor_packages import staged_tar_package_rows
from experiments.post_training.task_curation.pipeline import HarborRepoSource
from experiments.post_training.task_curation.source import TaskFormat
from experiments.post_training.task_curation.tests.conversion import converted_task

DIGEST = "sha256:" + "a" * 64
IMAGE = f"example.test/fixture@{DIGEST}"
SERVED_IDS = frozenset(
    {
        "FWeindel:validated-tasks/facet_v2",
        "FWeindel:validated-tasks/facet_v3",
        "FWeindel:validated-tasks/fineenvs_v2",
        "FWeindel:validated-tasks/fineenvs_v3",
        "PrimeIntellect:PrimeIntellect/Scale-SWE-Verified",
        "OpenAthena:pdbthink-coordinate-tasks",
        "RST:laion/rts-1k-rootless-apptainer",
        RTS_UPSTREAM_SOURCE,
    }
)
PACKAGE = {
    "instruction.md": "Write the fixture report.\n",
    "task.toml": (
        'version = "1.0"\n\n[verifier]\ntimeout_sec = 90.0\n\n[agent]\ntimeout_sec = 30.0\n\n'
        f'[environment]\nworkdir = "/task"\ndocker_image = "{IMAGE}"\n'
    ),
    "tests/test.sh": "#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n",
    "solution/solve.sh": "#!/bin/sh\necho solution\n",
}
SCALE_SWE_ROW = {
    "instance_id": "fixture_repo_pr1",
    "workdir": "/workspace/fixture-repo",
    "image_url": IMAGE,
    "patch": "diff --git a/module.py b/module.py\n",
    "problem_statement": "# Title\nFix the failure.\n",
    "f2p_patch": "",
    "f2p_script": "import pytest\n\ndef test_fail_to_pass():\n    assert True\n",
    "FAIL_TO_PASS": json.dumps(["test_fail_to_pass.py::test_fail_to_pass"]),
    "PASS_TO_PASS": json.dumps(["tests/test_existing.py::test_existing"]),
    "pre_commands": "git checkout -f 0123456789abcdef\n",
    "parent_commit": "0123456789abcdef",
}
SOURCE = Source(dataset="fixture", revision="1", row="package", importer_revision="1")


def archive(files: Mapping[str, bytes], *, compress: bool = True) -> bytes:
    """One package archive with its files at the root, as a cohort row carries it."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz" if compress else "w") as package:
        for name, content in sorted(files.items()):
            member = tarfile.TarInfo(name)
            member.size = len(content)
            member.mode = 0o755 if name.endswith(".sh") else 0o644
            package.addfile(member, io.BytesIO(content))
    return buffer.getvalue()


def package_row(files: Mapping[str, str], *, name: str = "task_000010", compress: bool = True) -> RawRow:
    archive_bytes = archive({name: content.encode() for name, content in files.items()}, compress=compress)
    return RawRow(name, SOURCE, {"name": name, "archive": archive_bytes})


def cohort_row(source) -> dict:
    """A raw row in the shape the source's own reader and decoder produce for it."""
    if source.config.convert is convert_scale_swe:
        return SCALE_SWE_ROW
    if source.config.source.read is staged_tar_package_rows:
        return {"name": "task_000010", "archive": package_row(PACKAGE).data["archive"]}
    if isinstance(source.config.source, HarborRepoSource):
        return {"name": "task_000010", "archive": package_row(PACKAGE).data["archive"]}
    return {"path": "task_000010", "task_binary": package_row(PACKAGE).data["archive"]}


def dockerfile(task: TaskSpec) -> str:
    build = task.environment_requirements.docker_build
    assert build is not None
    resource = next(file for file in build.files if file.path == "Dockerfile")
    return base64.b64decode(resource.source.content_base64).decode()


def test_the_eight_cohort_ids_are_the_served_catalog_ids():
    sources = harbor_cohorts.sources()

    assert {source.info.id for source in sources} == SERVED_IDS
    for source in sources:
        assert source.declaration.status == "Available"
        assert source.info.task_format is TaskFormat.HARBOR


def test_the_rts_upstream_declares_train_use_and_its_cc_by_licence_at_the_pin():
    source = next(source for source in harbor_cohorts.sources() if source.info.id == RTS_UPSTREAM_SOURCE)
    receipt = source.info.license_receipt

    source.require_license()
    assert source.config.intended_use is IntendedUse.TRAIN
    assert source.intended_use is SourceUse.TRAIN
    assert receipt is not None
    assert (receipt.dataset_id, receipt.revision) == (RTS_UPSTREAM, RTS_UPSTREAM_REVISION)
    assert receipt.license_ids == ("cc-by-4.0",)
    assert check_license(receipt).verdict is LicenseCheckVerdict.PASS


@pytest.mark.parametrize("source", harbor_cohorts.sources(), ids=lambda source: source.info.id)
def test_each_cohort_lowers_the_package_rows_its_release_carries(source):
    task = converted_task(source.config, cohort_row(source))

    instruction = (
        SCALE_SWE_ROW["problem_statement"] if source.config.convert is convert_scale_swe else PACKAGE["instruction.md"]
    )
    assert instruction in task.context.events[0].content
    assert "test.sh" in [resource.path for resource in task.resources.verifier]
    assert "/logs/verifier/reward.json" in [file.path for file in task.grader.reward.files]


def test_a_package_archive_is_lowered_with_the_package_itself():
    task = convert_package(package_row(PACKAGE), ConversionContext({}, None))

    assert task.context.events[0].content == PACKAGE["instruction.md"]
    assert task.environment_requirements.working_directory == "/task"
    assert task.environment_requirements.network is NetworkPolicy.ALLOW
    assert [resource.path for resource in task.resources.verifier] == ["test.sh"]
    assert [resource.path for resource in task.resources.oracle] == ["solution/solve.sh"]
    assert task.grader.reward.files[0].path == "/logs/verifier/reward.json"


def test_an_uncompressed_package_archive_is_read_as_well():
    """The FWeindel releases stage an uncompressed tar in the row's archive column."""
    task = convert_package(package_row(PACKAGE, compress=False), ConversionContext({}, None))

    assert task.context.events[0].content == PACKAGE["instruction.md"]


def test_a_shard_tar_is_read_as_one_package_archive_per_directory(tmp_path):
    """A sharded release keeps every package under the tar's own top-level ``tasks`` directory."""
    shard = tmp_path / "tasks-00000.tar"
    members = [("tasks/rts_task_b", PACKAGE), ("tasks/rts_task_a", PACKAGE)]
    with tarfile.open(shard, mode="w") as archive:
        for path, content in [("tasks/README.md", "shard notes\n")] + [
            (f"{package}/{file}", content) for package, files in members for file, content in sorted(files.items())
        ]:
            payload = content.encode()
            member = tarfile.TarInfo(path)
            member.size = len(payload)
            member.mode = 0o644
            archive.addfile(member, io.BytesIO(payload))

    rows = list(staged_tar_package_rows(StoragePath(str(shard)), ConversionContext({}, None)))

    assert [row["name"] for row in rows] == [package.removeprefix("tasks/") for package, _ in members]
    task = convert_package(RawRow("0", SOURCE, rows[0]), ConversionContext({}, None))
    assert task.context.events[0].content == PACKAGE["instruction.md"]


def test_a_package_with_an_unsupported_feature_is_deferred():
    rejection = convert_package(
        package_row({**PACKAGE, "task.toml": PACKAGE["task.toml"] + "gpus = 1\n"}), ConversionContext({}, None)
    )

    assert isinstance(rejection, ImportRejection)
    assert rejection.reason == "harbor_feature"


def test_an_unpinned_image_is_pinned_to_the_digest_the_registry_serves(monkeypatch):
    monkeypatch.setattr(harbor_cohorts, "image_digest", lambda reference: DIGEST)
    files = {
        **PACKAGE,
        "task.toml": PACKAGE["task.toml"].replace(f'\ndocker_image = "{IMAGE}"', ""),
        "environment/Dockerfile": "FROM ubuntu:22.04\nWORKDIR /task\n",
    }

    task = convert_package(package_row(files), ConversionContext({}, None))

    assert f"FROM ubuntu:22.04@{DIGEST}" in dockerfile(task)


def test_a_scale_swe_row_becomes_the_package_its_harness_describes(tmp_path):
    package = scale_swe_package(RawRow("fixture", SOURCE, SCALE_SWE_ROW), tmp_path / "fixture_repo_pr1")

    config = json.loads((package / "tests/config.json").read_text())
    assert json.loads(config["tests"]) == [
        *json.loads(SCALE_SWE_ROW["FAIL_TO_PASS"]),
        *json.loads(SCALE_SWE_ROW["PASS_TO_PASS"]),
    ]
    assert config["parent_commit"] == SCALE_SWE_ROW["parent_commit"]
    assert (package / "solution/solution.patch").read_text() == SCALE_SWE_ROW["patch"]
    assert (package / "instruction.md").read_text().endswith(SCALE_SWE_ROW["problem_statement"])
