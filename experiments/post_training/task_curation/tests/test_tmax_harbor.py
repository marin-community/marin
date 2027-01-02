# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""TMax-15K Harbor declaration, ODC-BY lineage receipt and zip package reader."""

import zipfile

from finestore.rl.licenses import LicenseCheckVerdict, LicenseClass, check_license
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.datasets import harbor_cohorts, tmax_harbor
from experiments.post_training.task_curation.source import TaskFormat
from experiments.post_training.task_curation.tests.conversion import convert_row, converted_task, fixture_context

DIGEST = "sha256:" + "a" * 64
TASK_NAME = "task_000001_1a03ebc5"
PACKAGE_FILES = {
    "instruction.md": "Analyze the CSV data with Python and report the requested values.\n",
    "task.toml": (
        'schema_version = "1.1"\n\n[task]\nname = "tmax/task_000001_1a03ebc5"\n\n'
        "[agent]\ntimeout_sec = 600.0\n\n[verifier]\ntimeout_sec = 120.0\n\n"
        "[environment]\ncpus = 1\nmemory_mb = 2048\nallow_internet = true\n"
    ),
    "environment/Dockerfile": "FROM ubuntu:22.04\nWORKDIR /home/user\nRUN mkdir -p /home/user\n",
    "environment/post_install.sh": "#!/bin/bash\nset -e\n",
    "tests/test.sh": "#!/bin/bash\necho 0 > /logs/verifier/reward.txt\n",
    "tests/test_final_state.py": "def test_missing_output():\n    assert False\n",
}


def tmax_zip(tmp_path) -> StoragePath:
    path = tmp_path / "tasks.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for relpath, content in PACKAGE_FILES.items():
            archive.writestr(f"{TASK_NAME}/{relpath}", content)
    return StoragePath(str(path))


def test_the_tmax_source_pins_the_archive_and_passes_odc_by_lineage():
    source = tmax_harbor.source()
    assert source.info.id == "TMaxxx:TMax-15K-Harbor"
    assert source.info.task_format is TaskFormat.HARBOR
    assert source.intended_use.value == IntendedUse.TRAIN.value
    assert source.declaration.type == "RLVR"
    assert source.dataset is not None
    assert source.dataset.name == tmax_harbor.REPO
    assert source.dataset.revision == tmax_harbor.REVISION
    source.require_license()
    receipt = source.info.license_receipt
    assert receipt is not None
    assert receipt.license_ids == ("odc-by",)
    assert receipt.model_generated_outputs is True
    assert receipt.resolved_source is not None
    assert receipt.resolved_source.dataset_id == tmax_harbor.UPSTREAM_REPO
    assert receipt.resolved_source.revision == tmax_harbor.UPSTREAM_REVISION
    assert receipt.classification is LicenseClass.PERMISSIVE
    assert check_license(receipt).verdict is LicenseCheckVerdict.PASS
    assert source.config.source.repo == tmax_harbor.REPO
    assert source.config.source.revision == tmax_harbor.REVISION
    assert source.config.source.files == ("tasks.zip",)


def test_read_tmax_zip_yields_one_reproducible_package_per_task(tmp_path):
    source = tmax_harbor.source()
    staged = tmax_zip(tmp_path)
    rows = list(source.config.source.read(staged, fixture_context(source.config)))
    assert [row["name"] for row in rows] == [TASK_NAME]
    assert list(source.config.source.read(staged, fixture_context(source.config))) == rows

    raw_row = {"name": rows[0]["name"], "archive": rows[0]["archive"]}
    result = convert_row(source.config, raw_row)
    assert result.id == TASK_NAME


def test_the_tmax_package_lowers_onto_the_shared_ubuntu_base(monkeypatch, tmp_path):
    monkeypatch.setattr(harbor_cohorts, "image_digest", lambda _reference: DIGEST)
    source = tmax_harbor.source()
    rows = list(source.config.source.read(tmax_zip(tmp_path), fixture_context(source.config)))
    task = converted_task(source.config, {"name": rows[0]["name"], "archive": rows[0]["archive"]})
    assert task.context.events[0].content == PACKAGE_FILES["instruction.md"]
    requirements = task.environment_requirements
    assert requirements.docker_build is None
    assert requirements.docker_image == f"ubuntu:22.04@{DIGEST}"
    assert "test.sh" in [resource.path for resource in task.resources.verifier]
