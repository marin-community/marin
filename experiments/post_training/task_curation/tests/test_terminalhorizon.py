# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import io
import tarfile

from rigging.filesystem.storage_path import StoragePath
from taskcompendium.models import Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import RawRow

from experiments.post_training.task_curation.datasets.harbor_cohorts import convert_package
from experiments.post_training.task_curation.datasets.terminalhorizon import sources
from experiments.post_training.task_curation.harbor_packages import staged_tar_package_rows

IMAGE = "example.test/fixture@sha256:" + "a" * 64
PACKAGE = {
    "instruction.md": "Write the fixture report.\n",
    "task.toml": (
        'version = "1.0"\n\n[verifier]\ntimeout_sec = 90.0\n\n[agent]\ntimeout_sec = 30.0\n\n'
        f'[environment]\nworkdir = "/task"\ndocker_image = "{IMAGE}"\n'
    ),
    "tests/test.sh": "#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n",
    "solution/solve.sh": "#!/bin/sh\necho solution\n",
}


def _shard(tmp_path):
    path = tmp_path / "tasks-00000-of-00001.tar.gz"
    with tarfile.open(path, mode="w:gz") as archive:
        for task_id in ("task_b", "task_a"):
            for name, content in sorted(PACKAGE.items()):
                payload = content.encode()
                member = tarfile.TarInfo(f"{task_id}/{name}")
                member.size = len(payload)
                member.mode = 0o755 if name.endswith(".sh") else 0o644
                archive.addfile(member, io.BytesIO(payload))
    return path


def test_shard_reader_yields_one_package_archive_per_top_level_task_directory(tmp_path):
    rows = list(staged_tar_package_rows(StoragePath(str(_shard(tmp_path))), ConversionContext({}, None), depth=0))
    assert [row["name"] for row in rows] == ["task_b", "task_a"]
    task = convert_package(
        RawRow("0", Source(dataset="fixture", revision="1", row="0", importer_revision="1"), rows[0]),
        ConversionContext({}, None),
    )
    assert isinstance(task, TaskSpec)
    assert task.context.events[0].content == PACKAGE["instruction.md"]
    assert [resource.path for resource in task.resources.verifier] == ["test.sh"]


def test_declared_source_carries_the_card_license_receipt():
    source = sources()[0]
    assert source.info.license_receipt is not None
    assert source.info.license_receipt.dataset_id == "shunzou05/TerminalHorizon-Environment"
    source.require_license()
