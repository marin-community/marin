# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import base64
import io
import tarfile

from rigging.filesystem.storage_path import StoragePath
from shellbox.machine import NetworkPolicy
from taskcompendium.models import Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow

from experiments.post_training.task_curation.datasets import terminalhorizon
from experiments.post_training.task_curation.datasets.harbor_cohorts import convert_package
from experiments.post_training.task_curation.datasets.terminalhorizon import sources
from experiments.post_training.task_curation.environment import dockerfile_instructions
from experiments.post_training.task_curation.environment_fidelity import parse_dockerfile_instructions
from experiments.post_training.task_curation.harbor_packages import staged_tar_package_rows
from experiments.post_training.task_curation.tests.task_tar_fixtures import pack_tar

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


def test_the_terminalhorizon_reader_carries_package_bytes_after_it_is_drained(tmp_path):
    """The sample panel and full expansion convert rows after the shard reader returns."""
    rows = list(terminalhorizon.read_shard(StoragePath(str(_shard(tmp_path))), ConversionContext({}, None)))
    assert [row["name"] for row in rows] == ["task_b", "task_a"]
    assert all("archive" in row and "directory" not in row for row in rows)

    task = terminalhorizon.convert(
        RawRow("0", Source(dataset="fixture", revision="1", row="0", importer_revision="1"), rows[1]),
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


def _package_archive(files: dict[str, str]) -> bytes:
    return pack_tar(
        {name: (content.encode(), 0o755 if name.endswith(".sh") else 0o644) for name, content in sorted(files.items())}
    )


def test_conversion_normalizes_single_service_compose_and_pins_images():
    files = {
        **PACKAGE,
        "task.toml": PACKAGE["task.toml"].replace(f'\ndocker_image = "{IMAGE}"', ""),
        "environment/Dockerfile": "FROM python:3.11-slim\nWORKDIR /app\nCOPY run.sh /app/run.sh\n",
        "environment/run.sh": "#!/bin/sh\necho ok\n",
        "environment/docker-compose.yaml": (
            "services:\n"
            "  main:\n"
            "    command: ['python', 'app.py']\n"
            "    privileged: true\n"
            "    environment:\n"
            "      MAIN_FLAG: ok\n"
        ),
    }
    row = RawRow(
        "0",
        Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
        {"name": "task_0", "archive": _package_archive(files)},
    )

    task = terminalhorizon.convert(row, ConversionContext({}, None))

    assert isinstance(task, TaskSpec)
    requirements = task.environment_requirements
    assert requirements.docker_image == (f"python:3.11-slim@{terminalhorizon.IMAGE_DIGESTS['python:3.11-slim']}")
    assert requirements.docker_build is None
    assert requirements.services == ()
    assert requirements.readiness is None
    assert requirements.execution_user == "root"
    assert requirements.working_directory == "/task"
    assert requirements.environment_variables["MAIN_FLAG"] == "ok"


def test_compose_sidecar_services_are_deferred():
    files = {
        **PACKAGE,
        "task.toml": PACKAGE["task.toml"].replace(f'\ndocker_image = "{IMAGE}"', ""),
        "environment/Dockerfile": "FROM python:3.11-slim\nWORKDIR /app\n",
        "environment/docker-compose.yaml": (
            "services:\n" "  main:\n" "    build: .\n" "  db:\n" "    image: postgres:16-bookworm\n"
        ),
    }
    row = RawRow(
        "0",
        Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
        {"name": "task_0", "archive": _package_archive(files)},
    )

    rejection = terminalhorizon.convert(row, ConversionContext({}, None))

    assert isinstance(rejection, ImportRejection)
    assert rejection.reason == "harbor_feature"
    assert rejection.detail == "compose_sidecar_services"


def test_network_setup_runs_online_and_fits_the_sandbox_shape():
    files = {
        **PACKAGE,
        "task.toml": (
            'version = "1.0"\n\n[verifier]\ntimeout_sec = 90.0\n\n[agent]\ntimeout_sec = 30.0\n\n'
            '[environment]\nworkdir = "/task"\nallow_internet = false\n'
            "cpus = 8\nmemory_mb = 16384\nstorage_mb = 10240\n"
        ),
        "environment/Dockerfile": "FROM python:3.11-slim\nWORKDIR /task\nRUN apt-get update && pip install example\n",
    }
    row = RawRow(
        "0",
        Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
        {"name": "task_0", "archive": _package_archive(files)},
    )

    task = terminalhorizon.convert(row, ConversionContext({}, None))

    assert isinstance(task, TaskSpec)
    requirements = task.environment_requirements
    assert requirements.network is NetworkPolicy.ALLOW
    assert requirements.offline_after_setup is True
    assert (requirements.cpus, requirements.memory_mb, requirements.storage_mb) == (
        terminalhorizon.RUNTIME_CPUS,
        terminalhorizon.RUNTIME_MEMORY_MB,
        terminalhorizon.RUNTIME_STORAGE_MB,
    )


def test_raw_build_packages_run_as_root_in_the_single_container_shape():
    files = {
        **PACKAGE,
        "task.toml": PACKAGE["task.toml"].replace(f'\ndocker_image = "{IMAGE}"', ""),
        "environment/Dockerfile": "FROM opensearchproject/opensearch:2.17.1\nUSER opensearch\n",
    }
    row = RawRow(
        "0",
        Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
        {"name": "task_0", "archive": _package_archive(files)},
    )

    task = terminalhorizon.convert(row, ConversionContext({}, None))

    assert isinstance(task, TaskSpec)
    environment = task.environment_requirements
    assert environment.docker_build is not None
    assert environment.execution_user == "root"
    assert environment.working_directory is None
    dockerfile_resource = next(resource for resource in environment.docker_build.files if resource.path == "Dockerfile")
    dockerfile_text = base64.b64decode(dockerfile_resource.source.content_base64).decode("utf-8")
    assert dockerfile_text.rstrip().endswith("USER root")


def test_heredoc_body_lines_are_not_dockerfile_instructions():
    text = "FROM ubuntu:24.04\nRUN python3 - <<'PY'\nfrom pathlib import Path\nPY\nUSER root\n"

    assert dockerfile_instructions(text) == ["FROM", "RUN", "USER"]


def test_tar_extraction_does_not_restore_foreign_ownership():
    adapted = terminalhorizon._adapt_dockerfile_text("FROM ubuntu:24.04\nRUN tar -xzf /tmp/archive.tgz -C /tmp\n")

    assert "tar --no-same-owner -xzf /tmp/archive.tgz -C /tmp" in adapted


def test_spark_base_images_are_deferred():
    files = {
        **PACKAGE,
        "task.toml": PACKAGE["task.toml"].replace(f'\ndocker_image = "{IMAGE}"', ""),
        "environment/Dockerfile": "FROM apache/spark:3.5.3\nWORKDIR /app\n",
    }
    row = RawRow(
        "0",
        Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
        {"name": "task_0", "archive": _package_archive(files)},
    )

    rejection = terminalhorizon.convert(row, ConversionContext({}, None))

    assert isinstance(rejection, ImportRejection)
    assert rejection.reason == "harbor_feature"
    assert rejection.detail == "unsupported_base_image:apache/spark:3.5.3"


def test_minio_copy_steps_become_binary_downloads():
    adapted = terminalhorizon._adapt_dockerfile_text(
        "FROM ubuntu:24.04\nCOPY --from=minio/minio:RELEASE.2025-07-23T15-54-02Z /usr/bin/minio /usr/local/bin/minio\n"
    )

    instructions = parse_dockerfile_instructions(adapted)
    assert [instruction.keyword for instruction in instructions] == ["FROM", "RUN"]
    assert "curl" in instructions[1].arguments
    assert "/usr/local/bin/minio" in instructions[1].arguments
