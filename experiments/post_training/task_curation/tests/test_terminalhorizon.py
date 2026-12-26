# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import base64
import io
import tarfile

from finestore.rl.licenses import LicenseCheckVerdict, check_license
from rigging.filesystem.storage_path import StoragePath
from shellbox.machine import NetworkPolicy
from taskcompendium.models import Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow

from experiments.post_training.task_curation.datasets import terminalhorizon
from experiments.post_training.task_curation.datasets.harbor_cohorts import OVERLAY_SCRIPT
from experiments.post_training.task_curation.datasets.terminalhorizon import sources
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


def _context() -> ConversionContext:
    return ConversionContext({}, None)


def _row(files: dict[str, str]) -> RawRow:
    archive = pack_tar(
        {name: (content.encode(), 0o755 if name.endswith(".sh") else 0o644) for name, content in sorted(files.items())}
    )
    return RawRow(
        "0",
        Source(dataset="fixture", revision="1", row="0", importer_revision="1"),
        {"name": "task_0", "archive": archive},
    )


def _package_without_image(dockerfile: str, **extra: str) -> RawRow:
    return _row(
        {
            **PACKAGE,
            "task.toml": PACKAGE["task.toml"].replace(f'\ndocker_image = "{IMAGE}"', ""),
            "environment/Dockerfile": dockerfile,
            **extra,
        }
    )


def _overlay_script(task: TaskSpec) -> str:
    worker = {resource.path: resource for resource in task.resources.worker}
    resource = worker[f"setup_files/{OVERLAY_SCRIPT}"]
    return base64.b64decode(resource.source.content_base64).decode("utf-8")


def test_shard_reader_carries_package_bytes_after_it_is_drained(tmp_path):
    """The sample panel and full expansion convert rows after the shard reader returns."""
    shard = tmp_path / "tasks-00000-of-00001.tar.gz"
    with tarfile.open(shard, mode="w:gz") as archive:
        for task_id in ("task_b", "task_a"):
            for name, content in sorted(PACKAGE.items()):
                payload = content.encode()
                member = tarfile.TarInfo(f"{task_id}/{name}")
                member.size = len(payload)
                member.mode = 0o755 if name.endswith(".sh") else 0o644
                archive.addfile(member, io.BytesIO(payload))
    rows = list(terminalhorizon.read_shard(StoragePath(str(shard)), _context()))
    assert [row["name"] for row in rows] == ["task_b", "task_a"]
    assert all("archive" in row and "directory" not in row for row in rows)

    task = terminalhorizon.convert(
        RawRow("0", Source(dataset="fixture", revision="1", row="0", importer_revision="1"), rows[1]),
        _context(),
    )

    assert isinstance(task, TaskSpec)
    assert task.context.events[0].content == PACKAGE["instruction.md"]
    assert [resource.path for resource in task.resources.verifier] == ["test.sh"]


def test_declared_source_carries_the_card_license_receipt():
    source = sources()[0]
    receipt = source.info.license_receipt

    source.require_license()
    assert receipt is not None
    assert check_license(receipt).verdict is LicenseCheckVerdict.PASS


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

    task = terminalhorizon.convert(_row(files), _context())

    assert isinstance(task, TaskSpec)
    requirements = task.environment_requirements
    assert requirements.docker_image == (
        "python:3.11-slim@sha256:460ebf263e489b10d56154d7e3f4380623a3dbbb28c1c71d49a0a9766864801d"
    )
    assert requirements.docker_build is None
    assert requirements.services == ()
    assert requirements.readiness is None
    assert requirements.execution_user == "root"
    assert requirements.working_directory == "/task"
    assert requirements.environment_variables["MAIN_FLAG"] == "ok"


def test_compose_sidecar_services_are_deferred():
    row = _package_without_image(
        "FROM python:3.11-slim\nWORKDIR /app\n",
        **{
            "environment/docker-compose.yaml": (
                "services:\n" "  main:\n" "    build: .\n" "  db:\n" "    image: postgres:16-bookworm\n"
            )
        },
    )

    rejection = terminalhorizon.convert(row, _context())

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

    task = terminalhorizon.convert(_row(files), _context())

    assert isinstance(task, TaskSpec)
    requirements = task.environment_requirements
    assert requirements.network is NetworkPolicy.ALLOW
    assert requirements.offline_after_setup is True
    assert (requirements.cpus, requirements.memory_mb, requirements.storage_mb) == (4, 8192, 10240)


def test_raw_build_packages_run_as_root_in_the_single_container_shape():
    row = _package_without_image("FROM opensearchproject/opensearch:2.17.1\nUSER opensearch\n")

    task = terminalhorizon.convert(row, _context())

    assert isinstance(task, TaskSpec)
    environment = task.environment_requirements
    assert environment.docker_build is not None
    assert environment.execution_user == "root"
    assert environment.working_directory is None
    dockerfile_resource = next(resource for resource in environment.docker_build.files if resource.path == "Dockerfile")
    dockerfile_text = base64.b64decode(dockerfile_resource.source.content_base64).decode("utf-8")
    assert dockerfile_text.rstrip().endswith("USER root")


def test_tar_extraction_does_not_restore_foreign_ownership():
    row = _package_without_image("FROM python:3.11-slim\nRUN tar -xzf /tmp/archive.tgz -C /tmp\n")

    task = terminalhorizon.convert(row, _context())

    assert isinstance(task, TaskSpec)
    assert "tar --no-same-owner -xzf /tmp/archive.tgz -C /tmp" in _overlay_script(task)


def test_spark_base_images_are_deferred():
    row = _package_without_image("FROM apache/spark:3.5.3\nWORKDIR /app\n")

    rejection = terminalhorizon.convert(row, _context())

    assert isinstance(rejection, ImportRejection)
    assert rejection.reason == "harbor_feature"
    assert rejection.detail == "unsupported_base_image:apache/spark:3.5.3"


def test_minio_copy_steps_become_binary_downloads():
    row = _package_without_image(
        "FROM python:3.11-slim\n"
        "COPY --from=minio/minio:RELEASE.2025-07-23T15-54-02Z /usr/bin/minio /usr/local/bin/minio\n"
    )

    task = terminalhorizon.convert(row, _context())

    assert isinstance(task, TaskSpec)
    script = _overlay_script(task)
    assert "curl -fsSL -o /usr/local/bin/minio" in script
    assert "minio.RELEASE.2025-07-23T15-54-02Z" in script
