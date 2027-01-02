# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import io
import tarfile
import tomllib

from taskcompendium.models import Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow

from experiments.post_training.task_curation.datasets import ultracyber
from experiments.post_training.task_curation.pipeline import download_hosts

IMAGE = "docker.io/library/python@sha256:" + "a" * 64
PACKAGE = {
    "instruction.md": "Repair the fixture.\n",
    "task.toml": (
        f"""schema_version = "1.4"

[environment]
docker_image = "{IMAGE}"
workdir = "/workspace"
cpus = 2
memory_mb = 4096
network_mode = "allowlist"
network_allow = ["127.0.0.1"]
allowed_hosts = ["127.0.0.1"]

[environment.healthcheck]
command = "bash -c 'echo ready'"
timeout_sec = 1200.0
retries = 0
interval_sec = 5.0

[verifier]
timeout_sec = 600.0
environment_mode = "separate"

[agent]
timeout_sec = 3600.0
"""
    ),
    "tests/test.sh": "#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n",
    "solution/solve.sh": "#!/bin/sh\necho solved\n",
}
ROW_SOURCE = Source(dataset="harness-hub/UltraCyber", revision="rev", row="0", importer_revision="1")


def _archive(task_id: str) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, content in sorted(PACKAGE.items()):
            payload = content.encode()
            member = tarfile.TarInfo(f"{task_id}/{name}")
            member.size = len(payload)
            member.mode = 0o755 if name.endswith(".sh") else 0o644
            archive.addfile(member, io.BytesIO(payload))
    return buffer.getvalue()


def test_convert_lowers_a_shipped_package_with_its_healthcheck_setup_and_copied_verifier(tmp_path, monkeypatch):
    archive = tmp_path / "task.tar.gz"
    archive.write_bytes(_archive("task_a"))
    monkeypatch.setattr(ultracyber, "shipped_archive_ids", lambda: frozenset({"task_a"}))
    monkeypatch.setattr(ultracyber, "_archive_path", lambda task_id: archive)

    row = RawRow(id="0", source=ROW_SOURCE, data={"task_id": "task_a"})
    task = ultracyber.convert(row, ConversionContext({}, None))

    assert isinstance(task, TaskSpec)
    assert task.id == "task_a"
    requirements = task.environment_requirements
    assert requirements.docker_image == IMAGE
    assert requirements.network.value == "deny"
    assert requirements.setup_commands[-1] == "bash -c 'echo ready'"
    assert task.grader.placement.environment.docker_image == IMAGE


def test_normalization_migrates_package_schema_fields(tmp_path):
    package = tmp_path / "pkg"
    (package / "environment").mkdir(parents=True)
    config = tomllib.loads(PACKAGE["task.toml"])
    (package / "task.toml").write_text(PACKAGE["task.toml"], encoding="utf-8")

    timeout = ultracyber._normalize_package(package)

    migrated = tomllib.loads((package / "task.toml").read_text(encoding="utf-8"))
    assert timeout == 1200.0
    assert migrated["environment"]["network_mode"] == "no-network"
    assert "healthcheck" not in migrated["environment"]
    assert migrated["environment"]["setup"]["command"] == config["environment"]["healthcheck"]["command"]
    assert migrated["verifier"]["environment"]["docker_image"] == IMAGE
    assert migrated["verifier"]["environment"]["workdir"] == "/workspace"


def test_metadata_rows_without_a_shipped_archive_are_rejected(monkeypatch):
    monkeypatch.setattr(ultracyber, "shipped_archive_ids", lambda: frozenset({"task_a"}))
    row = RawRow(
        id="0",
        source=ROW_SOURCE,
        data={"task_id": "missing_task", "bundle_path": "runs/calibration/bundles/missing_task"},
    )

    rejection = ultracyber.convert(row, ConversionContext({}, None))

    assert isinstance(rejection, ImportRejection)
    assert rejection.reason == "missing_bundle_archive"


def test_conversion_job_reaches_the_registries_its_packages_build_from():
    (source,) = ultracyber.sources()
    hosts = download_hosts(source.config)
    assert {"auth.docker.io", "registry-1.docker.io", "ghcr.io"} <= set(hosts)
