# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Nemotron-Terminal-Synthetic-Tasks mixed tarball reader and declaration."""

from pathlib import Path

from finestore.rl.licenses import LicenseCheckVerdict, LicenseClass, check_license
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.datasets import harbor_cohorts, nemotron_terminal
from experiments.post_training.task_curation.tests.conversion import converted_task
from experiments.post_training.task_curation.tests.task_tar_fixtures import pack_tar

DIGEST = "sha256:" + "a" * 64

TASK_TOML = (
    'version = "1.0"\n\n[metadata]\ntags = ["datagen-flash", "data_science"]\n\n'
    "[verifier]\ntimeout_sec = 900.0\n\n[agent]\ntimeout_sec = 900.0\n\n"
    "[environment]\nbuild_timeout_sec = 600.0\ncpus = 1\n"
    'docker_image = "gitlab-master.nvidia.com:5005/renjiep/datagen-flash-images/hb__data:latest"\n'
    'memory = "2G"\n'
)
DOCKERFILE = "FROM ubuntu:24.04\nWORKDIR /app\nRUN echo built > /app/ready.txt\n"
TESTS = (
    "#!/bin/bash\nset -e\n"
    "pip install --break-system-packages --quiet pytest pytest-json-ctrf\n"
    "if [ -f /tests/test_requirements.txt ]; then\n"
    '  pip install --break-system-packages "$package" || echo "Warning"\n'
    "fi\n"
    "echo 0 > /logs/verifier/reward.txt\n"
)


def nested_tar(path: Path) -> Path:
    path.write_bytes(
        pack_tar(
            {
                "mixed/data_science/data_science_task_0001/instruction.md": b"Analyze sales.\n",
                "mixed/data_science/data_science_task_0001/task.toml": TASK_TOML.encode(),
                "mixed/data_science/data_science_task_0001/environment/Dockerfile": DOCKERFILE.encode(),
                "mixed/data_science/data_science_task_0001/tests/test.sh": (TESTS.encode(), 0o755),
                "mixed/data_science/data_science_task_0001/tests/test_requirements.txt": b"pandas\n# note\n",
                "root/security/security_task_0002/instruction.md": b"Audit the webapp.\n",
                "root/security/security_task_0002/task.toml": TASK_TOML.encode(),
                "root/security/security_task_0002/environment/Dockerfile": DOCKERFILE.encode(),
                "root/security/security_task_0002/tests/test.sh": (TESTS.encode(), 0o755),
            }
        )
    )
    return path


def test_the_declaration_pins_the_mixed_tarballs_and_passes_the_license_gate():
    source = nemotron_terminal.sources()[0]
    assert source.info.id == "Nvidia:Nemotron-Terminal-Synthetic-Tasks/mixed"
    assert source.info.subset == "mixed"
    assert source.config.intended_use is IntendedUse.TRAIN
    assert source.declaration.type == "RLVR"
    assert source.config.source.repo == nemotron_terminal.REPO
    assert source.config.source.revision == nemotron_terminal.REVISION
    assert source.config.source.files == nemotron_terminal.FILES
    source.require_license()
    receipt = source.info.license_receipt
    assert receipt is not None
    assert receipt.classification is LicenseClass.PERMISSIVE
    assert check_license(receipt).verdict is LicenseCheckVerdict.PASS


def test_nested_tar_reader_yields_one_package_row_per_task(tmp_path, monkeypatch):
    monkeypatch.setattr(harbor_cohorts, "image_digest", lambda reference: DIGEST)
    archive = nested_tar(tmp_path / "mixed.tar.gz")
    rows = list(nemotron_terminal.nested_tar_package_rows(archive, ConversionContext({}, None)))
    assert sorted(row["name"] for row in rows) == ["data_science_task_0001", "security_task_0002"]
    source = nemotron_terminal.sources()[0]
    task = converted_task(source.config, rows[0])
    assert task.context.events[0].content == "Analyze sales.\n"
    assert task.environment_requirements.docker_build is None
    assert task.environment_requirements.docker_image == f"ubuntu:24.04@{DIGEST}"


def test_prepare_drops_the_private_registry_image_and_moves_test_deps_into_setup(tmp_path):
    directory = tmp_path / "task"
    (directory / "environment").mkdir(parents=True)
    (directory / "tests").mkdir()
    (directory / "task.toml").write_text(TASK_TOML)
    (directory / "environment" / "Dockerfile").write_text(DOCKERFILE)
    (directory / "tests" / "test.sh").write_text(TESTS)
    (directory / "tests" / "test_requirements.txt").write_text("pandas\n# comment\n")
    nemotron_terminal.prepare_nemotron_terminal(directory)
    assert "docker_image" not in (directory / "task.toml").read_text()
    assert 'version = "1.0"' in (directory / "task.toml").read_text()
    dockerfile = (directory / "environment" / "Dockerfile").read_text()
    assert "python3 -m pip install --break-system-packages --quiet pytest pytest-json-ctrf pandas || true" in dockerfile
    test_script = (directory / "tests" / "test.sh").read_text()
    assert "set -e\n" not in test_script
    assert "pip install --break-system-packages" not in test_script
