# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""FineEnvs HF_ML_Tasksmith declaration and separate-verifier overlay lowering."""

import io
import tarfile
from collections.abc import Mapping

from finestore.rl.licenses import LicenseCheckRule, LicenseCheckVerdict, check_license
from shellbox.machine import NetworkPolicy
from taskcompendium.models import GraderMachine, Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow

from experiments.post_training.task_curation.datasets import fineenvs_tasksmith, harbor_cohorts

DIGEST = "sha256:" + "a" * 64
SOURCE = Source(dataset="fixture", revision="1", row="package", importer_revision="1")
PACKAGE = {
    "instruction.md": "Fix the failing fixture test.\n",
    "task.toml": (
        'version = "1.0"\n\n'
        '[verifier]\ntimeout_sec = 60.0\n\n'
        '[verifier.environment]\ncpus = 1\nmemory_mb = 2048\nnetwork_mode = "no-network"\n\n'
        '[agent]\ntimeout_sec = 30.0\n\n'
        '[environment]\nworkdir = "/workspace"\ncpus = 1\nmemory_mb = 2048\nnetwork_mode = "no-network"\n'
    ),
    "environment/Dockerfile": "FROM ubuntu:24.04\nWORKDIR /workspace\nRUN echo agent\n",
    "tests/Dockerfile": "FROM ubuntu:24.04\nWORKDIR /workspace\nRUN pip install fixture\n",
    "tests/test.sh": "#!/bin/bash\necho 1 > /logs/verifier/reward.txt\n",
}


def _row(files: Mapping[str, str], *, name: str = "fixture-task") -> RawRow:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as package:
        for path, content in sorted(files.items()):
            member = tarfile.TarInfo(path)
            member.size = len(content.encode())
            member.mode = 0o755 if path.endswith(".sh") else 0o644
            package.addfile(member, io.BytesIO(content.encode()))
    return RawRow(name, SOURCE, {"name": name, "archive": buffer.getvalue()})


def test_the_tasksmith_mixed_card_is_repaired_per_item_by_recorded_decision():
    source = fineenvs_tasksmith.sources()[0]
    receipt = source.info.license_receipt

    assert receipt is not None
    assert "other" in receipt.license_ids and "apache-2.0" in receipt.license_ids
    assert any(decision.kind.value == "exception" and decision.approved for decision in receipt.decisions)
    check = check_license(receipt)
    assert check.verdict is LicenseCheckVerdict.ESCALATE
    assert check.rule_id is LicenseCheckRule.CUSTOM
    source.require_license()


def test_a_separate_verifier_dockerfile_is_lowered_onto_its_base_and_overlay(monkeypatch):
    monkeypatch.setattr(harbor_cohorts, "image_digest", lambda reference: DIGEST)

    task = fineenvs_tasksmith.sources()[0].config.convert(_row(PACKAGE), ConversionContext({}, None))
    assert not isinstance(task, ImportRejection), task

    agent = task.environment_requirements
    assert agent.docker_image == f"ubuntu:24.04@{DIGEST}"
    assert agent.docker_build is None
    assert agent.setup_commands[0].startswith("sh /setup_files/harbor-environment-setup.sh")
    assert agent.network is NetworkPolicy.DENY

    assert isinstance(task.grader.placement, GraderMachine)
    grader = task.grader.placement.environment
    assert grader.docker_image == f"ubuntu:24.04@{DIGEST}"
    assert grader.docker_build is None
    assert grader.setup_commands[0].startswith("sh /setup_files/harbor-verifier-setup.sh")
    assert grader.network is NetworkPolicy.ALLOW and grader.offline_after_setup
    assert (grader.cpus, grader.memory_mb, grader.storage_mb) == (
        harbor_cohorts.NORMALIZED_CPUS,
        harbor_cohorts.NORMALIZED_MEMORY_MB,
        harbor_cohorts.NORMALIZED_STORAGE_MB,
    )
    worker_paths = {resource.path for resource in task.resources.worker}
    assert f"setup_files/{fineenvs_tasksmith.VERIFIER_OVERLAY_ARCHIVE}" in worker_paths
    assert f"setup_files/{fineenvs_tasksmith.VERIFIER_OVERLAY_SCRIPT}" in worker_paths
