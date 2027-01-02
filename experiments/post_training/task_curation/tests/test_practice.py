# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""RenaissanceLabsEU/practice train-split Harbor declaration."""

from collections.abc import Mapping

from finestore.rl.licenses import LicenseCheckVerdict, LicenseClass, check_license
from taskcompendium.models import RewardFileFormat
from taskcompendium.pipeline.models import IntendedUse

from experiments.post_training.task_curation.datasets import harbor_cohorts, practice
from experiments.post_training.task_curation.environment_fidelity import SETUP_ROOT
from experiments.post_training.task_curation.tests.conversion import converted_task
from experiments.post_training.task_curation.tests.task_tar_fixtures import pack_tar

DIGEST = "sha256:" + "a" * 64

PRACTICE_PACKAGE = {
    "instruction.md": "Write answer.json for the sentence sets.\n",
    "task.toml": (
        'version = "1.0"\n\n[metadata]\ncategory = "argument-check"\ndifficulty = "easy"\n'
        'split = "train"\n\n[verifier]\ntimeout_sec = 120.0\n\n[agent]\ntimeout_sec = 900.0\n\n'
        "[environment]\ncpus = 1\nmemory_mb = 1024\nstorage_mb = 2048\nallow_internet = false\n"
    ),
    "environment/Dockerfile": "FROM python:3.12-slim\nWORKDIR /app\nCOPY workdir/ /app/\n",
    "environment/workdir/sentence_sets.json": '{"sets": {}}\n',
    "tests/test.sh": "#!/bin/bash\nmkdir -p /logs/verifier\n",
    "tests/verify.py": "print('ok')\n",
    "tests/checks.json": "{}\n",
    "solution/solve.sh": "#!/bin/bash\ncd /app\npython3 /solution/oracle.py\n",
}


def package_row(files: Mapping[str, str], name: str = "argument-check-consistency-d1-t0000") -> dict:
    return {
        "name": name,
        "archive": pack_tar(
            {path: (content.encode(), 0o755 if path.endswith(".sh") else 0o644) for path, content in files.items()}
        ),
    }


def test_practice_declares_only_the_train_split_at_the_pinned_nested_harbor_tree():
    (source,) = practice.sources()
    assert source.info.id == "RenaissanceLabsEU:practice/train"
    assert source.declaration.type == "RLVR"
    assert source.config.intended_use is IntendedUse.TRAIN
    assert source.info.task_format.value == "harbor"
    assert source.declaration.dataset_id == "RenaissanceLabsEU/practice"
    assert source.declaration.dataset_revision == "cbbfd5148c6a87084b39a845e63004b528509057"
    staged = source.config.source
    assert staged.repo == "RenaissanceLabsEU/practice"
    assert staged.root == "tasks"
    assert staged.recursive is True
    assert staged.split == "train"
    assert source.config.web_hosts == harbor_cohorts.REGISTRY_HOSTS
    assert source.info.daytona_snapshot_count == 1


def test_practice_license_passes_the_permissive_gate():
    (source,) = practice.sources()
    source.require_license()
    receipt = source.info.license_receipt
    assert receipt is not None
    assert receipt.classification is LicenseClass.PERMISSIVE
    assert check_license(receipt).verdict is LicenseCheckVerdict.PASS
    assert receipt.evidence[0].license_ids == ["mit"]


def test_practice_lowers_its_offline_python_slim_package_onto_a_shared_base(monkeypatch):
    monkeypatch.setattr(harbor_cohorts, "image_digest", lambda reference: DIGEST)
    (source,) = practice.sources()
    task = converted_task(source.config, package_row(PRACTICE_PACKAGE))
    assert task.context.events[0].content == PRACTICE_PACKAGE["instruction.md"]
    assert "rlvr" in task.tags and "non-coding" in task.tags
    assert task.labels["source_id"] == "RenaissanceLabsEU:practice/train"
    assert task.labels["split"] == "train"
    requirements = task.environment_requirements
    assert requirements.docker_build is None
    assert requirements.docker_image == f"python:3.12-slim@{DIGEST}"
    assert requirements.setup_commands[0] == f"sh {SETUP_ROOT}/{harbor_cohorts.OVERLAY_SCRIPT}"
    reward_files = task.grader.reward.files
    assert [file.path for file in reward_files] == ["/logs/verifier/reward.json", "/logs/verifier/reward.txt"]
    assert [file.format for file in reward_files] == [RewardFileFormat.JSON, RewardFileFormat.NUMBER]
