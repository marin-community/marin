# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from datetime import date

import pyarrow.parquet as pq
import pytest
from rigging.filesystem.storage_path import StoragePath
from rolloutengine.models import TASK_ROLLOUT_COLUMN, TaskRolloutSpec
from shellbox.machine import NetworkPolicy
from taskcompendium.models import AgentMachine, ConversationInput, ScriptGrader, TextMessage

from experiments.post_training import task_sets
from experiments.post_training.rl_checkpoint_eval import (
    CHECKPOINT_TASKS_FILENAME,
    checkpoint_cohorts,
    checkpoint_tasks,
    write_checkpoint_tasks,
)
from experiments.post_training.task_curation.harbor_packages import write_package_archives
from experiments.post_training.task_sets import TASK_SETS_DIRECTORY, read_lock
from experiments.post_training.task_sets.lock import lock_problems, lock_task_set

IMAGE = "fixture/checkpoint:1"
DIGEST = "sha256:" + "1" * 64


def test_checkpoint_task_artifact_preserves_cohort_and_caps_package_verifier_deadlines(tmp_path):
    cohort = next(cohort for cohort in checkpoint_cohorts() if cohort.name == "openthoughts_tblite")
    downloaded = tmp_path / "downloaded"
    version = read_lock(cohort.name).version
    assert version == "2026.11.23.1"
    assert checkpoint_tasks(cohort).version == version
    output = tmp_path / "output" / version
    packages = []
    for index, package in enumerate(cohort.packages):
        directory = tmp_path / package
        packages.append(directory)
        (directory / "tests").mkdir(parents=True)
        timeout = 180 if index % 2 else 4000
        (directory / "task.toml").write_text(
            f"[verifier]\ntimeout_sec = {timeout}\n"
            f'[environment]\ndocker_image = "{IMAGE}"\ncpus = 2\nallow_internet = false\n'
        )
        (directory / "instruction.md").write_text(f"Solve {package}.")
        (directory / "tests" / "test.sh").write_text("echo 1 > /logs/verifier/reward.txt\n")
    write_package_archives(packages, StoragePath(str(downloaded)))
    write_checkpoint_tasks(cohort=cohort, image_digests={IMAGE: DIGEST}, downloaded=str(downloaded), output=str(output))

    rows = pq.read_table(output / CHECKPOINT_TASKS_FILENAME).to_pylist()
    specs = [TaskRolloutSpec.model_validate_json(row[TASK_ROLLOUT_COLUMN]) for row in rows]
    assert [spec.task.id for spec in specs] == [f"openthoughts_tblite/{package}" for package in cohort.packages]
    assert [spec.limits.verifier_timeout for spec in specs] == [3600, 180] * 15
    for spec, package in zip(specs, cohort.packages, strict=True):
        assert spec.task.source.importer_revision == version
        assert spec.task.context == ConversationInput(events=(TextMessage(role="user", content=f"Solve {package}."),))
        assert isinstance(spec.task.grader, ScriptGrader)
        assert isinstance(spec.task.grader.placement, AgentMachine)
        assert not spec.task.resources.worker
        assert len(spec.task.resources.verifier) == 1
        assert spec.task.environment_requirements.docker_image == f"{IMAGE}@{DIGEST}"
        assert spec.task_machine is not None and spec.task_machine.network == NetworkPolicy.DENY

    (downloaded / "tasks" / f"{cohort.packages[-1]}.tar.gz").unlink()
    incomplete = tmp_path / "incomplete"
    with pytest.raises(FileNotFoundError):
        write_checkpoint_tasks(
            cohort=cohort, image_digests={IMAGE: DIGEST}, downloaded=str(downloaded), output=str(incomplete)
        )
    assert not (incomplete / CHECKPOINT_TASKS_FILENAME).exists()


def test_checkpoint_packages_require_a_new_lock_after_edit(tmp_path, monkeypatch):
    name = "bfcl_parity"
    for source in TASK_SETS_DIRECTORY.glob("*.json"):
        (tmp_path / source.name).write_bytes(source.read_bytes())
    monkeypatch.setattr(task_sets, "TASK_SETS_DIRECTORY", tmp_path)
    assert lock_problems(tmp_path) == []
    original = read_lock(name, directory=tmp_path)
    lock_path = tmp_path / f"{name}.lock.json"
    build = {"sources": {}, "held_out": {}, "skip_lists": [], "rows": {"train": 0, "skipped": 0}}
    lock_path.write_text(json.dumps({**original.model_dump(mode="json"), "build": build}))
    assert lock_problems(tmp_path) == [f"{name} cohort lock contains a selection build"]
    lock_path.write_text(original.model_dump_json())
    missing_artifacts = tmp_path / "artifacts"
    assert (
        lock_task_set(name, (), directory=tmp_path, artifact_root=str(missing_artifacts), day=date(2026, 12, 8))
        == original
    )
    path = tmp_path / f"{name}.json"
    definition = json.loads(path.read_text())
    definition["packages"][0] = "replacement-package"
    path.write_text(json.dumps(definition))
    assert any("definition hash differs" in problem for problem in lock_problems(tmp_path))
    cohort = next(item for item in checkpoint_cohorts() if item.name == name)
    assert cohort.packages[0] == "replacement-package"
    with pytest.raises(ValueError, match="cohort definition differs from its lock"):
        checkpoint_tasks(cohort)
    lock = lock_task_set(name, (), directory=tmp_path, artifact_root=str(missing_artifacts), day=date(2026, 12, 8))
    assert lock.version != original.version
    updated = next(item for item in checkpoint_cohorts() if item.name == name)
    assert updated.packages[0] == "replacement-package"
    assert checkpoint_tasks(updated).version == lock.version
    assert lock_problems(tmp_path) == []
    assert not missing_artifacts.exists()
