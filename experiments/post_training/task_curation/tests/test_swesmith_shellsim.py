# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import subprocess
from pathlib import Path

from taskcompendium.models import TaskSpec
from taskcompendium.runtime.resources import write_resources

from experiments.post_training.task_curation.swesmith_shellsim import (
    Control,
    SmithRow,
    SnapshotInputs,
    control_edits,
    shellsim_task,
)


def test_swesmith_mutation_is_visible_only_until_oracle_restore(tmp_path: Path) -> None:
    repository = tmp_path / "source"
    repository.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repository, check=True)
    module = repository / "calc.py"
    module.write_text("answer = 42\n")
    module.chmod(0o755)
    (repository / "test_calc.py").write_text("from calc import answer\ndef test_answer(): assert answer == 42\n")
    subprocess.run(["git", "add", "."], cwd=repository, check=True)
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "clean"],
        cwd=repository,
        check=True,
    )
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repository, text=True).strip()
    module.write_text("answer = 12\n")
    mutation = subprocess.check_output(["git", "diff"], cwd=repository, text=True)
    subprocess.run(["git", "add", "calc.py"], cwd=repository, check=True)
    module.write_text("answer = 99\n")
    incorrect = tmp_path / "incorrect.patch"
    incorrect.write_bytes(subprocess.check_output(["git", "diff"], cwd=repository))
    row = SmithRow(
        instance_id="calc",
        repo="fixture/calc",
        problem_statement="Fix the answer.",
        patch=mutation,
        FAIL_TO_PASS=("test_calc.py::test_answer",),
        PASS_TO_PASS=(),
    )
    task = shellsim_task(SnapshotInputs(row=row, repository=repository, commit=commit, dataset_revision="a" * 40))
    restored = TaskSpec.model_validate_json(task.model_dump_json())
    workspace = tmp_path / "machine"
    write_resources(restored.resources.worker, workspace)
    assert (workspace / "testbed/calc.py").read_text() == "answer = 12\n"
    assert not (workspace / "testbed/.git").exists()
    controls = control_edits(restored, incorrect)
    # Stage edits separately so the worker file cannot mask a missing mode.
    staging = tmp_path / "edits"
    write_resources(controls.edits[Control.INCORRECT], staging)
    edited = staging / "testbed/calc.py"
    assert edited.read_text() == "answer = 99\n"
    assert edited.stat().st_mode & 0o777 == 0o755
    write_resources(restored.resources.oracle, workspace)
    assert (workspace / "testbed/calc.py").read_text() == "answer = 42\n"
    assert module.read_text() == "answer = 99\n"
