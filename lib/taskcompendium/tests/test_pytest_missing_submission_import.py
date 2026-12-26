# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from shellbox.machine import CommandSemantics
from verifyit.grade import Status, grade, invalid_task
from verifyit.spec import PytestSpec

from taskcompendium.convert.tasks import workspace_task
from taskcompendium.grading import grade_result
from taskcompendium.identity import canonical_sha256
from taskcompendium.models import EnvironmentRequirements, Source, TaskSpec, VerifyitGrader, verifyit_spec
from taskcompendium.pipeline.models import RawRow
from taskcompendium.pipeline.pytest_missing_submission_import import (
    ImportFindingKind,
    PytestTaskRepair,
    VerifierEdit,
    apply_repair,
    detect_pytest_missing_submission_import,
    find_missing_declarations,
    propose_repair,
)
from taskcompendium.pipeline.repair_records import RepairFinding
from taskcompendium.runtime.resources import inline_resource, write_resources

IMAGE = "fixture@sha256:" + "a" * 64
ENVIRONMENT = EnvironmentRequirements(command_semantics=CommandSemantics.LINUX_PROCESS, docker_image=IMAGE)
TEST_PATH = "test_calc.py"
CORRECT_TEST = b"from calculator import add\n\ndef test_add():\n    assert add(2, 3) == 5\n"
WRONG_IMPORT_TEST = CORRECT_TEST.replace(b"from calculator", b"from solution")


def make_task(
    tests: bytes, modules: tuple[str, ...] = (), instruction: str = "Implement add in /app/calculator.py."
) -> TaskSpec:
    return workspace_task(
        RawRow("calculator", Source(dataset="fixture/pytest", revision="1", row="0", importer_revision="1"), {}),
        instruction=instruction,
        spec=PytestSpec(paths=(f"../tests/{TEST_PATH}",), python=sys.executable, candidate_modules=modules),
        environment=ENVIRONMENT,
        grader_environment=ENVIRONMENT,
        output_paths=("/app",),
        verifier=(inline_resource(TEST_PATH, tests),),
    )


def pin(task: TaskSpec) -> str:
    return canonical_sha256(task.model_dump(mode="json"))


def replay(task: TaskSpec, root: Path, *, correct: bool):
    workspace = root / "app"
    workspace.mkdir(parents=True)
    tests = root / "tests"
    write_resources(task.resources.verifier, tests)
    if correct:
        (workspace / "calculator.py").write_text("def add(a, b): return a + b\n")
    assert isinstance(task.grader, VerifyitGrader)
    return grade(verifyit_spec(task.grader), tests, workspace)


@pytest.mark.parametrize("edit_test", [False, True], ids=["missing-declaration", "wrong-test-import"])
def test_repair_replays_real_pytest_controls(tmp_path, edit_test):
    original = make_task(WRONG_IMPORT_TEST if edit_test else CORRECT_TEST, ("calculator",) if edit_test else ())
    repair = PytestTaskRepair(
        task_sha256=pin(original),
        candidate_modules=None if edit_test else ("calculator",),
        verifier_edits=(
            (VerifierEdit(TEST_PATH, hashlib.sha256(WRONG_IMPORT_TEST).hexdigest(), CORRECT_TEST),) if edit_test else ()
        ),
    )
    candidate = apply_repair(original, repair)
    before_empty = replay(original, tmp_path / "before-empty", correct=False)
    before_correct = replay(original, tmp_path / "before-correct", correct=True)
    after_empty = replay(candidate, tmp_path / "after-empty", correct=False)
    after_correct = replay(candidate, tmp_path / "after-correct", correct=True)
    assert before_empty.status == Status.INVALID_TASK
    assert find_missing_declarations(original, grade_result(None, before_empty), ("calculator",)) == (
        () if edit_test else ("calculator",)
    )
    if edit_test:
        assert before_correct.status == Status.INVALID_TASK
    else:
        assert (before_correct.status, before_correct.reward) == (Status.SCORED, 1.0)
    assert (after_empty.status, after_empty.reward) == (Status.SCORED, 0.0)
    assert (after_correct.status, after_correct.reward) == (Status.SCORED, 1.0)


def test_declaring_deliverable_does_not_mask_missing_grader_dependency(tmp_path):
    original = make_task(b"import missing_grader_fixture_12449\n" + CORRECT_TEST)
    candidate = apply_repair(original, PytestTaskRepair(pin(original), candidate_modules=("calculator",)))
    result = replay(candidate, tmp_path, correct=True)
    assert result.status == Status.INVALID_TASK


@pytest.mark.parametrize(
    "missing, declared, expected",
    [
        ("calculator, missing_dependency", (), ()),
        ("calculator", ("calculator",), ()),
        ("calculator.math", (), ()),
        ("calculat", (), ()),
        ("calculator", (), ("calculator",)),
    ],
)
def test_find_missing_declarations_is_conservative(missing, declared, expected):
    task = make_task(CORRECT_TEST, declared)
    error = grade_result(
        None, invalid_task(f"pytest tests require modules missing from the grader environment: {missing}")
    )
    assert find_missing_declarations(task, error, ("calculator",)) == expected


@pytest.mark.parametrize(
    "instruction, modules, missing, verifier, kind, additions",
    [
        (
            "Create a lightweight Python package at /app/decimaltools with an API module.",
            ("app.decimaltools",),
            "decimaltools",
            b"from decimaltools.api import value",
            ImportFindingKind.MISSING_DECLARATION,
            ("decimaltools",),
        ),
        (
            "Implement an API in /app/parcel.\n\n- parcel/__init__.py\n- parcel/api.py",
            ("app.parcel",),
            "parcel",
            b"from parcel.api import value",
            ImportFindingKind.MISSING_DECLARATION,
            ("parcel",),
        ),
        (
            "Package layout (placed under /app/)\n- beams/ (package directory)\n  - __init__.py\n  - structure.py",
            ("app.structure", "structure"),
            "beams",
            b"from beams.structure import Beam",
            ImportFindingKind.MISSING_DECLARATION,
            ("beams",),
        ),
        (
            "Package layout (placed under /app/)\n- beams/\n  - __init__.py\n  - structure.py",
            ("app.structure", "structure"),
            "beams",
            b"import numpy",
            ImportFindingKind.UNATTRIBUTED,
            (),
        ),
        (
            "Provided package layout under /app/\n- beams/\n  - __init__.py\n  - structure.py",
            ("app.structure", "structure"),
            "beams",
            b"from beams.structure import Beam",
            ImportFindingKind.UNATTRIBUTED,
            (),
        ),
        (
            "Create a single file at /app/calculator.py.",
            ("app.calculator", "calculator"),
            "solution",
            WRONG_IMPORT_TEST,
            ImportFindingKind.TEST_IMPORT_MISMATCH,
            (),
        ),
        (
            "Create a single file at /app/calculator.py.",
            ("app.calculator", "calculator"),
            "solution",
            b'import importlib\nmodule = importlib.import_module("solution")',
            ImportFindingKind.TEST_IMPORT_MISMATCH,
            (),
        ),
        (
            "Deliverable\n- A single Python file at /app/calculator.py with the implementation.",
            ("app.calculator", "calculator"),
            "solution",
            WRONG_IMPORT_TEST,
            ImportFindingKind.TEST_IMPORT_MISMATCH,
            (),
        ),
        (
            "Create a single file at /app/calculator.py and a compatibility entry point in solution.py.",
            ("app.calculator", "calculator"),
            "solution",
            WRONG_IMPORT_TEST,
            ImportFindingKind.UNATTRIBUTED,
            (),
        ),
        (
            "Use the provided package at /app/toolkit.",
            ("app.toolkit",),
            "toolkit",
            b"from toolkit import helper",
            ImportFindingKind.UNATTRIBUTED,
            (),
        ),
        (
            "Create a single file at /app/calculator.py. You may rely on numpy being available.",
            ("app.calculator", "calculator"),
            "numpy",
            b"import numpy",
            ImportFindingKind.UNATTRIBUTED,
            (),
        ),
    ],
)
def test_detect_pytest_missing_submission_import(instruction, modules, missing, verifier, kind, additions):
    task = make_task(verifier, modules, instruction)
    error = grade_result(
        None, invalid_task(f"pytest tests require modules missing from the grader environment: {missing}")
    )
    finding = detect_pytest_missing_submission_import(task, error)
    assert finding is not None
    assert (finding.kind, finding.add_candidate_modules) == (kind, additions)


def test_import_repair_declares_prompt_module_when_only_app_alias_was_declared(tmp_path):
    original = make_task(WRONG_IMPORT_TEST, ("app.calculator",), "Create a Python file at /app/calculator.py.")
    before_empty = replay(original, tmp_path / "before-empty", correct=False)
    assert before_empty.status == Status.INVALID_TASK
    finding = detect_pytest_missing_submission_import(original, grade_result(None, before_empty))
    assert finding is not None and finding.kind == ImportFindingKind.TEST_IMPORT_MISMATCH

    candidate = apply_repair(original, propose_repair(original, finding, "calculator"))
    after_empty = replay(candidate, tmp_path / "after-empty", correct=False)
    after_correct = replay(candidate, tmp_path / "after-correct", correct=True)
    assert (after_empty.status, after_empty.reward) == (Status.SCORED, 0.0)
    assert (after_correct.status, after_correct.reward) == (Status.SCORED, 1.0)


def test_proposed_import_repair_preserves_other_symbols_and_comments():
    original = make_task(
        b"# keep the word solution in comments\nimport solution\nfrom pkg import solution\n"
        b"import solution as alias\nimport importlib\nother = importlib.import_module('solution')\n"
        b"from solution import add\n",
        ("app.calculator", "calculator"),
        "Create a Python module at /app/calculator.py.",
    )
    error = grade_result(
        None, invalid_task("pytest tests require modules missing from the grader environment: solution")
    )
    finding = detect_pytest_missing_submission_import(original, error)
    assert finding is not None
    repair = propose_repair(original, finding, "calculator")
    assert repair.verifier_edits[0].replacement == (
        b"# keep the word solution in comments\nimport calculator as solution\nfrom pkg import solution\n"
        b"import calculator as alias\nimport importlib\nother = importlib.import_module('calculator')\n"
        b"from calculator import add\n"
    )
    with pytest.raises(ValueError, match="reviewed replacement"):
        propose_repair(original, finding, "unrelated.module")
    changed = make_task(CORRECT_TEST, ("app.calculator", "calculator"), "Create a Python module at /app/calculator.py.")
    with pytest.raises(ValueError, match="does not match the current input"):
        propose_repair(changed, finding, "calculator")


def test_repair_cli_plans_without_a_deployment(tmp_path):
    task = make_task(CORRECT_TEST, ("app.calculator",), "Create a Python file at /app/calculator.py.")
    source = tmp_path / "source.parquet"
    pq.write_table(pa.Table.from_pylist([{"task_spec": task.model_dump_json()}]), source)
    cases = tmp_path / "cases.jsonl"
    cases.write_text(
        json.dumps(
            {
                "task_id": task.id,
                "status": "invalid_task",
                "error": "pytest tests require modules missing from the grader environment: calculator",
            }
        )
        + "\n"
    )
    out = tmp_path / "out"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "taskcompendium.pipeline.pytest_missing_submission_import_job",
            "--source",
            str(source),
            "--source-sha256",
            hashlib.sha256(source.read_bytes()).hexdigest(),
            "--cases",
            str(cases),
            "--output",
            str(out),
        ],
        check=True,
        timeout=30,
    )
    result = json.loads((out / "repair-audit.jsonl").read_text())
    finding = RepairFinding.model_validate(result["finding"])
    assert (result["status"], finding.defect) == ("planned", "missing_declaration")
    assert result["candidate_sha256"] != finding.input_sha256
    assert "receipt" not in result
    assert pq.read_table(out / "verified-tasks.parquet").num_rows == 0


def test_stale_task_and_stale_verifier_are_not_repaired():
    original = make_task(WRONG_IMPORT_TEST)
    with pytest.raises(ValueError, match="Repair input changed"):
        apply_repair(original, PytestTaskRepair("0" * 64, candidate_modules=("calculator",)))
    with pytest.raises(ValueError, match="Verifier file changed"):
        apply_repair(
            original, PytestTaskRepair(pin(original), verifier_edits=(VerifierEdit(TEST_PATH, "0" * 64, CORRECT_TEST),))
        )
