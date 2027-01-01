# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""TaskTrove archive conversion types converter failures and keeps the archive's oracle."""

import base64
import json
import sys
from dataclasses import replace

import pytest
from shellbox.machine import CommandSemantics
from taskcompendium.models import EnvironmentRequirements, Source
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection, NormalizedTask, RawRow
from verifyit.grade import Status
from verifyit.modes import grade_pytest
from verifyit.modes.grade_stdio import grade_stdio_candidate
from verifyit.spec import PytestSpec, StdioSpec

from experiments.post_training.task_curation.datasets.tasktrove.conversion.archive import INSTRUCTION, SOLVE_SH
from experiments.post_training.task_curation.datasets.tasktrove.conversion.code_contests import convert_code_contests
from experiments.post_training.task_curation.datasets.tasktrove.conversion.nl2bash import convert_nl2bash
from experiments.post_training.task_curation.datasets.tasktrove.conversion.python_unit_tests import (
    convert as convert_python,
)
from experiments.post_training.task_curation.datasets.tasktrove.conversion.result import (
    ConvertedTask,
    archive_conversion,
)
from experiments.post_training.task_curation.datasets.tasktrove.conversion.structured_outputs import (
    convert_nemotron_structured_outputs,
)
from experiments.post_training.task_curation.datasets.tasktrove.conversion.taco import convert_taco
from experiments.post_training.task_curation.datasets.tasktrove.nl2bash import convert_nl2bash_task

DOCKERFILE = b"FROM python:3.12-slim\n"
SUM_PROMPT = b"Read two integers and print their sum to stdout in /app/solution.py."
ARCHIVE_ORACLE = b"#!/bin/bash\ncp /solution/solution.py /app/solution.py\n"
SUM_SOLUTION = b"a, b = map(int, input().split())\nprint(a + b)\n"


def archive_data(files: dict[str, bytes]) -> dict:
    """An archive row as ``unpack_task_binary`` decodes it."""
    files = {INSTRUCTION: SUM_PROMPT, "environment/Dockerfile": DOCKERFILE, **files}
    return {
        "instruction": files[INSTRUCTION].decode(),
        "files": {path: base64.b64encode(data).decode() for path, data in files.items()},
    }


def verifier_data(value: dict) -> dict[str, bytes]:
    return {"tests/verifier_data.json": json.dumps(value).encode()}


@pytest.mark.parametrize(
    "convert, files, kind, reason",
    [
        (convert_nl2bash, verifier_data({"expected_output": None}), ImportFailureKind.SOURCE_DEFECT, "null_grader"),
        (convert_nl2bash, {}, ImportFailureKind.CONVERTER_ERROR, "converter_error"),
        (
            convert_nemotron_structured_outputs,
            verifier_data({"schema": {"type": "object"}, "schema_type": "ini"}),
            ImportFailureKind.UNSUPPORTED,
            "unsupported_variant",
        ),
        (
            convert_code_contests,
            {
                INSTRUCTION: b"Read two integers, such as 3 4, and print their sum.",
                "tests/test_data.json": json.dumps({"inputs": ["3 4"], "outputs": ["7"]}).encode(),
            },
            ImportFailureKind.SOURCE_DEFECT,
            "gold_in_instruction",
        ),
    ],
    ids=["missing_expected_output", "missing_verifier_data", "unknown_schema_type", "samples_only"],
)
def test_converter_failures_become_typed_rejections(convert, files, kind, reason):
    rejection = archive_conversion(archive_data(files), convert)
    assert isinstance(rejection, ImportRejection)
    assert (rejection.kind, rejection.reason) == (kind, reason)
    assert rejection.detail


def test_python_archive_rejects_hidden_test_that_fails_to_compile():
    files = {
        "tests/test_solution.py": (
            b"import solution\n\nfrom __future__ import annotations\n\n\n"
            b"def test_add():\n    assert solution.add(2, 3) == 5\n"
        ),
    }
    rejection = archive_conversion(archive_data(files), convert_python)
    assert isinstance(rejection, ImportRejection)
    assert (rejection.kind, rejection.reason) == (ImportFailureKind.UNSUPPORTED, "unsupported_variant")
    assert "not valid Python" in rejection.detail


def test_archive_solution_files_are_the_oracle_when_the_converter_supplies_none():
    files = {
        "tests/test_data.json": json.dumps({"inputs": ["10 20\n"], "outputs": ["30\n"]}).encode(),
        SOLVE_SH: ARCHIVE_ORACLE,
        "solution/solution.py": SUM_SOLUTION,
    }
    converted = archive_conversion(archive_data(files), convert_code_contests)
    assert isinstance(converted, ConvertedTask)
    assert converted.solution_files == {SOLVE_SH: ARCHIVE_ORACLE, "solution/solution.py": SUM_SOLUTION}


def taco_cases(count: int) -> dict[str, bytes]:
    """``count`` hidden sum cases in taco's ``tests/inputs`` / ``tests/outputs`` layout."""
    files = {}
    for n in range(count):
        files[f"tests/inputs/input_{n}.txt"] = f"{n} {10 * n}\n".encode()
        files[f"tests/outputs/output_{n}.txt"] = f"{11 * n}\n".encode()
    return files


def test_converter_oracle_replaces_the_archive_oracle():
    files = {
        **taco_cases(5),
        SOLVE_SH: b"#!/bin/bash\nexit 1\n",
        "solution/solution.py": SUM_SOLUTION,
    }
    converted = archive_conversion(archive_data(files), convert_taco)
    assert isinstance(converted, ConvertedTask)
    assert converted.solution_files[SOLVE_SH] != files[SOLVE_SH]
    assert converted.solution_files["solution/solution.py"] == SUM_SOLUTION


@pytest.mark.parametrize(
    "module, location",
    [
        ("calc", "calc.py"),
        ("arithmetic.calc", "/app/arithmetic/calc.py"),
        ("app.practical", "/app/practical.py"),
        ("calculator", "calculator.py"),
        ("app.calculator", "calculator.py"),
        ("core", "app/core.py"),
        ("app.core", "app/core.py"),
    ],
)
def test_python_archive_missing_public_module_scores_zero_then_implementation_passes(tmp_path, module, location):
    tests = f"from {module} import add\ndef test_add():\n    assert add(2, 3) == 5\n".encode()
    converted = archive_conversion(
        archive_data(
            {INSTRUCTION: f"Implement add(a, b) in {location} under /app.".encode(), "tests/test_solution.py": tests}
        ),
        convert_python,
    )
    assert isinstance(converted, ConvertedTask)
    assert isinstance(converted.spec, PytestSpec)
    workspace = tmp_path / "app"
    workspace.mkdir()
    test = tmp_path / "test_solution.py"
    test.write_bytes(converted.data_files["tests/test_solution.py"])
    spec = replace(converted.spec, paths=(str(test),), python=sys.executable)
    empty = grade_pytest.grade(spec, tmp_path, workspace)
    assert (empty.status, empty.reward) == (Status.SCORED, 0.0)
    implementation = workspace.joinpath(*module.removeprefix("app.").split(".")).with_suffix(".py")
    implementation.parent.mkdir(parents=True, exist_ok=True)
    implementation.write_text("def add(a, b):\n    return a + b\n")
    passing = grade_pytest.grade(spec, tmp_path, workspace)
    assert (passing.status, passing.reward) == (Status.SCORED, 1.0)


def test_python_archive_app_export_failure_scores_zero_then_package_passes(tmp_path):
    converted = archive_conversion(
        archive_data(
            {
                INSTRUCTION: b"Implement create_app in /app/app.py, or re-export it from /app/__init__.py.",
                "tests/test_solution.py": (
                    b"from app import create_app\ndef test_app():\n    assert create_app() == 'ready'\n"
                ),
            }
        ),
        convert_python,
    )
    assert isinstance(converted, ConvertedTask)
    assert isinstance(converted.spec, PytestSpec)
    assert {"app", "app.app"}.issubset(converted.spec.candidate_modules)

    workspace = tmp_path / "app"
    workspace.mkdir()
    test = tmp_path / "test_solution.py"
    test.write_bytes(converted.data_files["tests/test_solution.py"])
    spec = replace(converted.spec, paths=(str(test),), python=sys.executable)
    missing = grade_pytest.grade(spec, tmp_path, workspace)
    assert (missing.status, missing.reward) == (Status.SCORED, 0.0)

    (workspace / "__init__.py").write_text("def create_app():\n    return 'ready'\n")
    passing = grade_pytest.grade(spec, tmp_path, workspace)
    assert (passing.status, passing.reward) == (Status.SCORED, 1.0)

    (workspace / "__init__.py").unlink()
    (workspace / "app.py").write_text("def create_app():\n    return 'ready'\n")
    passing = grade_pytest.grade(spec, tmp_path, workspace)
    assert (passing.status, passing.reward) == (Status.SCORED, 1.0)


def test_python_archive_does_not_infer_unstated_module_names():
    converted = archive_conversion(
        archive_data(
            {
                INSTRUCTION: b"Implement a Calculator in the /app directory.",
                "tests/test_solution.py": (
                    b"from calculator import Calculator\ndef test_add():\n    assert Calculator().add(2, 3) == 5\n"
                ),
            }
        ),
        convert_python,
    )
    assert isinstance(converted, ConvertedTask)
    assert isinstance(converted.spec, PytestSpec)
    assert "calculator" not in converted.spec.candidate_modules
    assert "app.calculator" not in converted.spec.candidate_modules


def test_a_conversion_lowers_the_archive_environment():
    """The task runs in its own archived recipe on a pinned base, not a shared image."""
    data = archive_data(verifier_data({"expected_output": "7\n"}))
    row = RawRow(id="row", source=Source(dataset="d", revision="r", row="row", importer_revision="1"), data=data)
    context = ConversionContext(
        inputs={},
        grader_environment=EnvironmentRequirements(
            command_semantics=CommandSemantics.LINUX_PROCESS, packages_lock="file:///lock"
        ),
    )
    converted = convert_nl2bash_task(row, context)
    assert isinstance(converted, NormalizedTask)
    requirements = converted.task.environment_requirements
    assert requirements.docker_image.startswith("python:3.12-slim@sha256:")
    assert requirements.working_directory == "/"  # the fixture recipe declares no WORKDIR
    # The fixture installs nothing; a recipe's RUN steps become setup commands, covered
    # by the lowering tests in test_environment_fidelity.
    assert requirements.setup_commands == ()


@pytest.mark.parametrize(
    "prompt, count, kind, reason",
    [
        (SUM_PROMPT, 4, ImportFailureKind.SOURCE_DEFECT, "too_few_cases"),
        (
            SUM_PROMPT + b" If there are several answers, print any of them.",
            5,
            ImportFailureKind.UNSUPPORTED,
            "multi_answer",
        ),
        (
            SUM_PROMPT + b"\n\n**Input:**\n```\n1 10\n```\n\n**Output:**\n```\n12\n```\n",
            5,
            ImportFailureKind.SOURCE_DEFECT,
            "sample_mismatch",
        ),
    ],
)
def test_taco_classifies_unsupported_answers_and_defective_cases(prompt, count, kind, reason):
    files = {INSTRUCTION: prompt, **taco_cases(count), "solution/solution.py": SUM_SOLUTION}

    rejection = archive_conversion(archive_data(files), convert_taco)

    assert isinstance(rejection, ImportRejection)
    assert (rejection.kind, rejection.reason) == (kind, reason)


def test_taco_with_five_hidden_cases_and_a_matching_example_converts():
    prompt = SUM_PROMPT + b"\n\n**Input:**\n```\n1 10\n```\n\n**Output:**\n```\n11\n```\n"
    files = {INSTRUCTION: prompt, **taco_cases(5), "solution/solution.py": SUM_SOLUTION}

    assert isinstance(archive_conversion(archive_data(files), convert_taco), ConvertedTask)


@pytest.mark.parametrize(
    "clause,limit",
    [
        ("The result may include a precision error of up to 0.00001.", 1e-5),
        ("The output should be a real number with an error margin of 0.00001 or less.", 1e-5),
        ("The output should be accurate to within an error margin of 0.00001.", 1e-5),
        ("Print decimal fractions with an error less than 0.000001.", 1e-6),
    ],
)
def test_taco_prompt_tolerance_applies_to_samples_and_submissions(clause, limit):
    prompt = f"Print the sum. {clause}\n```\nInput\n0 0\nOutput\n-0.000000\n```"
    files = {INSTRUCTION: prompt.encode(), **taco_cases(5), "solution/solution.py": SUM_SOLUTION}

    task = archive_conversion(archive_data(files), convert_taco)

    assert isinstance(task, ConvertedTask)
    assert isinstance(task.spec, StdioSpec)
    assert grade_stdio_candidate(task.spec, "0.000000", "-0.000000").reward == 1.0
    assert grade_stdio_candidate(task.spec, str(limit / 2), "0").reward == 1.0
    assert grade_stdio_candidate(task.spec, str(limit * 2), "0").reward == 0.0
