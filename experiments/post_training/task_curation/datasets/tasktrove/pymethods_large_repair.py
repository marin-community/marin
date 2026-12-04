# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""PyMethods2Test repair candidates with independently reviewed contracts."""

import hashlib
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from finestore.rl.status_taxonomy import DataRestriction
from taskcompendium.convert.tasks import workspace_task
from taskcompendium.models import TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext, SourceFormat, required_grader_environment
from taskcompendium.pipeline.models import (
    ControlCoverage,
    Controls,
    ImportFailureKind,
    ImportRejection,
    IntendedUse,
    NormalizationChange,
    NormalizedTask,
    RawRow,
    WorkspaceFiles,
)
from taskcompendium.runtime.resources import inline_resource, resource_bytes
from verifyit.spec import PytestSpec

from experiments.post_training.task_curation.datasets.environments import PYTHON_TEST_GRADERS
from experiments.post_training.task_curation.datasets.tasktrove.conversion.archive import (
    archive_requirements,
    unpack_task_binary,
)
from experiments.post_training.task_curation.datasets.tasktrove.python_tests import (
    PYMETHODS_LARGE_CONFIG,
    PYMETHODS_LARGE_DATASET,
)
from experiments.post_training.task_curation.environment import Environment
from experiments.post_training.task_curation.pipeline import CurationRecipe, HfSource, process_rows
from experiments.post_training.task_curation.source import RlDataSource, SourceInfo, SourceOrigin, TaskFormat

REFERENCE_PATH = "solution/solution.py"
SUBMISSION_PATH = "/app/solution.py"
TEST_PATH = "test_contract.py"
GRADER = Environment(
    requirements=PYTHON_TEST_GRADERS,
    dockerfile=Path(__file__).with_name("pymethods_large_grader.Dockerfile"),
)


@dataclass(frozen=True)
class ReviewedContract:
    instruction_sha256: str
    original_text: str
    clarification: str
    tests: str
    reference: str


REVIEWED_CONTRACTS = MappingProxyType(
    {
        "pymethods2test-0724": ReviewedContract(
            instruction_sha256="6b46d7905fcf2f16a7a3b02dd11d4df7556348be8a3862c56d6c1011b857958c",
            original_text=(
                "The function should check if there exists an element in the array such that there are "
                "at least two elements that are lower than it, with the lower elements on both sides of this element."
            ),
            clarification=(
                "The function should check whether some element has at least two strictly lower elements to its left "
                "and at least two strictly lower elements to its right. These elements need not be adjacent. "
                "The chosen peak can be any element in the array."
            ),
            tests="""\
from random import Random

from solution import can_build_recreational_zone


def test_contract():
    cases = [
        ([1, 2, 3, 4, 2, 1, 3], True),
        ([10], False),
        ([10, 20, 15], False),
        ([1, 2, 5, 4], False),
        ([1, 2, 5, 4, 5], False),
        ([0, 0, 0, 0, 0], False),
        ([-10**9, -10**9, 10**9, -10**9, -10**9], True),
        ([10, 0, 0, 3, 0, 0], True),
        (list(range(100_000)), False),
        ([0] * 49_999 + [1] + [0] * 50_000, True),
    ]
    rng = Random(12729)
    for length in range(1, 20):
        for _ in range(24):
            heights = [rng.randint(-5, 5) for _ in range(length)]
            expected = any(
                sum(value < peak for value in heights[:index]) >= 2
                and sum(value < peak for value in heights[index + 1:]) >= 2
                for index, peak in enumerate(heights)
            )
            cases.append((heights, expected))
    for heights, expected in cases:
        assert can_build_recreational_zone(heights, len(heights)) is expected
""",
            reference="""\
def can_build_recreational_zone(arr, n):
    def preceding_second_minimum(values):
        least = second = float("inf")
        for value in values:
            yield second
            if value < least:
                least, second = value, least
            elif value < second:
                second = value

    right = list(preceding_second_minimum(reversed(arr)))
    return any(
        height > max(left_minimum, right_minimum)
        for height, left_minimum, right_minimum in zip(arr, preceding_second_minimum(arr), reversed(right))
    )
""",
        ),
        "pymethods2test-1573": ReviewedContract(
            instruction_sha256="09c062b433ba8971002efecc0b6ff67d49d684bba29202cfc9d89faab3211a4e",
            original_text="starting from `n` down to the current line index (from `n` to `0`).",
            clarification=(
                "starting from `n` and ending at the current line index, which increases from `0` to `n` inclusive. "
                "Concatenate the decimal representations without separators."
            ),
            tests="""\
from solution import generate_pattern


def test_contract():
    assert generate_pattern(-5) == ""
    assert generate_pattern(0) == ""
    assert generate_pattern(1) == "10\\n1"
    assert generate_pattern(3) == "3210\\n321\\n32\\n3"
    for size in (2, 4, 6, 9, 10, 11, 25, 50):
        numbers = [str(number) for number in range(size, -1, -1)]
        expected = "\\n".join("".join(numbers[:length]) for length in range(len(numbers), 0, -1))
        assert generate_pattern(size) == expected
""",
            reference="""\
def generate_pattern(n):
    if n <= 0:
        return ""
    rows = []
    row = ""
    for number in range(n, -1, -1):
        row += str(number)
        rows.append(row)
    return "\\n".join(reversed(rows))
""",
        ),
    }
)


def select_reviewed(row: dict[str, Any], _context: ConversionContext) -> bool:
    return row["path"] in REVIEWED_CONTRACTS


def convert(row: RawRow, context: ConversionContext) -> NormalizedTask | ImportRejection:
    """Bind a reviewed prompt to its replacement tests and private reference."""
    contract = REVIEWED_CONTRACTS.get(row.data["path"])
    prompt = row.data["instruction"]
    if contract is None or hashlib.sha256(prompt.encode()).hexdigest() != contract.instruction_sha256:
        return ImportRejection(
            kind=ImportFailureKind.UNSUPPORTED,
            reason="unreviewed_contract",
            detail="A review of the prompt, replacement tests, and independent reference is required.",
        )
    clarified = prompt.replace(contract.original_text, contract.clarification)
    task = workspace_task(
        row,
        instruction=clarified,
        spec=PytestSpec(
            paths=(f"/tests/{TEST_PATH}",),
            args=("-p", "pytest_jsonreport.plugin", "--tb=short"),
            candidate_modules=("solution",),
            must_pass=(f"../tests/{TEST_PATH}::test_contract",),
        ),
        environment=archive_requirements(row.data),
        grader_environment=required_grader_environment(context),
        output_paths=(SUBMISSION_PATH,),
        verifier=(inline_resource(TEST_PATH, contract.tests.encode()),),
        oracle=(inline_resource(REFERENCE_PATH, contract.reference.encode()),),
        tags=("code", "python", "unit-test", "kata", "language:python"),
    )
    return NormalizedTask(
        task,
        (
            NormalizationChange(
                field="instruction",
                reason="Clarify the public rules exercised by the replacement tests",
                original=prompt,
                replacement=clarified,
            ),
        ),
    )


def reference_submission(task: TaskSpec) -> WorkspaceFiles:
    reference = next(resource for resource in task.resources.oracle if resource.path == REFERENCE_PATH)
    return WorkspaceFiles({SUBMISSION_PATH: resource_bytes(reference)})


def empty_module(_task: TaskSpec) -> WorkspaceFiles:
    return WorkspaceFiles({SUBMISSION_PATH: b""})


def repaired_source() -> RlDataSource[CurationRecipe]:
    return RlDataSource(
        pipeline=process_rows,
        info=SourceInfo(
            data_restriction=DataRestriction.OPEN,
            upstream_dataset=PYMETHODS_LARGE_CONFIG,
            upstream_name=PYMETHODS_LARGE_DATASET,
            variant="repaired-20261202",
            build_path="Task Trove repair",
            origin=SourceOrigin.TASKTROVE,
            family="unit-test-gen",
            tags=("agentic", "multi-turn", "language:python", "repair-release"),
            notes="Reviewed replacements for the two contracts identified in GitHub issue #12729.",
            task_format=TaskFormat.TASKCOMPENDIUM,
        ),
        config=CurationRecipe(
            name="tasktrove-pymethods_large-repaired",
            source=HfSource(
                "FWeindel/validated-tasks",
                "317659ac88c8b706d318020c5fc3813a931fb6ec",
                ("pymethods2test_v1/tasks.parquet",),
                SourceFormat.PARQUET,
                select=select_reviewed,
                decode=unpack_task_binary,
            ),
            convert=convert,
            version="2",
            intended_use=IntendedUse.TRAIN,
            controls=Controls(golden=reference_submission, negative=empty_module, coverage=ControlCoverage.PER_TASK),
            grader=GRADER,
        ),
    )
