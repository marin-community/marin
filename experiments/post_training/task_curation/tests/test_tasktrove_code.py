# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""TaskTrove executable, structured-output and repository sources turn archives into graded tasks."""

import json
import os
import subprocess
import tomllib
from dataclasses import replace
from pathlib import Path
from typing import cast

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from taskcompendium.models import StatedFormat, TaskSpec, VerifyitGrader, verifyit_spec
from taskcompendium.pipeline.answer_contract import answer_contract_check
from taskcompendium.pipeline.models import CheckStatus, ImportFailureKind, ImportRejection, NormalizedTask
from taskcompendium.runtime.resources import resource_bytes
from verifyit.grade import Status, grade
from verifyit.modes.grade_json_schema import grade_json_schema_candidate
from verifyit.spec import ScriptSpec, StdioSpec

from experiments.post_training.task_curation.datasets.environments import VERIFYIT_PACKAGE
from experiments.post_training.task_curation.datasets.tasktrove import (
    code,
    nl2bash,
    python_tests,
    structured_outputs,
)
from experiments.post_training.task_curation.datasets.tasktrove.code import CHAT_PROTOCOL_BLOCK
from experiments.post_training.task_curation.datasets.tasktrove.conversion.archive import (
    SOLVE_SH,
    TEST_SH,
    archive_files,
    unpack_task_binary,
)
from experiments.post_training.task_curation.datasets.tasktrove.conversion.executable import solve_script
from experiments.post_training.task_curation.datasets.tasktrove.conversion.nl2bash import OUTPUT_PATH
from experiments.post_training.task_curation.datasets.tasktrove.conversion.schema_text import repr_schemas
from experiments.post_training.task_curation.datasets.tasktrove.conversion.stdio_cases import multi_answer_rejection
from experiments.post_training.task_curation.datasets.tasktrove.structured_outputs_release import release_cohort
from experiments.post_training.task_curation.images.build import BASE_IMAGE
from experiments.post_training.task_curation.pipeline import CurationRecipe
from experiments.post_training.task_curation.tasktrove.harbor_export import (
    UnsupportedHarborTask,
    harbor_payload,
    harbor_record,
)
from experiments.post_training.task_curation.tests.conversion import (
    convert_row,
    converted_task,
    fixture_context,
    tasktrove_row,
)

pytest_plugins = ("lib.verifyit.tests.test_judge",)

RECIPES = {
    source.name: cast(CurationRecipe, source.config)
    for module in (code, python_tests, nl2bash, structured_outputs)
    for source in module.sources()
}

CODENET = (Path(__file__).parent / "fixtures/codenet.tar.gz").read_bytes()
"""A pinned codeforces-layout archive: three cases, a ``solve.sh`` oracle and the source's runner."""

DOCKERFILE = b"FROM python:3.12-slim\nWORKDIR /app\n"
SUM_PROMPT = "Read two integers from stdin and print their sum. Write your program to `/app/solution.py`."
SUM_SOLUTION = b"a, b = map(int, input().split())\nprint(a + b)\n"
SUM_CASES = {"inputs": ["3 4\n", "-5 3\n"], "outputs": ["7\n", "-2\n"]}
# taco rejects tasks with fewer than five hidden cases.
TACO_SUM_CASES = {
    "inputs": ["3 4\n", "-5 3\n", "0 0\n", "10 20\n", "7 -7\n"],
    "outputs": ["7\n", "-2\n", "0\n", "30\n", "0\n"],
}
NAME_SCHEMA = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
SEED_SCRIPT = b"mkdir -p /workspace && printf 'x' > /workspace/notes.txt\n"
STRUCTURED_PROMPT = (
    "Extract the person's name from the note below as JSON.\n\nNote: Ada wrote this.\n\n"
    "Write your final JSON to `/app/answer.txt`."
)


def archive(instruction: str, files: dict[str, bytes]) -> dict:
    """A source-shaped TaskTrove row: instruction, Dockerfile, the source's runner and ``files``."""
    return tasktrove_row(
        {
            "instruction.md": instruction.encode(),
            "environment/Dockerfile": DOCKERFILE,
            TEST_SH: b"#!/bin/bash\nexit 1\n",
            **files,
        }
    )


def python_row(test_file: str = "tests/test_solution.py") -> dict:
    return archive(
        "Implement `add(a, b)`, returning the sum of two integers, in `/app/solution.py`.",
        {
            test_file: b"from solution import add\n\n\ndef test_add():\n    assert add(2, 3) == 5\n",
            "solution/solution.py": b"def add(a, b):\n    return a + b\n",
        },
    )


def stdio_dirs(inputs: list[str], outputs: list[str]) -> dict[str, bytes]:
    files = {}
    for index, (stdin, stdout) in enumerate(zip(inputs, outputs, strict=True)):
        files[f"tests/inputs/input_{index}.txt"] = stdin.encode()
        files[f"tests/outputs/output_{index}.txt"] = stdout.encode()
    return files


def nl2bash_row(verifier_data: dict | None) -> dict:
    files = {
        "setup_files/setup_seeds.sh": SEED_SCRIPT,
        "tests/setup_files/setup_seeds.sh": SEED_SCRIPT,
        SOLVE_SH: f"#!/bin/bash\nbash /tests/setup_seeds.sh\ncd /workspace && ls > {OUTPUT_PATH} 2>&1\n".encode(),
    }
    if verifier_data is not None:
        files["tests/verifier_data.json"] = json.dumps(verifier_data).encode()
    return archive(
        f"Run `bash /setup_files/setup_seeds.sh`, then list /workspace and save the output to `{OUTPUT_PATH}`.",
        files,
    )


def structured_row(schema: dict, schema_type: str, instruction: str = STRUCTURED_PROMPT) -> dict:
    return archive(
        instruction, {"tests/verifier_data.json": json.dumps({"schema": schema, "schema_type": schema_type}).encode()}
    )


def effective_json_schema(task: TaskSpec) -> dict:
    return json.loads(resource_map(task.resources.verifier)["format/schema.json"])


ROWS: dict[str, dict] = {
    "tasktrove-code_contests": archive(SUM_PROMPT, {"tests/test_data.json": json.dumps(SUM_CASES).encode()}),
    "tasktrove-codeforces": {"path": "codenet", "task_binary": CODENET},
    "tasktrove-competitive_coding": archive(SUM_PROMPT, {"tests/verifier_data.json": json.dumps(SUM_CASES).encode()}),
    "tasktrove-taco": archive(
        SUM_PROMPT,
        {**stdio_dirs(TACO_SUM_CASES["inputs"], TACO_SUM_CASES["outputs"]), "solution/solution.py": SUM_SOLUTION},
    ),
    "tasktrove-nl2bash": nl2bash_row({"expected_output": "notes.txt\n"}),
    "tasktrove-e2egit": python_row(),
    "tasktrove-pymethods": python_row(),
    "tasktrove-unitsyn": python_row(),
    "tasktrove-structured_outputs": structured_row(NAME_SCHEMA, "json"),
}


def write_verifier(task: TaskSpec, tests: Path) -> None:
    for resource in task.resources.verifier:
        target = tests / resource.path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(resource_bytes(resource))


def resource_map(resources) -> dict[str, bytes]:
    return {resource.path: resource_bytes(resource) for resource in resources}


@pytest.mark.parametrize(
    "name",
    [
        "tasktrove-code_contests",
        "tasktrove-codeforces",
        "tasktrove-competitive_coding",
        "tasktrove-taco",
        "tasktrove-nl2bash",
        "tasktrove-pymethods",
        "tasktrove-unitsyn",
        "tasktrove-structured_outputs",
    ],
)
def test_conversion_keeps_hidden_tests_and_oracles_private(name):
    task = converted_task(RECIPES[name], ROWS[name])
    # Hidden tests and oracle files never reach the agent's machine.
    worker = {resource.path for resource in task.resources.worker}
    assert not any(path.startswith(("tests/", "solution/", "cases/")) for path in worker)


@pytest.mark.parametrize(
    "name, row, kind, reason",
    [
        ("tasktrove-code_contests", archive(SUM_PROMPT, {}), ImportFailureKind.SOURCE_DEFECT, "null_grader"),
        (
            "tasktrove-code_contests",
            archive(
                f"{SUM_PROMPT}\n\nExamples: `3 4` and `-5 3`.", {"tests/test_data.json": json.dumps(SUM_CASES).encode()}
            ),
            ImportFailureKind.SOURCE_DEFECT,
            "gold_in_instruction",
        ),
        (
            "tasktrove-taco",
            archive(
                SUM_PROMPT,
                {
                    **stdio_dirs(SUM_CASES["inputs"], SUM_CASES["outputs"]),
                    "solution/solution.py": b"class Solution:\n    def add(self, a, b):\n        return a + b\n",
                },
            ),
            ImportFailureKind.UNSUPPORTED,
            "unsupported_variant",
        ),
        (
            "tasktrove-competitive_coding",
            archive(SUM_PROMPT, {"tests/verifier_data.json": json.dumps({"inputs": ["1\n"], "outputs": []}).encode()}),
            ImportFailureKind.SOURCE_DEFECT,
            "null_grader",
        ),
        (
            "tasktrove-competitive_coding",
            archive(
                f"{SUM_PROMPT}\n\nExamples: `3 4` and `-5 3`.",
                {"tests/verifier_data.json": json.dumps(SUM_CASES).encode()},
            ),
            ImportFailureKind.SOURCE_DEFECT,
            "gold_in_instruction",
        ),
        ("tasktrove-e2egit", archive(SUM_PROMPT, {}), ImportFailureKind.UNSUPPORTED, "unsupported_variant"),
    ],
)
def test_ungradable_archives_are_rejected_with_typed_cause(name, row, kind, reason):
    rejection = convert_row(RECIPES[name], row)
    assert isinstance(rejection, ImportRejection)
    assert (rejection.kind, rejection.reason) == (kind, reason)


COMPETITIVE_CHAT_INSTRUCTION = (
    "You are solving a competitive programming problem. Read the problem below and write a Python 3 "
    "solution at `/app/solution.py`.\n\n"
    "The verifier will run `python3 /app/solution.py` once per test case, feeding each test's input on "
    "stdin and comparing your stdout against the expected output (trailing whitespace ignored). All test "
    "cases must match.\n\n"
    "---\n\n"
    f"{CHAT_PROTOCOL_BLOCK}\n"
    "Read two integers from stdin and print their sum."
)


def test_python_source_preserves_prompt():
    instruction = "Implement the requested helper.\n"
    result = cast(
        NormalizedTask,
        convert_row(
            RECIPES["tasktrove-e2egit"],
            archive(
                instruction,
                {"tests/test_solution.py": b"from helpers import add\n\ndef test_add():\n    assert add(2, 3) == 5\n"},
            ),
        ),
    )
    assert result.task.context.events[0].content == instruction
    assert not result.changes


def test_competitive_coding_drops_the_chat_answer_protocol_and_keeps_the_file_contract():
    result = cast(
        NormalizedTask,
        convert_row(
            RECIPES["tasktrove-competitive_coding"],
            archive(
                COMPETITIVE_CHAT_INSTRUCTION,
                {"tests/verifier_data.json": json.dumps(SUM_CASES).encode()},
            ),
        ),
    )
    prompt = result.task.context.events[0].content
    assert prompt.startswith("You are solving a competitive programming problem")
    assert "/app/solution.py" in prompt
    assert "You must use ```python" not in prompt
    assert "helpful and harmless assistant" not in prompt
    assert "Read two integers from stdin and print their sum." in prompt
    # The rewrite is recorded, so the audit retains the source's original wording.
    assert [change.reason for change in result.changes] == ["The source converter corrected delivery boilerplate"]


def test_competitive_coding_keeps_a_clean_instruction_unchanged():
    result = cast(
        NormalizedTask,
        convert_row(
            RECIPES["tasktrove-competitive_coding"],
            archive(SUM_PROMPT, {"tests/verifier_data.json": json.dumps(SUM_CASES).encode()}),
        ),
    )
    assert result.task.context.events[0].content == SUM_PROMPT
    assert not result.changes


def test_competitive_coding_rejects_print_any_problems():
    instruction = COMPETITIVE_CHAT_INSTRUCTION.replace(
        "Read two integers from stdin and print their sum.",
        "Restore a valid expression. If there are multiple answers, print any of them.",
    )
    rejection = convert_row(
        RECIPES["tasktrove-competitive_coding"],
        archive(instruction, {"tests/verifier_data.json": json.dumps(SUM_CASES).encode()}),
    )
    assert isinstance(rejection, ImportRejection)
    assert (rejection.kind, rejection.reason) == (ImportFailureKind.SOURCE_DEFECT, "multiple_valid_outputs")


def test_multi_answer_rejection_distinguishes_output_promises_from_operation_phrasing():
    multi = [
        "If there are multiple answers, print any of them.",
        "You may output the numbers in any order.",
        "In case several schedules exist, print any.",
        "If the answer is not unique, output any.",
        "If there are multiple ways to pass the level, you can output any of them.",
    ]
    for instruction in multi:
        assert multi_answer_rejection(f"{instruction}\n") is not None
    single = [
        "You can choose any pair of consecutive digits and swap them.",
        "You may output any number of digits after the decimal point.",
        "Print the answers for each test case.",
        "Output the lexicographically smallest valid string.",
        "If you cannot find any valid arrangement, print -1.",
        "Do not print any spaces.",
        "You should not print any leading zeros.",
        "Do not output any other extra characters.",
    ]
    for instruction in single:
        assert multi_answer_rejection(f"{instruction}\n") is None


def test_python_directory_source_requires_building_setup_before_harbor_export():
    task = converted_task(RECIPES["tasktrove-e2egit"], python_row())
    row = {"task_json": task.model_dump_json(), "source_row": "fixture/tasks.parquet:0", "original_path": "fixture"}
    options = {
        "grader_image": BASE_IMAGE,
        "fallback_actor_image": BASE_IMAGE,
        "family": "python",
        "verifyit_package_root": VERIFYIT_PACKAGE,
    }
    with pytest.raises(UnsupportedHarborTask, match="Agent setup commands require an environment build"):
        harbor_payload(row, **options)
    isolated = task.model_copy(update={"source": task.source.model_copy(update={"dataset": "fixture"})})
    with pytest.raises(UnsupportedHarborTask, match="Agent setup commands require an environment build"):
        harbor_payload({**row, "task_json": isolated.model_dump_json()}, **options)


def local_stdio(task: TaskSpec, workspace: Path) -> StdioSpec:
    assert isinstance(task.grader, VerifyitGrader)
    spec = verifyit_spec(task.grader)
    assert isinstance(spec, StdioSpec)
    return replace(spec, workspace=str(workspace))


def test_codeforces_oracle_passes_on_hidden_cases(tmp_path):
    task = converted_task(RECIPES["tasktrove-codeforces"], ROWS["tasktrove-codeforces"])
    write_verifier(task, tmp_path / "tests")
    workspace = tmp_path / "app"
    spec = local_stdio(task, workspace)
    assert solve_script(task) is not None
    oracle = tmp_path / "solve.sh"
    oracle.write_bytes(resource_map(task.resources.oracle)[SOLVE_SH])
    subprocess.run(["bash", str(oracle)], check=True, env={**os.environ, "APP_DIR": str(workspace)})
    assert grade(spec, tmp_path / "tests", workspace).reward == 1.0


@pytest.mark.parametrize("exit_code, expected_reward", [(0, 1.0), (7, 0.0)])
def test_codeforces_source_runner_and_converted_grader_agree_on_exit_status(tmp_path, exit_code, expected_reward):
    # The submission prints every expected output, so only its exit status decides the reward.
    pipeline = RECIPES["tasktrove-codeforces"]
    source = archive_files(unpack_task_binary(ROWS["tasktrove-codeforces"], fixture_context(pipeline)))
    task = converted_task(pipeline, ROWS["tasktrove-codeforces"])
    tests = tmp_path / "tests"
    write_verifier(task, tests)
    for path, data in source.under("tests/").items():
        (tests / path.removeprefix("tests/")).parent.mkdir(parents=True, exist_ok=True)
        (tests / path.removeprefix("tests/")).write_bytes(data)
    answers = {
        data.decode(): source.text(path.replace("/inputs/input_", "/outputs/output_"))
        for path, data in source.under("tests/inputs/").items()
    }
    workspace = tmp_path / "app"
    workspace.mkdir()
    (workspace / "solution.py").write_text(
        f"import sys\nanswers={answers!r}\nsys.stdout.write(answers[sys.stdin.read()])\nsys.exit({exit_code})\n"
    )
    runner = source.text(TEST_SH)
    for old, new in (
        ("/logs/verifier", str(tmp_path / "logs")),
        ("/tmp/codenet-actual.txt", str(tmp_path / "actual.txt")),
        ("/tests", str(tests)),
        ("/app", str(workspace)),
    ):
        runner = runner.replace(old, new)
    subprocess.run(["bash", "-c", runner], check=False, capture_output=True)
    assert float((tmp_path / "logs/reward.txt").read_text()) == expected_reward
    assert grade(local_stdio(task, workspace), tests, workspace).reward == expected_reward


@pytest.mark.parametrize(
    "capture, reward",
    [("notes.txt\n", 1.0), ("./notes.txt\nextra.log\n", 1.0), ("unexpected error: missing input\n", 0.0)],
)
def test_nl2bash_checker_grades_the_captured_output(tmp_path, capture, reward):
    task = converted_task(RECIPES["tasktrove-nl2bash"], ROWS["tasktrove-nl2bash"])
    write_verifier(task, tmp_path / "tests")
    assert isinstance(task.grader, VerifyitGrader)
    spec = verifyit_spec(task.grader)
    assert isinstance(spec, ScriptSpec)
    output = tmp_path / "capture.txt"
    output.write_text(capture)
    local = replace(spec, args=(str(output),), workspace=str(tmp_path))
    assert grade(local, tmp_path / "tests", tmp_path).reward == reward


def test_nl2bash_oracle_seeds_from_the_mounted_oracle_script():
    task = converted_task(RECIPES["tasktrove-nl2bash"], ROWS["tasktrove-nl2bash"])
    oracle = resource_map(task.resources.oracle)
    assert "bash /tests/setup_files/setup_seeds.sh" in oracle[SOLVE_SH].decode()
    assert oracle["tests/setup_files/setup_seeds.sh"] == SEED_SCRIPT
    assert resource_map(task.resources.worker) == {"setup_files/setup_seeds.sh": SEED_SCRIPT}


@pytest.mark.parametrize(
    "verifier_data, kind",
    [({"expected_output": None}, ImportFailureKind.SOURCE_DEFECT), (None, ImportFailureKind.CONVERTER_ERROR)],
)
def test_nl2bash_without_expected_output_is_rejected(verifier_data, kind):
    rejection = convert_row(RECIPES["tasktrove-nl2bash"], nl2bash_row(verifier_data))
    assert isinstance(rejection, ImportRejection)
    assert rejection.kind is kind and rejection.detail


def test_structured_outputs_ask_for_the_answer_in_the_reply():
    footer = f"{structured_outputs.SUBMISSION_FOOTER}Your chat reply is NOT graded; only `/app/answer.txt` is read.\n"
    result = convert_row(
        RECIPES["tasktrove-structured_outputs"], structured_row(NAME_SCHEMA, "json", STRUCTURED_PROMPT + footer)
    )
    assert isinstance(result, NormalizedTask)
    assert isinstance(result.task.answer_format, StatedFormat)
    assert answer_contract_check(result.task).status == CheckStatus.PASS
    prompt = cast(str, result.task.context.events[-1].content)
    assert "Return your final JSON in the assistant response." in prompt
    assert "Missing data convention" in prompt
    assert "/app/answer.txt" not in prompt
    assert [change.reason for change in result.changes] == [
        structured_outputs.REWRITE_REASON,
        structured_outputs.JUDGE_REFERENCE_REASON,
    ]


def test_structured_outputs_preserve_keyword_named_properties_and_record_both_repairs():
    schema = {
        "type": "object",
        "properties": {"required": {"type": "string"}},
        "required": {"group": ["required"]},
        "examples": [{"required": "Ada", "minimum": None}],
    }
    result = convert_row(RECIPES["tasktrove-structured_outputs"], structured_row(schema, "json"))
    assert isinstance(result, NormalizedTask)
    repair, delivery, judge = result.changes
    assert repair.field == "schema"
    assert json.loads(repair.original) == schema
    assert json.loads(repair.replacement) == {**schema, "required": ["required"]}
    assert delivery.field == "instruction"
    assert delivery.replacement == result.task.context.events[0].content
    assert judge.field == "grader.resources.content"
    assert judge.reason == structured_outputs.JUDGE_REFERENCE_REASON


def test_structured_outputs_draft4_keeps_integer_constraints():
    schema = {
        "$schema": "http://json-schema.org/draft-04/schema#",
        "type": "object",
        "properties": {"tag": {"type": "integer"}},
        "dependencies": {"tag": {"properties": {"count": {"type": "integer"}}}},
    }
    task = converted_task(RECIPES["tasktrove-structured_outputs"], structured_row(schema, "json"))
    effective = effective_json_schema(task)
    assert grade_json_schema_candidate(effective, {"tag": "__MISSING__", "count": 2}).reward == 1
    assert grade_json_schema_candidate(effective, {"tag": 1, "count": "two"}).reward == 0
    assert grade_json_schema_candidate(effective, {"tag": "one"}).reward == 0


def test_structured_outputs_keep_references_into_dependencies():
    schema = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "type": "object",
        "properties": {"copy": {"$ref": "#/dependencies/tag/properties/details/properties/count"}},
        "dependencies": {"tag": {"properties": {"details": {"properties": {"count": {"type": "integer"}}}}}},
    }
    task = converted_task(RECIPES["tasktrove-structured_outputs"], structured_row(schema, "json"))
    effective = effective_json_schema(task)
    assert grade_json_schema_candidate(effective, {"copy": 1}).reward == 1
    assert grade_json_schema_candidate(effective, {"copy": "one"}).reward == 0


def test_structured_outputs_draft7_preserves_extension_data():
    schema = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "type": "array",
        "items": {"type": "number"},
        "unevaluatedItems": {"properties": [], "required": True},
        "contentSchema": {"minimum": None},
    }
    task = converted_task(RECIPES["tasktrove-structured_outputs"], structured_row(schema, "json"))
    assert effective_json_schema(task) == schema


@pytest.mark.parametrize("draft", ["2019-09", "2020-12"])
def test_structured_outputs_repair_content_schema_without_a_prompt_edit(draft):
    schema = {
        "$schema": f"https://json-schema.org/draft/{draft}/schema",
        "type": "string",
        "contentMediaType": "application/json",
        "contentSchema": {"required": {"group": ["x"]}, "examples": [{"required": "Ada"}]},
    }
    row = structured_row(schema, "json", "Return a JSON string.")
    result = convert_row(RECIPES["tasktrove-structured_outputs"], row)
    assert isinstance(result, NormalizedTask)
    (repair,) = result.changes
    effective = effective_json_schema(result.task)
    assert effective["contentSchema"] == {"required": ["x"], "examples": [{"required": "Ada"}]}
    assert json.loads(repair.replacement) == effective


def test_structured_outputs_reject_a_required_field_the_schema_forbids():
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name", "age"],
        "additionalProperties": False,
    }
    rejection = convert_row(RECIPES["tasktrove-structured_outputs"], structured_row(schema, "json"))
    assert isinstance(rejection, ImportRejection)
    assert (rejection.kind, rejection.reason) == (ImportFailureKind.SOURCE_DEFECT, "unsatisfiable_schema")


def test_structured_outputs_rewrite_python_repr_schemas_as_json():
    instruction = (
        "Extract the person's name from the note below as JSON.\n\n"
        "Note: Ada wrote this.\n\n"
        "Response Format (JSON): {'type': 'object', 'required': ['name'], "
        "'properties': {'name': {'type': 'string'}}, 'additionalProperties': False}\n\n"
        "Write your final JSON to `/app/answer.txt`."
    )
    result = convert_row(RECIPES["tasktrove-structured_outputs"], structured_row(NAME_SCHEMA, "json", instruction))
    assert isinstance(result, NormalizedTask)
    prompt = cast(str, result.task.context.events[-1].content)
    rendered = prompt.split("Response Format (JSON): ", 1)[1].split("\n", 1)[0]
    assert json.loads(rendered) == {
        "type": "object",
        "required": ["name"],
        "properties": {"name": {"type": "string"}},
        "additionalProperties": False,
    }
    assert "{'type'" not in prompt
    assert [change.reason for change in result.changes] == [
        structured_outputs.SCHEMA_TEXT_REASON,
        structured_outputs.REWRITE_REASON,
        structured_outputs.JUDGE_REFERENCE_REASON,
    ]
    assert [change.field for change in result.changes] == [
        "instruction",
        "instruction",
        "grader.resources.content",
    ]


def test_the_release_census_counts_a_schema_repaired_row_as_a_reply_rewrite(tmp_path):
    """A row repaired for both its schema text and its delivery appears in both censuses."""
    instruction = (
        "Extract the person's name from the note below as JSON.\n\n"
        "Note: Ada wrote this.\n\n"
        "Response Format (JSON): {'type': 'object', 'required': ['name'], "
        "'properties': {'name': {'type': 'string'}}, 'additionalProperties': False}\n\n"
        "Write your final JSON to `/app/answer.txt`."
    )
    result = convert_row(RECIPES["tasktrove-structured_outputs"], structured_row(NAME_SCHEMA, "json", instruction))
    assert isinstance(result, NormalizedTask)
    normalize = tmp_path / "normalize" / "0.parquet"
    normalize.parent.mkdir()
    row = {
        "task_id": "structured-repaired",
        "normalization_reason": None,
        "normalization_changes": [change.model_dump(mode="json") for change in result.changes],
        "task_json": result.task.model_dump_json(),
    }
    pq.write_table(pa.Table.from_pylist([row]), normalize)
    _, manifest = release_cohort(normalize)
    assert (manifest.schema_repr_repairs, manifest.reply_rewrites, manifest.judge_reference_repairs) == (1, 1, 1)


def test_repr_schemas_rewrite_only_schema_literals():
    prose = (
        "Use the schema: {'type': 'object'} and return /app/answer.txt. "
        'Response format: {"type": "array"}. The word {brace} is not a schema.'
    )
    rewritten = repr_schemas(prose)
    # A minimal single-quoted schema literal also becomes valid JSON; the already-valid
    # rendering and prose braces stay byte-identical, and the rewrite is idempotent.
    assert 'Use the schema: {"type": "object"} and return /app/answer.txt.' in rewritten
    assert 'Response format: {"type": "array"}' in rewritten
    assert "{brace}" in rewritten
    assert repr_schemas(rewritten) == rewritten


@pytest.mark.parametrize(
    "instruction,prefix,schema",
    [
        pytest.param(
            "Response schema: {'type': 'object', 'required': ['name']}",
            "Response schema: ",
            {"type": "object", "required": ["name"]},
            id="colon-anchor",
        ),
        pytest.param(
            "Response schema\n{'name': {'type': 'string'}}",
            "Response schema\n",
            {"name": {"type": "string"}},
            id="newline-anchor-bare-field-map",
        ),
        pytest.param(
            "Response schema: {'name': {'type': 'string', 'enum': ['Ada', 'Grace']}}",
            "Response schema: ",
            {"name": {"type": "string", "enum": ["Ada", "Grace"]}},
            id="bare-field-map-with-enum",
        ),
        pytest.param(
            "Response schema: {'type': 'object', 'additionalProperties': false, 'required': ['a']}",
            "Response schema: ",
            {"type": "object", "additionalProperties": False, "required": ["a"]},
            id="bare-json-tokens",
        ),
    ],
)
def test_repr_schemas_rewrite_each_schema_shape_the_source_renders(instruction, prefix, schema):
    rewritten = repr_schemas(instruction)
    assert rewritten.startswith(prefix)
    assert json.loads(rewritten[len(prefix) :]) == schema


def test_repr_schemas_leave_the_source_document_alone():
    """A document line that lists values is data to extract, not the schema to follow."""
    document = "Document:\n{'tags': ['red', 'blue']}\nResponse schema: {'type': 'object'}"
    assert repr_schemas(document) == "Document:\n{'tags': ['red', 'blue']}\nResponse schema: {\"type\": \"object\"}"


@pytest.mark.parametrize(
    "schema_type,candidate",
    [
        ("json", '{"name":"Ada"}'),
        ("yaml", "name: Ada"),
        ("toml", 'name="Ada"'),
        ("xml", "<person><name>Ada</name></person>"),
        ("csv", "name\nAda\n"),
    ],
)
@pytest.mark.parametrize("label,reward", [("PASS", 1.0), ("FAIL", 0.0)])
def test_structured_outputs_require_grounding_after_valid_format(
    tmp_path, fake_judge, monkeypatch, schema_type, candidate, label, reward
):
    pipeline = RECIPES["tasktrove-structured_outputs"]
    task = converted_task(pipeline, structured_row(NAME_SCHEMA, schema_type))
    tests = tmp_path / "tests"
    write_verifier(task, tests)
    workspace = tmp_path / "app"
    workspace.mkdir()
    (workspace / "answer.txt").write_text(candidate)
    for name in ("ALL_PROXY", "HTTPS_PROXY", "HTTP_PROXY", "all_proxy", "https_proxy", "http_proxy"):
        monkeypatch.delenv(name, raising=False)
    fake_judge.replies = [label]
    verdict = grade(verifyit_spec(task.grader), tests, workspace)
    assert (verdict.status, verdict.reward) == (Status.SCORED, reward), verdict.detail
    assert "Ada wrote this." in fake_judge.prompts[0]
    assert candidate in fake_judge.prompts[0]


def test_structured_outputs_invalid_format_scores_zero_before_grounding(tmp_path, fake_judge):
    task = converted_task(RECIPES["tasktrove-structured_outputs"], structured_row(NAME_SCHEMA, "json"))
    tests = tmp_path / "tests"
    write_verifier(task, tests)
    workspace = tmp_path / "app"
    workspace.mkdir()
    (workspace / "answer.txt").write_text("not JSON")
    verdict = grade(verifyit_spec(task.grader), tests, workspace)
    assert (verdict.status, verdict.reward) == (Status.SCORED, 0.0)
    assert fake_judge.requests == []


@pytest.mark.parametrize("name", ["code_contests", "taco"])
def test_source_stdio_keeps_shared_recipe_and_grades_hidden_cases(name, tmp_path):
    cases = {"inputs": ["3 4\n"], "outputs": ["7\n"]} if name == "code_contests" else TACO_SUM_CASES
    data = (
        {"tests/test_data.json": json.dumps(cases).encode()}
        if name == "code_contests"
        else {
            **stdio_dirs(cases["inputs"], cases["outputs"]),
            "solution/solution.py": SUM_SOLUTION,
        }
    )
    recipe = b"FROM python:3.12-slim\nWORKDIR /app\nRUN mkdir /source-dependency\n"
    data["environment/Dockerfile"] = recipe
    task = converted_task(RECIPES[f"tasktrove-{name}"], archive(SUM_PROMPT, data))
    record = harbor_record(
        {"task_json": task.model_dump_json(), "original_path": "fixture", "source_row": f"{name}/tasks.parquet:0"},
        grader_image=None,
        fallback_actor_image=BASE_IMAGE,
        family="competitive-programming",
    )
    files = archive_files(
        unpack_task_binary(
            {"path": "fixture", "task_binary": record.task_binary}, fixture_context(RECIPES[f"tasktrove-{name}"])
        )
    ).files
    assert files["environment/Dockerfile"].decode().split("# --- verifyit ---")[0].strip() == recipe.decode().strip()
    config = tomllib.loads(files["task.toml"].decode())
    assert config["verifier"]["environment_mode"] == "shared"
    assert not config["artifacts"] and "tests/Dockerfile" not in files
    assert not any(path.startswith(("environment/tests/", "environment/solution/", "solution/")) for path in files)
    tests = tmp_path / "tests"
    write_verifier(task, tests)
    workspace = tmp_path / "app"
    workspace.mkdir()
    spec = local_stdio(task, workspace)
    spec = replace(spec, command=spec.command.replace("/app/", str(workspace) + "/"))
    (workspace / "solution.py").write_bytes(SUM_SOLUTION)
    assert grade(spec, tests, workspace).reward == 1.0
    (workspace / "solution.py").write_text("print('wrong')\n")
    assert grade(spec, tests, workspace).reward == 0.0
