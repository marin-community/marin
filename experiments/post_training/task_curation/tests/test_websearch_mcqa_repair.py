# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

# Copyright The Authors
# SPDX-License-Identifier: Apache-2.0

"""The retained web-search MCQA cohort converts to in-process MCQA TaskSpecs.

The behavior tests drive the maintained knowledge-MCQA conversion over a retained
carrier row's package bytes and exercise the controls the ingest chain runs: the
reference reply must pass in process and an empty reply must score zero. Typed
rejections cover the package shapes the conversion refuses.
"""

import base64
import json
from pathlib import Path

from taskcompendium.models import (
    AnswerType,
    ConversationInput,
    EnvironmentRequirements,
    NoGrader,
    PlainText,
    ResourceGroups,
    Source,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
)
from taskcompendium.pipeline.controls import Controls, run_controls
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection, NormalizedTask, RawRow
from taskcompendium.runtime.grading import verifyit_spec
from taskcompendium.runtime.resources import inline_resource
from verifyit.spec import McqSpec

from experiments.post_training.task_curation.datasets.tasktrove.websearch_mcqa_repair import (
    INGEST_CONVERTER,
    convert,
)

ROW_REVISION = "b8e267217010cc5a5100144e1a0a2ece5261674b"
ROW_SOURCE = Source(
    dataset="open-athena/task-trove-laion-nemotron-gym-knowledge-web-search-mcqa-79f19614-retained-20261116-v1",
    revision=ROW_REVISION,
    row="Nemotron-RL-knowledge-web_search-mcqa-d621e958c829.tar.gz",
    importer_revision="0" * 40,
)
ROW_ID = "task-trove-laion-nemotron-gym-knowledge-web-search-mcqa-79f19614-retained-20261116-v1-example"
MCQA_REGEX = "Answer\\s*:\\s*(?!Answer)\\s*([A-Za-z0-9])\\s*"
INSTRUCTION = (
    "You are answering a multiple-choice question. Read the question below and write your final"
    " answer to `/app/answer.txt`.\n\nThe verifier extracts a single letter (A/B/C/...) from your"
    " answer file using a regex pattern.\n\n---\n\nWhich replacement maps the labels below?\n\n"
    "A: alpha\nB: beta\nC: gamma\nD: delta"
)
VERIFIER_DATA = {"expected_answer": "B", "output_regex": MCQA_REGEX}
PACKAGE_FILES = {
    "environment/Dockerfile": "FROM python:3.10-slim\n",
    "instruction.md": INSTRUCTION,
    "metadata.json": json.dumps({"source": "knowledge-web_search-mcqa", "n_skills": 1}),
    "task.toml": "[verifier]\ntimeout_sec = 600.0\n",
    "tests/test.sh": "#!/bin/bash\npython3 /tests/verifier.py\n",
    "tests/verifier.py": "print('verifier')\n",
    "tests/verifier_data.json": json.dumps(VERIFIER_DATA),
}
CONTEXT = ConversionContext({}, None)


def retained_row(files: dict[str, str]) -> RawRow:
    """A retained carrier row whose package bytes ride in the verifier resources."""
    task = TaskSpec(
        id=ROW_ID,
        source=ROW_SOURCE,
        context=ConversationInput(events=(TextMessage(role="user", content=INSTRUCTION),)),
        environment_requirements=EnvironmentRequirements(),
        answer_type=AnswerType.STATE,
        answer_format=PlainText(),
        grader=NoGrader(reason="The native Harbor Trial executes this package's declared verifier"),
        resources=ResourceGroups(
            verifier=tuple(inline_resource(path, data.encode()) for path, data in sorted(files.items()))
        ),
    )
    return RawRow(
        id=ROW_ID,
        source=ROW_SOURCE,
        data={
            "path": ROW_SOURCE.row,
            "task_spec": task.model_dump_json(),
            "task_sha256": "0" * 64,
            "runtime": {},
        },
    )


def with_verifier_data(files: dict[str, str], verifier_data: dict | None) -> dict[str, str]:
    updated = {**files, "tests/verifier_data.json": json.dumps(verifier_data)} if verifier_data else dict(files)
    return updated


def converted(result: TaskSpec | NormalizedTask | ImportRejection) -> TaskSpec:
    assert not isinstance(result, ImportRejection), f"rejected: {result.reason}: {result.detail}"
    return result.task if isinstance(result, NormalizedTask) else result


def test_convert_builds_the_mcq_task_from_the_package_bytes() -> None:
    task = converted(convert(retained_row(PACKAGE_FILES), CONTEXT))
    assert task.id == ROW_ID and task.source == ROW_SOURCE
    grader = task.grader
    assert isinstance(grader, VerifyitGrader) and grader.environment is None
    spec = verifyit_spec(grader)
    assert isinstance(spec, McqSpec)
    assert spec.expected == "B" and spec.options == 4
    assert task.answer_type is AnswerType.TEXT
    assert task.environment_requirements == EnvironmentRequirements()
    prompt = task.context.events[0].content
    assert prompt.startswith("Which replacement maps the labels below?")
    assert "Return one option letter from A through D." in prompt
    assert set(task.tags) >= {"qa", "mcq", "nemotron"}


def test_reference_reply_passes_and_an_empty_reply_scores_zero() -> None:
    task = converted(convert(retained_row(PACKAGE_FILES), CONTEXT))
    golden = INGEST_CONVERTER.controls.golden(task)
    assert golden is not None
    positive = run_controls(task, controls=INGEST_CONVERTER.controls, machines=None)
    assert [check.status.value for check in positive.checks] == ["pass"]
    negative = run_controls(task, controls=Controls(), machines=None)
    assert [check.status.value for check in negative.checks] == ["pass"]
    assert "empty" in negative.checks[0].detail


def test_missing_instruction_rejects_typed() -> None:
    files = {path: data for path, data in PACKAGE_FILES.items() if path != "instruction.md"}
    row = retained_row(with_verifier_data(files, VERIFIER_DATA))
    task = json.loads(row.data["task_spec"])
    task["resources"]["verifier"] = [
        resource for resource in task["resources"]["verifier"] if resource["path"] != "instruction.md"
    ]
    row.data["task_spec"] = TaskSpec.model_validate(task).model_dump_json()
    result = convert(row, CONTEXT)
    assert isinstance(result, ImportRejection)
    assert result.reason == "missing_instruction"


def test_missing_verifier_data_rejects_typed() -> None:
    files = {path: data for path, data in PACKAGE_FILES.items() if path != "tests/verifier_data.json"}
    result = convert(retained_row(files), CONTEXT)
    assert isinstance(result, ImportRejection)
    assert result.kind is ImportFailureKind.SOURCE_DEFECT
    assert result.reason == "missing_input"


def test_unknown_extraction_regex_rejects_unsupported() -> None:
    result = convert(
        retained_row(with_verifier_data(PACKAGE_FILES, {"expected_answer": "B", "output_regex": "split"})),
        CONTEXT,
    )
    assert isinstance(result, ImportRejection)
    assert result.kind is ImportFailureKind.UNSUPPORTED


def test_reference_outside_the_options_rejects_typed() -> None:
    result = convert(
        retained_row(with_verifier_data(PACKAGE_FILES, {"expected_answer": "E", "output_regex": MCQA_REGEX})),
        CONTEXT,
    )
    assert isinstance(result, ImportRejection)
    assert result.reason == "invalid_reference"


def test_invalid_verifier_data_rejects_typed() -> None:
    row = retained_row(PACKAGE_FILES)
    task = json.loads(row.data["task_spec"])
    for resource in task["resources"]["verifier"]:
        if resource["path"] == "tests/verifier_data.json":
            resource["source"]["content_base64"] = base64.b64encode(b"{not json").decode()
    row.data["task_spec"] = TaskSpec.model_validate(task).model_dump_json()
    result = convert(row, CONTEXT)
    assert isinstance(result, ImportRejection)
    assert result.reason == "invalid_verifier_data"


def test_binding_declares_the_repair_contract() -> None:
    assert INGEST_CONVERTER.source_format.value == "parquet"
    assert INGEST_CONVERTER.task_format.value == "taskspec"
    assert INGEST_CONVERTER.grader is None
    assert INGEST_CONVERTER.controls.golden is not None
    assert INGEST_CONVERTER.controls.golden.__name__ == "reference_reply"


def _real_self_contained_rows() -> list[dict]:
    """Two REAL rows from the re-packaged cohort (3c5ce2b1-retained), with the
    inline payload bytes trimmed — the conversion reads the contract's shape,
    not the dockerfile bytes."""
    fixture = Path(__file__).with_name("fixtures") / "websearch-mcqa-self-contained-rows.json"
    return json.loads(fixture.read_text())


def test_the_self_contained_mcq_layout_converts_through() -> None:
    """The re-packaged cohort's rows are already the final contract: the question
    rides in the conversation and the mcq grader carries its expected option.
    The converter passes those rows through unchanged (the declaration's
    re-bound pin holds) — regression on real rows."""
    for index, spec in enumerate(_real_self_contained_rows()):
        row = RawRow(
            id=spec["id"],
            source=ROW_SOURCE,
            data={"path": spec["source"]["row"], "task_spec": json.dumps(spec), "task_sha256": "0" * 64, "runtime": {}},
        )
        result = convert(row, CONTEXT)
        assert not isinstance(result, ImportRejection), f"row {index} rejected: {result.reason}: {result.detail}"
        task = result.task if isinstance(result, NormalizedTask) else result
        # The converter retains the SUPPLIED identity (the pipeline's row id and
        # source provenance) while the content is the self-contained contract.
        assert task.id == row.id
        assert task.source == row.source
        assert task.grader.parameters["expected"] == spec["grader"]["parameters"]["expected"]
        assert any(
            getattr(event, "role", None) == "user" and str(getattr(event, "content", "")).strip()
            for event in task.context.events
        )


def test_the_old_package_layout_still_routes_through_the_archive_conversion() -> None:
    """The original retained layout keeps its archived-contract conversion."""
    result = convert(
        retained_row(with_verifier_data(PACKAGE_FILES, {"expected_answer": "B", "output_regex": MCQA_REGEX})),
        CONTEXT,
    )
    task = converted(result)
    assert task.grader.parameters["expected"] == "B"
