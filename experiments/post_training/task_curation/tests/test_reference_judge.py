# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reference-judge repairs re-declare the archived rewardkit grader on the verifyit reference rubric."""

import base64
import hashlib
import json

import pytest
from taskcompendium.models import Source, TaskSpec
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from verifyit.spec import RUBRIC_REFERENCE

from experiments.post_training.task_curation.datasets.tasktrove import reference_repair
from experiments.post_training.task_curation.datasets.tasktrove.multiturn_judge import (
    DECLARED_AGGREGATION,
)
from experiments.post_training.task_curation.datasets.tasktrove.reference_judge import (
    REFERENCE_QUESTION,
    reference_judge_task,
)
from experiments.post_training.task_curation.tests.conversion import FIXTURE_GRADER_ENVIRONMENT

SOURCE_ID = "TaskTrove:laion__nemotron-gym-inverse-ifeval-v4"

REQUEST = (
    "Critique corporate tax avoidance in one sentence. Format: one continuous string "
    "without spaces, and write the last and second words in all uppercase. Use opening "
    "double quote but no closing quote."
)

REFERENCE = '"Corporate?|#XAT?|#avoidance?|#drains?|#public?|#resources?|#and?|#harms?|#social?|#SECIVRES?|#'

CRITERIA = [
    {
        "content": (
            "You are a meticulous instruction-following grading teacher. Grade strictly "
            "based on the Standard Answer. No partial credit."
        )
    }
]

PREAMBLE = (
    "Complete the task described below. Read the instructions carefully and follow every " "constraint exactly.\n\n"
)

DELIVERY = (
    "\n\n## Submitting your answer (IMPORTANT)\n"
    "You are a terminal agent. Your chat reply is NOT graded — the grader only reads the file "
    "`/app/response.txt` inside the sandbox. You MUST write your final response in the conversation to "
    "`/app/response.txt` by RUNNING A SHELL COMMAND, e.g. a heredoc:\n\n"
    "    cat > /app/response.txt <<'EOF'\n"
    "    <your full response here>\n"
    "    EOF\n\n"
    "Then confirm it with `cat /app/response.txt`. An empty or missing `/app/response.txt` scores 0 "
    "regardless of what you wrote in your reply.\n"
)

PROMPT = PREAMBLE + REQUEST + DELIVERY

JUDGE_TOML = (
    '[judge]\njudge = "together_ai/Qwen/Qwen3.5-9B"\nfiles = ["/app/response.txt"]\n'
    'reference = "/tests/reference.txt"\nmode = "batched"\nreasoning_effort = "low"\n'
    'timeout = 300\nprompt_template = "judge_prompt.md"\n'
)

METADATA = json.dumps({"aggregation": DECLARED_AGGREGATION, "adapter_version": 1})


def resource_document(path, content):
    return {
        "path": path,
        "source": {"kind": "inline_file", "content_base64": base64.b64encode(content.encode()).decode()},
    }


def archived_task(files=None):
    """An archived reference-judge task carrying the source's verifier package."""
    verifier_files = (
        files
        if files is not None
        else {
            "tests/judge.toml": JUDGE_TOML,
            "tests/reference.txt": REFERENCE,
            "tests/verifier_data.json": json.dumps({"criteria": CRITERIA, "instruction": REQUEST}),
            "metadata.json": METADATA,
        }
    )
    return TaskSpec.model_validate(
        {
            "id": "task-trove-laion-nemotron-gym-inverse-ifeval-v4-184fc0b2327",
            "source": {
                "dataset": (
                    "open-athena/task-trove-laion-nemotron-gym-inverse-ifeval-v4-ed4f230d-taskcompendium-20261112"
                ),
                "revision": "bdd5f7ede9001a8e4ce2edf07f8d98402b73c96b",
                "row": "0",
                "importer_revision": "bdd5f7ede9001a8e4ce2edf07f8d98402b73c96b",
            },
            "context": {"events": [{"type": "message", "role": "user", "content": PROMPT}]},
            "environment_requirements": {},
            "resources": {"verifier": [resource_document(path, content) for path, content in verifier_files.items()]},
            "answer_type": "workspace_state",
            "answer_format": {"kind": "plain_text"},
            "grader": {
                "kind": "none",
                "reason": "The archived conversion graded the response file in an unresolvable verifier environment",
            },
        }
    )


def test_repair_builds_the_reference_task():
    result = reference_judge_task(archived_task())
    assert not isinstance(result, ImportRejection)
    repaired = result.task
    parameters = repaired.grader.parameters
    assert repaired.grader.mode == "judge"
    assert parameters["rubric"] == RUBRIC_REFERENCE
    assert parameters["references"] == [REFERENCE]
    assert parameters["question"] == REFERENCE_QUESTION
    assert parameters["empty_output"] == "grade"
    assert parameters["max_completion_tokens"] == 16384
    assert parameters["incomplete_retry_tokens"] == 32768
    paths = {resource.path for resource in repaired.resources.verifier}
    assert "source/judge.toml" in paths and "source/reference.txt" in paths
    event = repaired.context.events[0]
    assert "response.txt" not in event.content
    assert REQUEST in event.content
    assert event.content.endswith("Return your complete answer in the assistant response.")
    assert repaired.answer_type.value == "text"
    assert "harbor" not in repaired.tags
    assert "reference" in repaired.tags


def test_repair_keeps_the_source_judge_data_as_evidence():
    result = reference_judge_task(archived_task())
    assert not isinstance(result, ImportRejection)
    evidence = {
        resource.path: base64.b64decode(resource.source.content_base64).decode()
        for resource in result.task.resources.verifier
        if resource.path.startswith("source/")
    }
    assert evidence["source/reference.txt"] == REFERENCE
    assert json.loads(evidence["source/verifier_data.json"])["criteria"] == CRITERIA


def test_repair_refuses_missing_judge_files():
    files = {
        "tests/verifier_data.json": json.dumps({"criteria": CRITERIA, "instruction": REQUEST}),
        "metadata.json": METADATA,
    }
    result = reference_judge_task(archived_task(files=files))
    assert isinstance(result, ImportRejection)
    assert result.reason == "missing_judge_package"


def test_repair_requires_the_declared_all_pass_aggregation():
    """An undeclared or unknown aggregation is an error, never a mean (ruling 2026-11-29)."""
    files = {
        "tests/judge.toml": JUDGE_TOML,
        "tests/reference.txt": REFERENCE,
        "tests/verifier_data.json": json.dumps({"criteria": CRITERIA, "instruction": REQUEST}),
        "metadata.json": json.dumps({"aggregation": "mean_of_criteria"}),
    }
    result = reference_judge_task(archived_task(files=files))
    assert isinstance(result, ImportRejection)
    assert result.reason == "undeclared_aggregation"
    no_metadata = {key: value for key, value in files.items() if key != "metadata.json"}
    result = reference_judge_task(archived_task(files=no_metadata))
    assert isinstance(result, ImportRejection)
    assert result.reason == "missing_metadata"


def test_repair_refuses_unrewritten_delivery():
    files = {
        "tests/judge.toml": JUDGE_TOML,
        "tests/reference.txt": REFERENCE,
        "tests/verifier_data.json": json.dumps({"criteria": CRITERIA, "instruction": REQUEST}),
        "metadata.json": METADATA,
    }
    task = archived_task(files=files)
    event = task.context.events[0].model_copy(update={"content": PREAMBLE + REQUEST + "\nWrite to /app/response.txt.\n"})
    task = task.model_copy(update={"context": task.context.model_copy(update={"events": (event,)})})
    result = reference_judge_task(task)
    assert isinstance(result, ImportRejection)
    assert result.reason == "unrewritten_delivery"


def test_repair_refuses_missing_user_prompt():
    files = {
        "tests/judge.toml": JUDGE_TOML,
        "tests/reference.txt": REFERENCE,
        "tests/verifier_data.json": json.dumps({"criteria": CRITERIA, "instruction": REQUEST}),
        "metadata.json": METADATA,
    }
    task = archived_task(files=files)
    task = task.model_copy(update={"context": task.context.model_copy(update={"events": ()})})
    result = reference_judge_task(task)
    assert isinstance(result, ImportRejection)
    assert result.reason == "missing_prompt"


def test_repair_tolerates_a_missing_verifier_data_document():
    """The criteria ride as evidence when present; their absence is not fatal."""
    files = {
        "tests/judge.toml": JUDGE_TOML,
        "tests/reference.txt": REFERENCE,
        "metadata.json": METADATA,
    }
    result = reference_judge_task(archived_task(files=files))
    assert not isinstance(result, ImportRejection)


REPO = "open-athena/task-trove-laion-nemotron-gym-inverse-ifeval-v4-ed4f230d-taskcompendium-20261112"
REVISION = "bdd5f7ede9001a8e4ce2edf07f8d98402b73c96b"


def repair_row(serialized: str) -> RawRow:
    return RawRow(
        "task-trove-laion-nemotron-gym-inverse-ifeval-v4-repair-0",
        Source(dataset=REPO, revision=REVISION, row="0", importer_revision=REVISION),
        {
            "task_spec": serialized,
            "task_sha256": hashlib.sha256(serialized.encode()).hexdigest(),
            "path": "part-00000.parquet",
        },
    )


def test_reference_binding_converts_a_row_through_the_reference_repair():
    row = repair_row(archived_task().model_dump_json())
    result = reference_repair.convert(row, ConversionContext({}, FIXTURE_GRADER_ENVIRONMENT))
    assert not isinstance(result, ImportRejection)
    repaired = result.task
    assert repaired.grader.mode == "judge"
    assert repaired.grader.parameters["rubric"] == RUBRIC_REFERENCE
    assert repaired.grader.parameters["question"] == REFERENCE_QUESTION
    assert repaired.grader.environment is not None
    assert repaired.id == "task-trove-laion-nemotron-gym-inverse-ifeval-v4-repair-0"
    assert repaired.source.dataset == REPO
    assert "response.txt" not in repaired.context.events[0].content
    assert repaired.answer_type.value == "text"


def test_reference_binding_refuses_a_row_that_differs_from_its_content_hash():
    row = repair_row(archived_task().model_dump_json())
    row = RawRow(row.id, row.source, {**row.data, "task_sha256": "f" * 64})
    with pytest.raises(ValueError, match="recorded content hash"):
        reference_repair.convert(row, ConversionContext({}, FIXTURE_GRADER_ENVIRONMENT))
