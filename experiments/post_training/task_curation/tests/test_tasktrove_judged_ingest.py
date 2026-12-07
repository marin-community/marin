# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The judged TaskTrove intake binding replays the judged recipe's conversion.

The tests bind the archive unpack, the substituted served judge, the retained
identity and provenance, the declared execution limits and the no-oracle control
shape on one synthetic archived row per source.
"""

import io
import json
import tarfile

import pytest
from taskcompendium.models import AnswerType, EnvironmentRequirements, Source, TextMessage
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportFailureKind, ImportRejection, NormalizedTask, RawRow

from experiments.post_training.task_curation.datasets.tasktrove.glaive_ingest import (
    INGEST_CONVERTER as GLAIVE_CONVERTER,
)
from experiments.post_training.task_curation.datasets.tasktrove.judged import REWRITE_REASON
from experiments.post_training.task_curation.datasets.tasktrove.judged_ingest import judged_ingest_binding
from experiments.post_training.task_curation.datasets.tasktrove.tezos_ingest import (
    INGEST_CONVERTER as TEZOS_CONVERTER,
)

TASKTROVE_REVISION = "02923004846e4e73862c20962f823a6d05100e7a"

INSTRUCTION = (
    "I'm working with 3D matplotlib in Python and trying to rotate the z-label so the text reads "
    "from bottom to top. Here is the code I use:\n\n"
    "```python\nax.set_zlabel('label', rotation=90)\n```\n\n"
    "The label always reads top to bottom. Is there a workaround?\n\n"
    "After you have completed your analysis and formulated your answer, you MUST write your final, "
    "comprehensive response into a file named 'response.txt' in the current directory.\n\n"
    "## Submitting your answer (IMPORTANT)\n"
    "You are a terminal agent. Your chat reply is NOT graded — the grader only reads the file "
    "`response.txt` in the current directory (`/app`).\n\n"
    "An empty or missing `response.txt` scores 0.\n"
)

VERIFIER_DATA = {
    "instruction": INSTRUCTION,
    "rubric": [
        {"id": "correctness", "criteria": "The code is technically correct and would work for the described problem."},
        {"id": "completeness", "criteria": "It fully answers the question with working code."},
        {"id": "clarity", "criteria": "It explains the solution clearly enough to apply."},
        {"id": "relevance", "criteria": "It targets the exact problem and constraints the user described."},
    ],
    "judge_system_prompt": (
        "You are an impartial senior software engineer grading a response to a coding assistance "
        "question (Glaive code-assistant: a self-contained programming question)."
    ),
}

JUDGE_TOML = b"""[judge]
judge = "openai/gpt-4o-mini"
files = ["/app/response.txt"]
mode = "batched"
timeout = 300

[[criterion]]
name = "reward"
description = "Score 0.0 when the response does not satisfy the task and 1.0 when it fully satisfies it."
"""

TASK_TOML = b"""version = "1.0"

[verifier]
timeout_sec = 600.0

[agent]
timeout_sec = 900.0

[environment]
build_timeout_sec = 600.0
cpus = 1
memory_mb = 4096
storage_mb = 20480
"""


def archive_row(name: str, *, with_judge_data: bool = True) -> RawRow:
    """One archived Harbor task row in the TaskTrove parquet's shape."""
    files = {
        "instruction.md": INSTRUCTION.encode(),
        "task.toml": TASK_TOML,
        "environment/Dockerfile": b"FROM python:3.11-slim-bookworm\nWORKDIR /app\n",
        "tests/test.sh": b"#!/bin/bash\nexit 0\n",
        "tests/judge.toml": JUDGE_TOML,
    }
    if with_judge_data:
        files["tests/verifier_data.json"] = json.dumps(VERIFIER_DATA).encode()
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as archive:
        for path, payload in files.items():
            info = tarfile.TarInfo(path)
            info.size = len(payload)
            archive.addfile(info, io.BytesIO(payload))
    return RawRow(
        id=f"tasktrove-glaive_code-{name}",
        source=Source(
            dataset="open-thoughts/TaskTrove",
            revision=TASKTROVE_REVISION,
            row=name,
            importer_revision="test",
        ),
        data={"path": name, "task_binary": stream.getvalue()},
    )


def convert(row: RawRow, binding) -> NormalizedTask | ImportRejection:
    return binding.convert(row, ConversionContext({}, None))


@pytest.mark.parametrize("binding", [GLAIVE_CONVERTER, TEZOS_CONVERTER])
def test_binding_converts_an_archived_judged_row(binding):
    result = convert(archive_row("row-0001"), binding)
    assert isinstance(result, NormalizedTask)
    task = result.task
    # the pipeline's supplied identity and provenance are retained verbatim
    assert task.id == "tasktrove-glaive_code-row-0001"
    assert task.source.dataset == "open-thoughts/TaskTrove"
    assert task.source.revision == TASKTROVE_REVISION
    # a reply-only conversation task: the answer rides the assistant response
    assert task.answer_type is AnswerType.TEXT
    assert task.environment_requirements == EnvironmentRequirements()
    # the re-declared served substitute judge grades the reply, with the source's
    # criterion list as its reference payload
    assert task.grader.kind == "verifyit"
    assert task.grader.environment is None
    assert task.grader.parameters["model"] == "zai-org/GLM-5.3-Flash"
    references = task.grader.parameters["references"]
    assert isinstance(references, list) and references
    payload = references[0]
    assert isinstance(payload, str)
    criteria = json.loads(payload)
    assert [entry["id"] for entry in criteria] == ["correctness", "completeness", "clarity", "relevance"]
    # the response-file delivery wording is rewritten to the reply convention
    prompt = task.context.events[0]
    assert isinstance(prompt, TextMessage)
    assert "response.txt" not in prompt.content
    assert "Return your complete answer in the assistant response." in prompt.content
    assert {change.field for change in result.changes} == {"instruction"}
    assert result.changes[0].reason == REWRITE_REASON
    # the archived evidence rides beside the grader; the package carries the judge inputs
    oracle_paths = {resource.path for resource in task.resources.oracle}
    assert oracle_paths == {"instruction.md", "task.toml", "environment/Dockerfile"}
    verifier_paths = {resource.path for resource in task.resources.verifier}
    assert {"source/judge.toml", "source/verifier_data.json"} <= verifier_paths
    # the source's declared execution limits are lifted from task.toml
    limits = task.execution_requirements
    assert limits is not None
    assert limits.cpus == 1 and limits.memory_mb == 4096 and limits.storage_mb == 20480
    assert limits.agent_timeout_sec == 900 and limits.verifier_timeout_sec == 600


@pytest.mark.parametrize("binding", [GLAIVE_CONVERTER, TEZOS_CONVERTER])
def test_binding_refuses_a_row_without_its_judge_data(binding):
    result = convert(archive_row("row-0002", with_judge_data=False), binding)
    assert isinstance(result, ImportRejection)
    assert result.kind is ImportFailureKind.UNSUPPORTED
    assert result.reason == "missing_judge_data"


def test_binding_refuses_a_config_outside_the_substitution_ruling():
    with pytest.raises(AssertionError):
        judged_ingest_binding("tasktrove-codereview")
