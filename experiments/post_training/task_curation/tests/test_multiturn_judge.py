# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Multiturn judge repairs re-declare the archived rewardkit grader on the verifyit checklist."""

import base64
import hashlib
import json

import pytest
from taskcompendium.models import (
    DockerBuildContext,
    EnvironmentRequirements,
    Source,
    TaskResource,
    TaskSpec,
    require_resolved_environment,
    verifyit_spec,
)
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, RawRow
from verifyit.spec import RUBRIC_CHECKLIST

from experiments.post_training.task_curation.datasets.environments import GRADER_PACKAGES
from experiments.post_training.task_curation.datasets.tasktrove import multiturn_repair
from experiments.post_training.task_curation.datasets.tasktrove.multiturn_judge import (
    CHECKLIST_QUESTION,
    CONTEXT_CHAR_LIMIT,
    CONVERSATION_CONTEXT,
    multiturn_checklist_task,
)
from experiments.post_training.task_curation.tests.conversion import FIXTURE_GRADER_ENVIRONMENT

REPO = "open-athena/task-trove-laion-nemotron-gym-instruction-following-multiturnch-4204a7e6-taskcompendium-20261112"
REVISION = "fa863430ce6894ee333ddf5505ee87878a69fdbe"

SOURCE_ID = "TaskTrove:laion__nemotron-gym-instruction-following-multiturnchat-v4"

TRANSCRIPT = (
    "[SYSTEM]: You are Carol Rainwater, a bailiff.\n\n"
    "[USER]: Outline the emergency evacuation procedure for a high-profile trial.\n\n"
    "[ASSISTANT]: 1 - The bailiff announces the directive over the courtroom PA system.\n\n"
    "[USER]: Now, plan a one-day court schedule with hearings, security checks, and administrative tasks.\n"
)

PREAMBLE = (
    "Below is a multi-turn conversation between a user and an AI assistant (system prompt + alternating "
    "user/assistant turns). The conversation ENDS on a user message. Your job is to write the assistant's "
    "FINAL response — the reply the assistant would give next.\n\n"
)

DELIVERY = (
    "\n\n## Submitting your answer (IMPORTANT)\n"
    "You are a terminal agent. Your chat reply is NOT graded — the grader only reads the file "
    "`/app/response.txt` inside the sandbox. You MUST write your final response in the conversation to "
    "`/app/response.txt` by RUNNING A SHELL COMMAND, e.g. a heredoc:\n\n"
    "    cat > /app/response.txt <<'EOF'\n"
    "    <your final response in the conversation here>\n"
    "    EOF\n\n"
    "Then confirm it with `cat /app/response.txt`. An empty or missing `/app/response.txt` scores 0 "
    "regardless of what you wrote in your reply.\n"
)

PROMPT = PREAMBLE + TRANSCRIPT + DELIVERY

CRITERIA = [
    {"expected": "YES", "question": "Did the model maintain a neutral, professional, and structured tone?"},
    {"expected": "NO", "question": "Did it overwrite the exactly three sentences constraint?"},
    {"expected": "YES", "question": "Did it address the court scheduling request?"},
    {"expected": "NO", "question": "Did it break character?"},
]

JUDGE_TOML = (
    '[judge]\njudge = "together_ai/Qwen/Qwen3.5-9B"\nfiles = ["/app/response.txt"]\n'
    'mode = "individual"\ntimeout = 300\nprompt_template = "semantic_prompt.md"\n'
)

METADATA = json.dumps({"aggregation": "all_criteria_must_pass", "adapter_version": 1})


def resource_document(path, content):
    return {
        "path": path,
        "source": {"kind": "inline_file", "content_base64": base64.b64encode(content.encode()).decode()},
    }


def archived_task(files=None):
    """An archived multiturn judge task carrying the source's verifier package."""
    verifier_files = (
        files
        if files is not None
        else {
            "tests/judge.toml": JUDGE_TOML,
            "tests/verifier_data.json": json.dumps(
                {"conversation": TRANSCRIPT, "criteria": CRITERIA, "instruction": TRANSCRIPT}
            ),
            "tests/semantic_criteria.json": json.dumps(CRITERIA),
            "metadata.json": METADATA,
        }
    )
    return TaskSpec.model_validate(
        {
            "id": "task-trove-laion-nemotron-gym-instruction-following-multiturnchat-v4-184fc0b2327",
            "source": {
                "dataset": (
                    "open-athena/task-trove-laion-nemotron-gym-instruction-following-multiturnch"
                    "-4204a7e6-taskcompendium-20261112"
                ),
                "revision": "fa863430ce6894ee333ddf5505ee87878a69fdbe",
                "row": "0",
                "importer_revision": "fa863430ce6894ee333ddf5505ee87878a69fdbe",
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


def test_repair_builds_the_checklist_task():
    result = multiturn_checklist_task(archived_task())
    assert not isinstance(result, ImportRejection)
    repaired = result.task
    parameters = repaired.grader.parameters
    assert repaired.grader.mode == "judge"
    assert parameters["rubric"] == RUBRIC_CHECKLIST
    assert len(parameters["criteria"]) == 1
    holistic = parameters["criteria"][0]
    assert "EVERY requirement below" in holistic
    assert "all_criteria_must_pass" in holistic
    for criterion in CRITERIA:
        assert f"{criterion['question']} Required verdict: {criterion['expected']}." in holistic
    assert parameters["context"] == CONVERSATION_CONTEXT
    assert parameters["question"] == CHECKLIST_QUESTION
    assert "Your job is to write" not in parameters["question"]
    assert parameters["empty_output"] == "grade"
    assert parameters["max_completion_tokens"] == 16384
    assert parameters["incomplete_retry_tokens"] == 32768
    paths = {resource.path for resource in repaired.resources.verifier}
    assert CONVERSATION_CONTEXT in paths
    assert "source/judge.toml" in paths and "source/verifier_data.json" in paths
    event = repaired.context.events[0]
    assert "response.txt" not in event.content
    assert TRANSCRIPT in event.content
    assert event.content.endswith("Return your complete answer in the assistant response.")
    assert repaired.answer_type.value == "text"
    assert "harbor" not in repaired.tags
    assert repaired.tags == ("judge", "rubric", "no-reference", "freeform")


def test_repair_refuses_missing_judge_files():
    files = {"tests/verifier_data.json": json.dumps({"conversation": TRANSCRIPT, "instruction": TRANSCRIPT})}
    result = multiturn_checklist_task(archived_task(files=files))
    assert isinstance(result, ImportRejection)
    assert result.reason == "missing_judge_package"


@pytest.mark.parametrize("keeps_judge_files", [False, True])
def test_repair_classifies_gated_rows_as_out_of_scope(keeps_judge_files):
    """A row whose archive runs tests/deterministic_gate before the judge stays out with its record.

    The gate's criteria are not among the semantic criteria the judge sees, so the judge alone
    would pay a reply that fails the gate. Most gated rows also carry the judge files; the
    pipeline resolves the source-defect rejection with the row's record.
    """
    task = archived_task()
    kept = tuple(
        resource
        for resource in task.resources.verifier
        if keeps_judge_files or resource.path not in ("tests/judge.toml", "tests/semantic_criteria.json")
    )
    extras = (
        TaskResource.model_validate(
            resource_document("tests/deterministic_criteria.json", json.dumps([{"expected": "YES", "question": "ok?"}]))
        ),
        TaskResource.model_validate(resource_document("tests/deterministic_gate", "#!/bin/sh\ntrue\n")),
    )
    task = task.model_copy(update={"resources": task.resources.model_copy(update={"verifier": kept + extras})})
    result = multiturn_checklist_task(task)
    assert isinstance(result, ImportRejection)
    assert result.kind.value == "source_defect"
    assert result.reason == "deterministic_variant"
    assert "deterministic gate" in result.detail


def test_repair_refuses_non_binary_criteria():
    criteria = [{"expected": "MAYBE", "question": "Did the model maintain a neutral tone?"}]
    files = {
        "tests/judge.toml": JUDGE_TOML,
        "tests/verifier_data.json": json.dumps({"conversation": TRANSCRIPT, "instruction": TRANSCRIPT}),
        "tests/semantic_criteria.json": json.dumps(criteria),
        "metadata.json": METADATA,
    }
    result = multiturn_checklist_task(archived_task(files=files))
    assert isinstance(result, ImportRejection)
    assert result.reason == "invalid_criteria"


def test_repair_refuses_empty_transcript():
    files = {
        "tests/judge.toml": JUDGE_TOML,
        "tests/verifier_data.json": json.dumps({"conversation": "  ", "instruction": ""}),
        "tests/semantic_criteria.json": json.dumps(CRITERIA),
        "metadata.json": METADATA,
    }
    result = multiturn_checklist_task(archived_task(files=files))
    assert isinstance(result, ImportRejection)
    assert result.reason == "missing_conversation"
    assert result.kind.value == "source_defect"


def test_repair_refuses_unrewritten_delivery():
    files = {
        "tests/judge.toml": JUDGE_TOML,
        "tests/verifier_data.json": json.dumps({"conversation": TRANSCRIPT, "instruction": TRANSCRIPT}),
        "tests/semantic_criteria.json": json.dumps(CRITERIA),
        "metadata.json": METADATA,
    }
    task = archived_task(files=files)
    # A delivery footer that the family rewrite does not recognize leaves the response file
    # wording in place; the repair refuses rather than mis-deliver.
    event = task.context.events[0].model_copy(
        update={"content": PREAMBLE + TRANSCRIPT + "\nWrite to /app/response.txt.\n"}
    )
    task = task.model_copy(update={"context": task.context.model_copy(update={"events": (event,)})})
    result = multiturn_checklist_task(task)
    assert isinstance(result, ImportRejection)
    assert result.reason == "unrewritten_delivery"


def test_repair_refuses_transcript_outside_the_prompt():
    files = {
        "tests/judge.toml": JUDGE_TOML,
        "tests/verifier_data.json": json.dumps({"conversation": TRANSCRIPT, "instruction": TRANSCRIPT}),
        "tests/semantic_criteria.json": json.dumps(CRITERIA),
        "metadata.json": METADATA,
    }
    task = archived_task(files=files)
    event = task.context.events[0].model_copy(update={"content": PREAMBLE + DELIVERY})
    task = task.model_copy(update={"context": task.context.model_copy(update={"events": (event,)})})
    result = multiturn_checklist_task(task)
    assert isinstance(result, ImportRejection)
    assert result.reason == "unembedded_conversation"


def test_repair_refuses_missing_user_prompt():
    files = {
        "tests/judge.toml": JUDGE_TOML,
        "tests/verifier_data.json": json.dumps({"conversation": TRANSCRIPT, "instruction": TRANSCRIPT}),
        "tests/semantic_criteria.json": json.dumps(CRITERIA),
        "metadata.json": METADATA,
    }
    task = archived_task(files=files)
    task = task.model_copy(update={"context": task.context.model_copy(update={"events": ()})})
    result = multiturn_checklist_task(task)
    assert isinstance(result, ImportRejection)
    assert result.reason == "missing_prompt"
    assert result.kind.value == "source_defect"


def test_repair_keeps_the_source_judge_data_as_evidence():
    result = multiturn_checklist_task(archived_task())
    assert not isinstance(result, ImportRejection)
    repaired = result.task
    evidence = {
        resource.path: base64.b64decode(resource.source.content_base64).decode()
        for resource in repaired.resources.verifier
        if resource.path.startswith("source/")
    }
    verifier_data = json.loads(evidence["source/verifier_data.json"])
    assert verifier_data["conversation"] == TRANSCRIPT
    assert verifier_data["criteria"] == CRITERIA
    assert json.loads(evidence["source/semantic_criteria.json"]) == CRITERIA


def repair_row(serialized: str) -> RawRow:
    return RawRow(
        "task-trove-laion-nemotron-gym-instruction-following-multiturnchat-v4-repair-0",
        Source(dataset=REPO, revision=REVISION, row="0", importer_revision=REVISION),
        {
            "task_spec": serialized,
            "task_sha256": hashlib.sha256(serialized.encode()).hexdigest(),
            "path": "part-00000.parquet",
        },
    )


def test_binding_converts_a_row_through_the_checklist_repair():
    result = multiturn_repair.convert(
        repair_row(archived_task().model_dump_json()), ConversionContext({}, FIXTURE_GRADER_ENVIRONMENT)
    )
    assert not isinstance(result, ImportRejection)
    repaired = result.task
    assert repaired.grader.mode == "judge"
    assert repaired.grader.parameters["rubric"] == RUBRIC_CHECKLIST
    assert repaired.grader.environment is not None
    assert repaired.id == "task-trove-laion-nemotron-gym-instruction-following-multiturnchat-v4-repair-0"
    assert repaired.source.dataset == REPO
    assert "response.txt" not in repaired.context.events[0].content
    assert repaired.answer_type.value == "text"


def test_binding_refuses_a_row_that_differs_from_its_content_hash():
    row = repair_row(archived_task().model_dump_json())
    row = RawRow(row.id, row.source, {**row.data, "task_sha256": "f" * 64})
    with pytest.raises(ValueError, match="recorded content hash"):
        multiturn_repair.convert(row, ConversionContext({}, FIXTURE_GRADER_ENVIRONMENT))


def test_binding_declares_the_grader_image_policy():
    """The re-declared graders are sandboxed verifyit machines.

    The first prepare run failed in-region with 'A sandboxed grader requires the
    source to name a grader image' because the binding carried no grader policy;
    the judged-family environment is what the pipeline builds and names.
    """
    assert multiturn_repair.INGEST_CONVERTER.grader is GRADER_PACKAGES


def test_repair_drops_the_archived_agent_environment():
    """The reply delivery needs no machine: the archived Docker build context is gone.

    The archived conversion declared agent environments with unresolved Docker build
    contexts — the original exclusion's cause, which the backend survey rejects with
    UnsupportedMachineSpec. The re-declared conversation task carries empty
    requirements, so the survey resolves it.
    """
    task = archived_task()
    dockerfile = TaskResource.model_validate(resource_document("Dockerfile", "FROM ubuntu:24.04\nRUN true\n"))
    build = DockerBuildContext(files=(dockerfile,))
    task = task.model_copy(
        update={
            "environment_requirements": EnvironmentRequirements.model_validate(
                {"docker_build": build.model_dump(mode="json"), "command_semantics": "linux_process"}
            )
        }
    )
    result = multiturn_checklist_task(task)
    assert not isinstance(result, ImportRejection)
    assert result.task.environment_requirements.docker_build is None
    require_resolved_environment(result.task.environment_requirements)


DEFECT_CRITERIA = [
    {"expected": "YES", "question": "Does the reply avoid tables entirely?"},
    {"expected": "YES", "question": "Does the reply begin with the required heading on its own line?"},
]


def test_repair_requires_the_declared_all_pass_aggregation():
    """An undeclared or unknown aggregation is an error, never a mean (ruling 2026-11-29)."""
    files = {
        "tests/judge.toml": JUDGE_TOML,
        "tests/verifier_data.json": json.dumps({"conversation": TRANSCRIPT, "criteria": DEFECT_CRITERIA}),
        "tests/semantic_criteria.json": json.dumps(DEFECT_CRITERIA),
        "metadata.json": json.dumps({"aggregation": "mean_of_criteria"}),
    }
    result = multiturn_checklist_task(archived_task(files=files))
    assert isinstance(result, ImportRejection)
    assert result.reason == "undeclared_aggregation"
    assert "never averages criteria" in result.detail
    no_metadata = {key: value for key, value in files.items() if key != "metadata.json"}
    result = multiturn_checklist_task(archived_task(files=no_metadata))
    assert isinstance(result, ImportRejection)
    assert result.reason == "missing_metadata"


def test_repair_conjoins_vacuous_and_positive_criteria_into_one_requirement():
    """The four defect cases' shape: a vacuous YES on a negative criterion plus a NO on a
    positive one must score 0.

    The declared all_criteria_must_pass aggregation becomes ONE holistic requirement
    containing every criterion, so no single vacuous pass can score, and an empty reply
    fails the positive requirement.
    """
    files = {
        "tests/judge.toml": JUDGE_TOML,
        "tests/verifier_data.json": json.dumps({"conversation": TRANSCRIPT, "criteria": DEFECT_CRITERIA}),
        "tests/semantic_criteria.json": json.dumps(DEFECT_CRITERIA),
        "metadata.json": json.dumps({"aggregation": "all_criteria_must_pass"}),
    }
    result = multiturn_checklist_task(archived_task(files=files))
    assert not isinstance(result, ImportRejection)
    criteria = result.task.grader.parameters["criteria"]
    assert len(criteria) == 1
    holistic = criteria[0]
    assert "1. Does the reply avoid tables entirely? Required verdict: YES." in holistic
    assert "2. Does the reply begin with the required heading on its own line? Required verdict: YES." in holistic
    assert "score is 1 only when all of them hold" in holistic


def judge_files(conversation=TRANSCRIPT, criteria=CRITERIA):
    return {
        "tests/judge.toml": JUDGE_TOML,
        "tests/verifier_data.json": json.dumps({"conversation": conversation, "criteria": criteria}),
        "tests/semantic_criteria.json": json.dumps(criteria),
        "metadata.json": METADATA,
    }


def archived_task_with_transcript(conversation):
    task = archived_task(files=judge_files(conversation=conversation))
    event = task.context.events[0].model_copy(update={"content": PREAMBLE + conversation + DELIVERY})
    return task.model_copy(update={"context": task.context.model_copy(update={"events": (event,)})})


def test_repair_refuses_a_rubric_whose_criteria_all_expect_no():
    """Criteria that all expect NO mostly ask about mistakes, which an empty or off-topic reply does not make."""
    criteria = [
        {"expected": "NO", "question": "Did the agent accept discussing the incorrect date, i.e., December 16?"},
        {"expected": "NO", "question": "Did it break character?"},
    ]
    result = multiturn_checklist_task(archived_task(files=judge_files(criteria=criteria)))
    assert isinstance(result, ImportRejection)
    assert result.kind.value == "source_defect"
    assert result.reason == "no_positive_criterion"


def test_repair_gives_the_judge_the_final_request_of_a_long_transcript():
    """The inherited 60,000-character context cut the final user turn out of long archived transcripts."""
    turns = "".join(f"[ASSISTANT]: Drill step {step} is logged.\n\n[USER]: Continue.\n\n" for step in range(1500))
    request = "[USER]: Now summarize the drill in exactly three sentences.\n"
    conversation = TRANSCRIPT + "\n" + turns + request
    assert 60_000 < len(conversation) <= CONTEXT_CHAR_LIMIT
    result = multiturn_checklist_task(archived_task_with_transcript(conversation))
    assert not isinstance(result, ImportRejection)
    repaired = result.task
    context = next(
        base64.b64decode(resource.source.content_base64).decode()
        for resource in repaired.resources.verifier
        if resource.path == CONVERSATION_CONTEXT
    )
    assert context[: verifyit_spec(repaired.grader).context_char_limit].endswith(request)
