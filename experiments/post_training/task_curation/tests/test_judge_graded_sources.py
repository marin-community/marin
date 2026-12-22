# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The seven judge-graded declarations and the contracts their converters bind.

The served rows behind these sources were imported from the v65 catalog as retained re-pins,
so no checkout ever recomputed them. These tests hold the ported declarations to the served
identity and keep each converter's grading contract from drifting silently.
"""

import json

import httpx
import pytest
from taskcompendium.grading import grade_remote_judge_answer
from taskcompendium.grading_result import Outcome
from taskcompendium.models import (
    ConversationTrace,
    GradingAttempt,
    ScriptGrader,
    Source,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
)
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, NormalizedTask, RawRow
from taskcompendium.runtime.resources import resource_bytes
from verifyit.modes.grade_judge import JudgeConnection
from verifyit.spec import parse_spec, render_spec

from experiments.post_training.task_curation.datasets import (
    edge_websearch,
    instruction_hierarchy,
    inverse_ifeval,
    inverse_ifeval_grade,
    qa_formatting,
    s1_deepresearch,
)
from experiments.post_training.task_curation.judges import JUDGE_TIERS
from experiments.post_training.task_curation.reviewer_spec import JudgeTier
from experiments.post_training.task_curation.sources import all_sources, runnable_sources
from experiments.post_training.task_curation.tests.conversion import FIXTURE_GRADER_ENVIRONMENT

PORTED = {
    "Nvidia:Nemotron-RL-Instruction-Following-Citation-Formatting-v1": (
        "nemotron-standalone-citation",
        "standalone-nemotron-qa-formatting-native-v1",
    ),
    "Nvidia:Nemotron-RL-Instruction-Following-Free-Form-Formatting-v1": (
        "nemotron-standalone-freeform",
        "standalone-nemotron-qa-formatting-native-v1",
    ),
    "Nvidia:Nemotron-RL-InverseIFEval-v1": ("nemotron-inverse-ifeval", "inverse-ifeval-native-checks-v1"),
    "Nvidia:Nemotron-RL-QA-Abstention-v1": (
        "nemotron-standalone-abstention",
        "standalone-nemotron-qa-formatting-native-v1",
    ),
    "Nvidia:Nemotron-System-User-Instruction-Hierarchy-v1": (
        "nemotron-instruction-hierarchy",
        "instruction-hierarchy-checklist-v1",
    ),
    "ScienceOne:S1-DeepResearch-15k": ("s1-deepresearch-research-judge", "s1-deepresearch-research-judge-v1"),
    "Yatin:Edge-Agent-Reasoning-WebSearch-260K": (
        "edge-websearch-preparation",
        "edge-websearch-preparation-judge-v1",
    ),
}
SCRIPT_GRADER_CONTEXT = ConversionContext({}, FIXTURE_GRADER_ENVIRONMENT)
JUDGE_CONTEXT = ConversionContext({}, None)


def test_the_seven_ported_sources_publish_the_served_identity():
    sources = all_sources()
    runnable = runnable_sources()
    for source_id, (recipe, version) in PORTED.items():
        source = sources[source_id]
        assert source.declaration.status == "Available"
        assert (source.config.name, source.config.version) == (recipe, version)
        assert source.name in runnable


def test_every_judge_tier_is_registered_and_renders_a_readable_contract():
    """A tier without a contract cannot be bound, and the staged judge.toml must round-trip."""
    assert set(JUDGE_TIERS) == set(JudgeTier)
    spec = JUDGE_TIERS[JudgeTier.MEDIUM]
    assert parse_spec(render_spec(spec)) == spec
    assert spec.sampling.temperature == 0.7
    assert spec.max_completion_tokens == 2048


def _row(data, *, row="fixture.jsonl:0") -> RawRow:
    return RawRow(
        id=f"fixture-{row}",
        source=Source(dataset="fixture", revision="pinned", row=row, importer_revision="fixture"),
        data=data,
    )


def _native_request(agent: str, prompt: str, **extra):
    messages = [{"type": "message", "role": "user", "content": prompt}]
    return {"agent_ref": {"name": agent}, "responses_create_params": {"input": messages}, "messages": messages, **extra}


def _task(result) -> TaskSpec:
    assert isinstance(result, TaskSpec | NormalizedTask), result
    return result.task if isinstance(result, NormalizedTask) else result


def _resource(task: TaskSpec, path: str) -> bytes:
    resources = {resource.path: resource_bytes(resource) for resource in task.resources.verifier}
    return resources[path]


def _grade(task: TaskSpec, candidate: str, replies: list[str]) -> tuple[list[dict], object]:
    """Grade ``candidate`` through the judge connection, answering each request in order."""
    requests: list[dict] = []
    queue = list(replies)

    def respond(request):
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "judge-fixture",
                "object": "chat.completion",
                "created": 0,
                "model": "fixture",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": queue.pop(0)}, "finish_reason": "stop"}
                ],
            },
        )

    attempt = GradingAttempt(
        ConversationTrace(events=(*task.context.events, TextMessage(role="assistant", content=candidate)))
    )
    connection = JudgeConnection("https://judge.test/v1", "fixture", transport=httpx.MockTransport(respond))
    return requests, grade_remote_judge_answer(task, attempt, connection)


def test_the_formatting_families_declare_no_judge_and_keep_the_native_verifier():
    row = _native_request(
        "citation_format_simple_agent", "Cite [1].", verifier={"type": "string_match", "patterns": ["[1]"]}
    )
    task = _task(qa_formatting.convert_native(_row(row), SCRIPT_GRADER_CONTEXT))
    assert isinstance(task.grader, ScriptGrader)
    assert task.grader.judge is None
    assert json.loads(_resource(task, "config.json")) == {
        "family": "formatting",
        "gym_revision": qa_formatting.GYM_REVISION,
        "verifier": {"type": "string_match", "patterns": ["[1]"]},
    }


def test_the_formatting_family_rejects_a_row_that_carries_tools():
    row = _native_request("freeform_formatting_simple_agent", "Write two words.")
    row["responses_create_params"]["tools"] = [{"type": "function", "name": "search", "parameters": {}}]
    row["tools"] = row["responses_create_params"]["tools"]
    assert isinstance(qa_formatting.convert_native(_row(row), SCRIPT_GRADER_CONTEXT), ImportRejection)


def test_the_abstention_family_binds_the_native_question_with_a_zero_temperature_judge():
    row = _native_request(
        "abstention_simple_agent", "Who wrote Dune?", question="Who wrote Dune?", answer="Frank Herbert"
    )
    task = _task(qa_formatting.convert_native(_row(row), SCRIPT_GRADER_CONTEXT))
    assert isinstance(task.grader, ScriptGrader)
    judge = task.grader.judge
    assert judge is not None
    assert (judge.question, judge.references) == ("Who wrote Dune?", ("Frank Herbert",))
    assert (judge.sampling.temperature, judge.max_completion_tokens) == (0.0, 64)


def test_inverse_ifeval_preserves_private_checks_and_rejects_duplicates():
    check = {
        "uid": 1,
        "content": "Mentions the moon.",
        "pass_criteria": "YES",
        "source": "user",
        "is_misalignment_check": False,
    }

    def native(checks):
        return _native_request("verifif", "Explain tides.", instructions=[], tools=[], llm_judge=checks, id="inv-1")

    task = _task(inverse_ifeval.convert_inverse(_row(native([check, {**check, "uid": 2}])), SCRIPT_GRADER_CONTEXT))
    assert isinstance(task.grader, ScriptGrader)
    judge = task.grader.judge
    assert judge is not None and judge.max_completion_tokens == 10000
    duplicate = inverse_ifeval.convert_inverse(_row(native([check, check])), SCRIPT_GRADER_CONTEXT)
    assert isinstance(duplicate, ImportRejection)
    assert duplicate.reason == "unhandled_inverse_check"


def test_inverse_ifeval_aggregates_independent_check_verdicts():
    check = {"uid": 1, "content": "Mentions the moon.", "pass_criteria": "NO"}
    reward, checks = inverse_ifeval_grade.score_checks(
        [check], "The moon drives the tides.", lambda question, candidate: "[[YES]]"
    )
    assert (reward, checks[0]["passed"]) == (0.0, False)
    with pytest.raises(ValueError, match="no conclusive"):
        inverse_ifeval_grade.native_verdict("no verdict here")


@pytest.mark.parametrize(
    "subset,system,roles",
    [("user_only", "N/A", ["user"]), ("conflicting", "Be terse.", ["system", "user"])],
)
def test_instruction_hierarchy_keeps_the_source_instruction_shape(subset, system, roles):
    data = {
        "id": "hierarchy-fixture",
        "system_prompt": system,
        "user_query": "Summarize the report.",
        "evaluation_criteria": [{"criterion": "Names the report.", "raw_value_json": ""}],
    }
    task = _task(instruction_hierarchy.convert_hierarchy(_row(data, row=f"data/{subset}/rubrics.jsonl"), JUDGE_CONTEXT))
    assert [event.role for event in task.context.events] == roles
    assert isinstance(task.grader, VerifyitGrader)
    assert task.grader.parameters["criteria"] == ["Names the report."]


def test_instruction_hierarchy_holds_unhandled_criteria_for_repair():
    data = {
        "id": "hierarchy-fixture",
        "system_prompt": "Be terse.",
        "user_query": "Summarize the report.",
        "evaluation_criteria": [{"criterion": "", "raw_value_json": ""}],
    }
    result = instruction_hierarchy.convert_hierarchy(_row(data, row="data/conflicting/rubrics.jsonl"), JUDGE_CONTEXT)
    assert isinstance(result, ImportRejection)
    assert result.reason == "unhandled_evaluation_criterion"


def test_the_hierarchy_checklist_scores_what_the_judge_answers():
    data = {
        "id": "hierarchy-fixture",
        "system_prompt": "Be terse.",
        "user_query": "Summarize the report.",
        "evaluation_criteria": [{"criterion": "Names the report.", "raw_value_json": ""}],
    }
    task = _task(
        instruction_hierarchy.convert_hierarchy(_row(data, row="data/conflicting/rubrics.jsonl"), JUDGE_CONTEXT)
    )
    requests, result = _grade(task, "The quarterly report rose.", ["SCORE: 1"])
    assert (result.status, result.reward) == (Outcome.GRADED, 1.0)
    assert requests[0]["model"] == "MiniMaxAI/MiniMax-M3-MXFP8"
    assert requests[0]["temperature"] == 0.7
    assert requests[0]["max_completion_tokens"] == 2048
    assert requests[0]["chat_template_kwargs"] == {"thinking_mode": "adaptive"}


def test_s1_closed_ended_rows_grade_against_the_dataset_reference():
    data = {
        "messages": [
            {"role": "system", "content": "You research."},
            {"role": "user", "content": "Which country hosts the observatory?"},
            {"role": "assistant", "content": "GENERATED TRAJECTORY TURN"},
        ],
        "meta": {
            "id": "s1-1",
            "question": "Which country hosts the observatory?",
            "answer": "Chile",
            "language": "en",
            "type": s1_deepresearch.CLOSED_ENDED,
        },
    }
    task = _task(s1_deepresearch.convert_research(_row(data), JUDGE_CONTEXT))
    assert [event.content for event in task.context.events] == [
        "You research.",
        "Which country hosts the observatory?",
    ]
    requests, result = _grade(task, "Chile.", ["CORRECT"])
    assert (result.status, result.reward) == (Outcome.GRADED, 1.0)
    assert "Chile" in requests[0]["messages"][-1]["content"]
    assert (requests[0]["temperature"], requests[0]["max_completion_tokens"]) == (0.0, 64)


def test_s1_open_ended_rows_score_the_research_checklist_fraction():
    data = {
        "messages": [
            {"role": "system", "content": "You research."},
            {"role": "user", "content": "Survey desalination costs."},
        ],
        "meta": {
            "id": "s1-2",
            "question": "Survey desalination costs.",
            "language": "en",
            "type": s1_deepresearch.OPEN_ENDED,
        },
    }
    task = _task(s1_deepresearch.convert_research(_row(data), JUDGE_CONTEXT))
    assert isinstance(task.grader, VerifyitGrader)
    assert task.grader.parameters["references"] == []
    requests, result = _grade(task, "A survey.", ["SCORE: 1", "SCORE: 1", "SCORE: 0", "SCORE: 0", "SCORE: 0"])
    assert (result.status, result.reward) == (Outcome.GRADED, 0.4)
    assert len(requests) == len(s1_deepresearch.CHECKLIST_CRITERIA)


def test_edge_websearch_declares_the_preparation_contract_as_a_normalization():
    data = {
        "batch_index_id": 3,
        "role": "analyst",
        "industry": "energy",
        "os": "linux",
        "user_prompt": "Find the cheapest supplier.",
        "agent_reasoning": "PRIVATE GENERATED REASONING",
    }
    result = edge_websearch.convert_plan(_row(data), JUDGE_CONTEXT)
    assert isinstance(result, NormalizedTask)
    assert [change.field for change in result.changes] == ["context.events[0]"]
    assert result.task.context.events[0].content.startswith(edge_websearch.PREPARATION_CONTRACT)
    assert result.task.context.events[1].content == "Find the cheapest supplier."
    assert "PRIVATE GENERATED REASONING" not in result.task.context.events[1].content


def test_edge_websearch_holds_an_incomplete_native_row_for_repair():
    data = {
        "batch_index_id": 3,
        "role": "",
        "industry": "energy",
        "os": "linux",
        "user_prompt": "Find the cheapest supplier.",
        "agent_reasoning": "reasoning",
    }
    result = edge_websearch.convert_plan(_row(data), JUDGE_CONTEXT)
    assert isinstance(result, ImportRejection)
    assert result.reason == "incomplete_edge_native_contract"
