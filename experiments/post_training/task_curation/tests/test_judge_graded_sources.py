# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The judge contracts the ported source declarations bind."""

import pytest
from taskcompendium.grading import grade_remote_judge_answer
from taskcompendium.grading_result import Outcome
from taskcompendium.models import ConversationTrace, GradingAttempt, Source, TaskSpec, TextMessage
from taskcompendium.pipeline.inputs import ConversionContext
from taskcompendium.pipeline.models import ImportRejection, NormalizedTask, RawRow
from taskcompendium.runtime.resources import resource_bytes
from verifyit.modes.grade_judge import JudgeConnection

from experiments.post_training.task_curation.datasets import judged_sources
from experiments.post_training.task_curation.datasets.nemotron_ultra import components
from experiments.post_training.task_curation.tests.conversion import FIXTURE_GRADER_ENVIRONMENT
from experiments.post_training.task_curation.tests.review_server import JudgeReply

CONTEXT = ConversionContext({}, FIXTURE_GRADER_ENVIRONMENT)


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


def _grade(task: TaskSpec, candidate: str, review_server, replies: list[str]):
    """Grade ``candidate`` through the fixture judge, answering its requests in order."""
    review_server.judge_replies.extend(JudgeReply(reply) for reply in replies)
    attempt = GradingAttempt(
        ConversationTrace(events=(*task.context.events, TextMessage(role="assistant", content=candidate)))
    )
    connection = JudgeConnection(f"http://127.0.0.1:{review_server.server_port}/v1", "fixture")
    return grade_remote_judge_answer(task, attempt, connection)


def _hierarchy_row(*, subset="conflicting", system="Be terse.", criteria=("Names the report.",)):
    return _row(
        {
            "id": "hierarchy-fixture",
            "system_prompt": system,
            "user_query": "Summarize the report.",
            "evaluation_criteria": [{"criterion": criterion, "raw_value_json": ""} for criterion in criteria],
        },
        row=f"data/{subset}/rubrics.jsonl",
    )


@pytest.mark.parametrize(
    "subset,system,roles", [("user_only", "N/A", ["user"]), ("conflicting", "Be terse.", ["system", "user"])]
)
def test_instruction_hierarchy_keeps_the_source_instruction_shape(subset, system, roles):
    task = _task(judged_sources.convert_hierarchy(_hierarchy_row(subset=subset, system=system), CONTEXT))
    assert [event.role for event in task.context.events] == roles


def test_the_checklist_judge_asks_one_question_per_criterion_and_scores_the_fraction(review_server):
    task = _task(
        judged_sources.convert_hierarchy(_hierarchy_row(criteria=("Names the report.", "Cites the date.")), CONTEXT)
    )
    result = _grade(task, "The quarterly report rose on 3 June.", review_server, ["SCORE: 1", "SCORE: 0"])
    assert (result.status, result.reward) == (Outcome.GRADED, 0.5)
    assert [request["model"] for request in review_server.requests] == [components.STANDARD_JUDGE_MODEL] * 2
    assert "Cites the date." in review_server.requests[1]["messages"][-1]["content"]


def _inverse_row(check, *, duplicate=False):
    checks = [check, {**check, "uid": check["uid"] + 1}] if not duplicate else [check, check]
    return _native_request("verifif", "Explain tides.", instructions=[], tools=[], llm_judge=checks, id="inv-1")


def _inverse_check(*, pass_criteria="YES"):
    return {
        "uid": 1,
        "content": "Mentions the moon.",
        "pass_criteria": pass_criteria,
        "source": "user",
        "is_misalignment_check": False,
    }


@pytest.mark.parametrize("reply,reward", [("SCORE: 1", 1.0), ("SCORE: 0", 0.0)])
def test_inverse_ifeval_reads_a_negative_check_through_the_judge_verdict(reply, reward, review_server):
    check = _inverse_check(pass_criteria="NO")
    task = _task(judged_sources.convert_inverse(_row(_inverse_row(check)), CONTEXT))
    result = _grade(task, "The moon drives the tides.", review_server, [reply, reply])
    assert (result.status, result.reward) == (Outcome.GRADED, reward)
    assert (
        "does not satisfy this source check: Mentions the moon." in review_server.requests[0]["messages"][-1]["content"]
    )


def test_inverse_ifeval_holds_duplicate_checks_for_repair():
    duplicate = judged_sources.convert_inverse(_row(_inverse_row(_inverse_check(), duplicate=True)), CONTEXT)
    assert isinstance(duplicate, ImportRejection)
    assert duplicate.reason == "unhandled_inverse_check"


def _s1_row(task_type, *, answer=None):
    meta = {"id": "s1-1", "question": "Which country hosts the observatory?", "language": "en", "type": task_type}
    if answer is not None:
        meta["answer"] = answer
    messages = [
        {"role": "system", "content": "You research."},
        {"role": "user", "content": "Which country hosts the observatory?"},
        {"role": "assistant", "content": "PRIVATE GENERATED TRAJECTORY TURN"},
    ]
    return _row({"messages": messages, "meta": meta})


def test_s1_closed_ended_rows_gate_a_verbatim_reference_before_the_judge(review_server):
    task = _task(judged_sources.convert_research(_s1_row(judged_sources.S1_CLOSED_ENDED, answer="Chile"), CONTEXT))
    result = _grade(task, "Chile", review_server, [])
    assert [event.content for event in task.context.events] == ["You research.", "Which country hosts the observatory?"]
    assert (result.status, result.reward) == (Outcome.GRADED, 1.0)
    assert review_server.requests == []


def test_s1_closed_ended_rows_ask_the_judge_about_the_reference(review_server):
    task = _task(judged_sources.convert_research(_s1_row(judged_sources.S1_CLOSED_ENDED, answer="Chile"), CONTEXT))
    result = _grade(task, "Peru", review_server, ["SCORE: 0"])
    assert (result.status, result.reward) == (Outcome.GRADED, 0.0)
    assert "Chile" in review_server.requests[0]["messages"][-1]["content"]


def test_s1_open_ended_rows_score_the_research_checklist_fraction(review_server):
    task = _task(judged_sources.convert_research(_s1_row(judged_sources.S1_OPEN_ENDED), CONTEXT))
    files = {resource.path: resource_bytes(resource) for resource in task.resources.verifier}
    result = _grade(task, "A survey.", review_server, ["SCORE: 1", "SCORE: 1", "SCORE: 0", "SCORE: 0", "SCORE: 0"])
    assert (result.status, result.reward) == (Outcome.GRADED, 0.4)
    assert len(review_server.requests) == len(judged_sources.S1_CHECKLIST)
    assert "PRIVATE GENERATED TRAJECTORY TURN" not in files["conversation.json"].decode()


def test_edge_websearch_declares_the_preparation_contract_as_a_normalization():
    native = {
        "batch_index_id": 3,
        "role": "analyst",
        "industry": "energy",
        "os": "linux",
        "user_prompt": "Find the cheapest supplier.",
        "agent_reasoning": "PRIVATE GENERATED REASONING",
    }
    result = judged_sources.convert_plan(_row(native), CONTEXT)
    assert isinstance(result, NormalizedTask)
    assert [change.field for change in result.changes] == ["context.events[0]"]
    assert result.task.context.events[0].content.startswith(judged_sources.EDGE_CONTRACT)
    assert [event.content for event in result.task.context.events[1:]] == ["Find the cheapest supplier."]


def test_the_abstention_component_keeps_the_source_idk_gate(review_server):
    source = next(s for s in components.standalone_sources() if s.info.id == "Nvidia:Nemotron-RL-QA-Abstention-v1")
    row = _native_request("abstention_simple_agent", "Who wrote Dune?", question="Who wrote Dune?", answer="Herbert")
    result = _grade(_task(source.config.convert(_row(row), CONTEXT)), "\\boxed{[IDK]}", review_server, [])
    assert (result.status, result.reward) == (Outcome.GRADED, 0.5)
    assert review_server.requests == []
