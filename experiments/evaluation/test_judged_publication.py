# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise a published SimpleQA corpus through the judge boundary."""

import csv
import json
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from taskcompendium.grader import verifyit_package
from taskcompendium.grading import grade_remote_judge_answer
from taskcompendium.grading_result import Outcome
from taskcompendium.importers.evalchemy.judge_prompts import (
    SIMPLEQA_VERIFIED_GRADER_TEMPLATE,
    financebench_spec,
    simpleqa_spec,
    simpleqa_verified_spec,
)
from taskcompendium.importers.evalchemy.multichallenge import MULTICHALLENGE_JUDGE_TEMPLATE
from taskcompendium.importers.imobench import answer_judge_spec, proof_judge_spec
from taskcompendium.models import ConversationTrace, GradingAttempt, TextMessage
from taskcompendium.submission import conversation_messages
from verifyit.modes.grade_judge import JudgeConnection
from verifyit.spec import JudgeCompletionPolicy, JudgeLengthStopPolicy, JudgeSpec

from experiments.evaluation.benchmarks.multichallenge import sources as multichallenge_sources
from experiments.evaluation.benchmarks.simpleqa import simpleqa_source, simpleqa_verified_source
from experiments.evaluation.catalog import evaluation_benchmarks
from experiments.evaluation.publication_cases import published_cases


def write_simpleqa(file, rows):
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("metadata", "problem", "answer"))
        writer.writeheader()
        writer.writerows(
            {"problem": row["question"], "answer": row["answer"], "metadata": repr(row["metadata"])} for row in rows
        )


@pytest.fixture
def judged_corpus(tmp_path, monkeypatch):
    reference = {
        "name": "SimpleQA",
        "rows": [{"question": "What is the revenue?", "answer": "$7", "evidence_text": "Revenue: $7", "metadata": {}}],
    }
    source = simpleqa_source("SimpleQA", mini=False)
    cases = published_cases(
        source,
        lambda file: write_simpleqa(file, reference["rows"]),
        tmp_path,
        monkeypatch,
    )
    return reference, cases


@pytest.fixture
def judge_http(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    state = {"response": {}, "requests": []}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            state["requests"].append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            payload = json.dumps(state["response"]).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield state, JudgeConnection(f"http://127.0.0.1:{server.server_port}/v1", "private-fixture-key")
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def judged_attempt(task, candidate):
    return GradingAttempt(
        ConversationTrace(
            events=(
                *task.context.events,
                TextMessage(role="assistant", content=candidate),
            )
        )
    )


def judge_response(name, *, reply=None, finish_reason="stop"):
    return {
        "id": "fixture-judge",
        "object": "chat.completion",
        "created": 0,
        "model": "fixture-revision",
        "choices": [
            {
                "index": 0,
                "finish_reason": finish_reason,
                "message": {
                    "role": "assistant",
                    "content": reply if reply is not None else ("CORRECT" if name == "FinanceBench" else "A"),
                },
            }
        ],
    }


def test_source_judge_grades_empty_and_exact_candidates_and_retains_model_identity(judged_corpus, judge_http):
    inputs, cases = judged_corpus
    state, connection = judge_http
    state["response"] = judge_response(inputs["name"])
    for candidate in ("", str(inputs["rows"][0]["answer"])):
        result = grade_remote_judge_answer(cases[0].task, judged_attempt(cases[0].task, candidate), connection)
        assert result.status is Outcome.GRADED
        assert result.reward == 1
        assert result.detail["requested_model"] == state["requests"][-1]["model"]
        assert result.detail["response_model"] == "fixture-revision"
    assert len(state["requests"]) == 2
    assert len(cases) == len(inputs["rows"])


def test_published_judge_keeps_malformed_labels_unscored(judged_corpus, judge_http):
    inputs, (case,) = judged_corpus
    state, connection = judge_http
    state["response"] = judge_response(inputs["name"], reply="malformed")
    result = grade_remote_judge_answer(case.task, judged_attempt(case.task, "candidate"), connection)
    assert (result.status, result.reward, result.detail["finish_reason"]) == (Outcome.INFRA_ERROR, None, "stop")
    assert len(state["requests"]) == 2


@pytest.mark.parametrize(
    "build_spec,labels",
    [
        (financebench_spec, ("CORRECT", "INCORRECT", "NOT_ATTEMPTED")),
        (simpleqa_spec, ("A", "B", "C")),
        (simpleqa_verified_spec, ("A", "B", "C")),
    ],
)
def test_stored_classifier_length_stops_are_unscored(judged_corpus, judge_http, build_spec, labels):
    _, (case,) = judged_corpus
    state, connection = judge_http
    connection = replace(connection, default_model="fixture-judge")
    # Restore the settings stored in older corpora even when the importer changes.
    spec = replace(
        build_spec("How much revenue?", "$7"),
        completion_policy=JudgeCompletionPolicy.CONTENT,
        label_scan="whole",
        max_completion_tokens=2048,
        on_length_stop=JudgeLengthStopPolicy.UNSCORED,
        incomplete_retry_tokens=0,
    )
    task = case.task.model_copy(update={"grader": verifyit_package(spec).grader})
    attempt = judged_attempt(task, "Revenue was $7.")
    for label, reward in zip(labels, (1.0, 0.0, 0.0), strict=True):
        for finish_reason in ("stop", "length"):
            state["response"] = judge_response("classification", reply=label, finish_reason=finish_reason)
            result = grade_remote_judge_answer(task, attempt, connection)
            reason = result.detail["finish_reason"]
            assert reason == finish_reason
            if finish_reason == "length":
                assert (result.status, result.reward) == (Outcome.INFRA_ERROR, None)
            else:
                assert (result.status, result.reward) == (Outcome.GRADED, reward)
    assert [request["max_completion_tokens"] for request in state["requests"]] == [2048] * 6


@pytest.mark.parametrize("benchmark", ["imo-answerbench", "imo-proofbench", "aa-lcr"])
def test_reasoning_judge_length_stops_cannot_score(judged_corpus, judge_http, benchmark):
    _, (case,) = judged_corpus
    state, connection = judge_http
    connection = replace(connection, default_model="fixture-judge")
    if benchmark == "imo-answerbench":
        spec = answer_judge_spec("Find x.", "7")
        verdict = r"\boxed{Correct}"
    elif benchmark == "imo-proofbench":
        spec = proof_judge_spec("Prove it.", "Reference proof.", "Award up to 7 points.")
        verdict = "<points>7 out of 7</points>"
    else:
        # AA-LCR parses a JSON verdict and has an existing retry budget.
        spec = JudgeSpec(
            references=("7",),
            rubric="labels",
            exact_gate=False,
            label_scan="json",
            label_field="verdict",
            prompt_template="Reference: {reference}\nCandidate: {candidate}",
            label_scores={"CORRECT": 1.0, "INCORRECT": 0.0},
            max_completion_tokens=8192,
            on_length_stop=JudgeLengthStopPolicy.RETRY_THEN_UNSCORED,
            incomplete_retry_tokens=16384,
        )
        verdict = '{"verdict":"CORRECT"}'
    task = case.task.model_copy(update={"grader": verifyit_package(spec).grader})
    attempt = judged_attempt(task, "Candidate answer.")
    state["response"] = judge_response(benchmark, reply=verdict)
    assert grade_remote_judge_answer(task, attempt, connection).reward == 1.0

    state["response"] = judge_response(benchmark, reply=verdict, finish_reason="length")
    result = grade_remote_judge_answer(task, attempt, connection)
    assert (result.status, result.reward, result.detail["finish_reason"]) == (Outcome.INFRA_ERROR, None, "length")


def test_simpleqa_verified_publishes_bare_question_and_judges_only_the_final_answer(tmp_path, monkeypatch, judge_http):
    fields = ("original_index", "problem", "answer", "topic", "answer_type", "multi_step", "requires_reasoning", "urls")

    def write_rows(file):
        with file.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerow(
                dict(zip(fields, ("3", "Who wrote it?", "Ada", "Art", "Person", "False", "False", "u"), strict=True))
            )

    (case,) = published_cases(simpleqa_verified_source(thinking=False), write_rows, tmp_path, monkeypatch)
    assert conversation_messages(case.task.context.events) == [{"role": "user", "content": "Who wrote it?"}]
    assert case.item.operation.response_selection == "final_only"
    assert case.item.groups == {"source_index": "0"}
    state, connection = judge_http
    state["response"] = judge_response("SimpleQAVerified")
    # The launcher supplies the judge deployment's default model.
    connection = replace(connection, default_model="fixture-judge")
    result = grade_remote_judge_answer(case.task, judged_attempt(case.task, "It was Ada."), connection)
    assert result.status is Outcome.GRADED
    assert result.reward == 1
    assert state["requests"][-1]["model"] == "fixture-judge"
    assert state["requests"][-1]["messages"][-1]["content"] == SIMPLEQA_VERIFIED_GRADER_TEMPLATE.format(
        question="Who wrote it?", target="Ada", predicted_answer="It was Ada."
    )


@pytest.mark.parametrize("verdict,reward", [("YES", 1), ("NO", 0)])
def test_multichallenge_replays_history_and_passes_on_the_expected_verdict(
    tmp_path, monkeypatch, judge_http, verdict, reward
):
    conversation = {"role": ["user", "assistant", "user"], "content": ["I am vegan.", "Noted!", "Suggest a dinner."]}

    def write_rows(file):
        row = {
            "question_id": "q1",
            "axis": "INFERENCE_MEMORY",
            "conversation": conversation,
            "target_question": "Is the dinner vegan?",
            "pass_criteria": "YES",
            "num_turns": 3,
        }
        pq.write_table(pa.Table.from_pylist([row]), file)

    (source,) = multichallenge_sources()
    (case,) = published_cases(source, write_rows, tmp_path, monkeypatch)
    assert conversation_messages(case.task.context.events) == [
        {"role": role, "content": content}
        for role, content in zip(conversation["role"], conversation["content"], strict=True)
    ]
    assert case.item.operation.response_selection == "final_only"
    assert case.item.groups == {"axis": "INFERENCE_MEMORY"}
    state, connection = judge_http
    state["response"] = judge_response("MultiChallenge", reply=f"The dinner has no animal products.\n{verdict}")
    connection = replace(connection, default_model="fixture-judge")
    result = grade_remote_judge_answer(case.task, judged_attempt(case.task, "Lentil curry."), connection)
    assert result.status is Outcome.GRADED
    assert result.reward == reward
    assert state["requests"][-1]["messages"] == [
        {
            "role": "user",
            "content": MULTICHALLENGE_JUDGE_TEMPLATE.format(candidate="Lentil curry.", reference="Is the dinner vegan?"),
        }
    ]


def _physics_verified_row():
    return {
        "id": "Optics/1-1",
        "domain": "Optics",
        "questions": "(a) Find f. (b) Find n.",
        "solutions": "Fixture solution.",
        "final_answers": ["f = 10 \\text{ cm}", "n = 1.5"],
        "answer_labels": ["(a)", "(b)"],
        "answer_types": ["numeric", "numeric"],
        "figures": None,
    }


def test_physics_verified_drops_figure_rows_and_judges_each_labelled_answer(tmp_path, monkeypatch, judge_http):
    row = _physics_verified_row()
    figure_row = {**row, "id": "Optics/1-2", "figures": [{"type": "image_url", "image_url": {"url": "data:,"}}]}

    def write_rows(file):
        file.write_text("".join(json.dumps(item) + "\n" for item in (row, figure_row)))

    [source] = evaluation_benchmarks()["physics-verified"].resolve()
    (case,) = published_cases(source, write_rows, tmp_path, monkeypatch)
    _, user = conversation_messages(case.task.context.events)
    assert user == {"role": "user", "content": "(a) Find f. (b) Find n."}
    state, connection = judge_http
    verdicts = {"answers": [{"correct": "yes"}, {"correct": "no"}], "confidence": 70}
    state["response"] = judge_response("PHYSICS-Verified", reply=json.dumps(verdicts))
    connection = replace(connection, default_model="fixture-judge")
    result = grade_remote_judge_answer(case.task, judged_attempt(case.task, "Answers:\n(a) 10 cm\n(b) 1.4"), connection)
    assert result.status is Outcome.GRADED
    assert result.reward == 0
    assert result.detail["partial_credit"] == 0.5
    prompt = state["requests"][-1]["messages"][-1]["content"]
    assert "[reference_answers]:\n0. label (a): f = 10 \\text{ cm}\n1. label (b): n = 1.5\n" in prompt


def test_published_physics_verified_benchmark_retries_length_stop_with_declared_budget(
    tmp_path, monkeypatch, judge_http
):
    def write_rows(file):
        file.write_text(json.dumps(_physics_verified_row()) + "\n")

    [source] = evaluation_benchmarks()["physics-verified"].resolve()
    (case,) = published_cases(source, write_rows, tmp_path, monkeypatch)
    state, connection = judge_http
    connection = replace(connection, default_model="fixture-judge")
    verdicts = {"answers": [{"correct": "yes"}], "confidence": 70}
    state["response"] = judge_response("PHYSICS-Verified", reply=json.dumps(verdicts), finish_reason="length")

    result = grade_remote_judge_answer(case.task, judged_attempt(case.task, "Answers:\n(a) 10 cm"), connection)

    assert (result.status, result.reward) == (Outcome.INFRA_ERROR, None)
    assert [request["max_completion_tokens"] for request in state["requests"]] == [32768, 65536]
