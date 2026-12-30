# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior contracts for the pinned SFT content reviewer and its QC record."""

import json
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from finestore.rl.curation import Verdict
from finestore.sft_qc import (
    SFT_QC_CHECKS,
    SFT_QC_PANEL_SIZE,
    SftConversation,
    SftPiiKind,
    SftPiiScan,
    SftQcCheck,
    panel_sha256,
    pii_scan,
)
from marin.datakit.sft_qc import (
    SFT_QC_JUDGE_MODEL,
    SFT_QC_JUDGE_SPEC,
    SFT_QC_JUDGE_SPEC_ID,
    SFT_QC_SYSTEM_PROMPT,
    ServeSftQcJudge,
    SftQcJudgment,
    sft_qc_judge_spec_id,
    sft_qc_record,
)
from verifyit.judge_contract import validate_judge_spec
from verifyit.modes.grade_judge import JudgeConnection

PINNED_SPEC_ID = "e99f1ad2864f42a2f8c225a6deeb5fce007a776f15b24faf74e0173a499c6527"
"""The reviewer id this template hashes to; editing the rubric must mint a new one."""


class _JudgeHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        server: _JudgeServer = self.server  # pyrefly: ignore[bad-assignment]
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        server.requests.append(request)
        reply = server.replies[len(server.requests) - 1] if server.replies else server.reply
        status_code = (
            server.status_codes[len(server.requests) - 1]
            if server.status_codes is not None and len(server.requests) <= len(server.status_codes)
            else server.status_code
        )
        body = json.dumps(
            {
                "id": "chatcmpl-fixture",
                "object": "chat.completion",
                "created": 0,
                "model": request["model"],
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
            }
        ).encode()
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, _format: str, *_args: object) -> None:
        pass


class _JudgeServer(ThreadingHTTPServer):
    requests: list[dict]
    reply: str
    replies: list[str] | None
    status_code: int
    status_codes: list[int] | None


@pytest.fixture
def judge_server():
    server = _JudgeServer(("127.0.0.1", 0), _JudgeHandler)
    server.requests = []
    server.status_code = 200
    server.status_codes = None
    server.replies = None
    server.reply = json.dumps({"verdict": "some_issues", "reason": "the second reply is cut off"})
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def conversation(conversation_id: str, *contents: str) -> SftConversation:
    return SftConversation(
        conversation_id=conversation_id,
        messages=tuple(
            {"role": "user" if index % 2 == 0 else "assistant", "content": content}
            for index, content in enumerate(contents)
        ),
    )


def panel(size: int) -> list[SftConversation]:
    return [conversation(f"row-{index:03d}", f"question {index}", f"answer {index}") for index in range(size)]


class _FixedJudge:
    """A reviewer that answers with a fixed verdict for every conversation."""

    def __init__(self, verdict: Verdict, *, note: str = "reviewer note", spec_id: str = SFT_QC_JUDGE_SPEC_ID):
        self.verdict = verdict
        self.note = note
        self._spec_id = spec_id

    @property
    def model_id(self) -> str:
        return SFT_QC_JUDGE_MODEL

    @property
    def judge_spec_id(self) -> str:
        return self._spec_id

    def review(self, conversation: SftConversation) -> SftQcJudgment:
        return SftQcJudgment(verdict=self.verdict, note=self.note)


def _per_conversation_judge(verdicts: dict[str, Verdict]) -> _FixedJudge:
    class _Judge(_FixedJudge):
        def review(self, conversation: SftConversation) -> SftQcJudgment:
            return SftQcJudgment(verdict=verdicts[conversation.conversation_id], note="reviewer note")

    return _Judge(Verdict.GOOD)


def test_the_reviewer_contract_is_pinned_and_valid():
    validate_judge_spec(SFT_QC_JUDGE_SPEC)
    assert SFT_QC_JUDGE_SPEC_ID == PINNED_SPEC_ID
    assert sft_qc_judge_spec_id(SFT_QC_JUDGE_SPEC) == PINNED_SPEC_ID
    # Editing the rubric is a different reviewer, so a stored record can no longer claim this one.
    edited = replace(SFT_QC_JUDGE_SPEC, system_prompt=SFT_QC_JUDGE_SPEC.system_prompt + " Be brief.")
    assert sft_qc_judge_spec_id(edited) != PINNED_SPEC_ID


def test_the_rubric_instructs_the_reviewer_on_every_declared_check():
    """The prompt is the instruction: a check the rubric declares must reach the reviewer,
    and the reviewer must never be asked to grade a task's verifier or oracle."""
    for check in SftQcCheck:
        assert check.value in SFT_QC_SYSTEM_PROMPT
    assert "grader" not in SFT_QC_SYSTEM_PROMPT.lower()
    assert "oracle" not in SFT_QC_SYSTEM_PROMPT.lower()


def test_a_review_states_one_finding_per_non_good_conversation():
    conversations = panel(SFT_QC_PANEL_SIZE)
    verdicts = {conversation.conversation_id: Verdict.GOOD for conversation in conversations}
    for conversation_id in ("row-001", "row-045"):
        verdicts[conversation_id] = Verdict.BAD
    record = sft_qc_record(conversations, _per_conversation_judge(verdicts), population_size=SFT_QC_PANEL_SIZE)
    assert (record.reviewed, record.inconclusive_count, record.issue_count) == (SFT_QC_PANEL_SIZE, 0, 2)
    assert record.verdict is Verdict.GOOD
    assert [finding.conversation_id for finding in record.findings] == ["row-001", "row-045"]
    assert all(finding.verdict is Verdict.BAD and finding.note for finding in record.findings)
    assert record.sample_sha256 == panel_sha256(conversation.conversation_id for conversation in conversations)
    assert record.judge_spec_id == PINNED_SPEC_ID
    assert record.basis == "sample_floor"
    assert tuple(record.checks) == tuple(sorted(SFT_QC_CHECKS))


def test_a_review_refuses_a_panel_it_did_not_conclude_on():
    conversations = panel(SFT_QC_PANEL_SIZE)
    verdicts = {conversation.conversation_id: Verdict.GOOD for conversation in conversations}
    for index in range(6):
        verdicts[f"row-{index:03d}"] = Verdict.UNKNOWN
    with pytest.raises(ValueError, match="concluded on 94 of 100"):
        sft_qc_record(conversations, _per_conversation_judge(verdicts), population_size=SFT_QC_PANEL_SIZE)


def test_a_review_refuses_a_reviewer_outside_the_pinned_template():
    with pytest.raises(ValueError, match="not the pinned template"):
        sft_qc_record(panel(3), _FixedJudge(Verdict.GOOD, spec_id="0" * 64), population_size=3)


def test_a_non_good_verdict_must_carry_the_reviewers_note():
    with pytest.raises(ValueError, match="without a note"):
        sft_qc_record(panel(3), _FixedJudge(Verdict.BAD, note="  "), population_size=3)


def test_a_served_reviewer_records_the_pinned_verdict(judge_server):
    judge = ServeSftQcJudge(JudgeConnection(f"http://127.0.0.1:{judge_server.server_port}/v1", "fixture-key"))
    judge_server.replies = [
        json.dumps({"verdict": "some_issues", "reason": "the second reply is cut off"}),
        json.dumps({"verdict": "some_issues", "reason": "the second reply is cut off"}),
        *[json.dumps({"verdict": "good", "reason": "coherent and complete"}) for _ in range(8)],
    ]
    record = sft_qc_record(panel(10), judge, population_size=10)
    assert record.judge_model == SFT_QC_JUDGE_MODEL
    assert record.judge_spec_id == PINNED_SPEC_ID
    assert record.verdict is Verdict.SOME_ISSUES
    assert [finding.note for finding in record.findings] == ["the second reply is cut off"] * 2
    request = judge_server.requests[0]
    assert request["model"] == SFT_QC_JUDGE_MODEL
    assert "question 0" in json.dumps(request["messages"])


def test_a_served_reviewer_that_cannot_answer_concludes_nothing(judge_server):
    judge_server.status_code = 400
    judge = ServeSftQcJudge(
        JudgeConnection(f"http://127.0.0.1:{judge_server.server_port}/v1", "fixture-key"),
        replace(SFT_QC_JUDGE_SPEC, transport_attempts=1),
    )
    judgment = judge.review(conversation("row", "question", "answer"))
    assert judgment.verdict is Verdict.UNKNOWN
    assert judgment.note.startswith("reviewer did not answer")


def test_a_transient_reviewer_failure_is_retried(judge_server, monkeypatch):
    """A rate limit or a dropped connection must not spend one of the five inconclusive
    answers a hundred-conversation panel may carry."""
    judge_server.status_codes = [429, 200]
    monkeypatch.setattr("marin.datakit.sft_qc.time.sleep", lambda _seconds: None)
    judge = ServeSftQcJudge(
        JudgeConnection(f"http://127.0.0.1:{judge_server.server_port}/v1", "fixture-key"),
        replace(SFT_QC_JUDGE_SPEC, transport_attempts=1),
    )

    judgment = judge.review(conversation("row", "question", "answer"))

    assert judgment.verdict is Verdict.SOME_ISSUES
    assert len(judge_server.requests) == 2


def test_personal_data_is_a_recorded_finding_that_changes_no_verdict():
    """The scan reports the source; the review verdict and admission never read it."""
    conversations = panel(SFT_QC_PANEL_SIZE)
    conversations[0] = conversation("row-000", "mail maria.fixture@example.com", "call +1 415-555-0134")
    conversations[1] = conversation("row-001", "api_key=sk-fixture0000000000000000", "done")
    scan = pii_scan(SFT_QC_PANEL_SIZE, conversations)
    assert {hit.kind for hit in scan.hits} == {SftPiiKind.EMAIL, SftPiiKind.PHONE, SftPiiKind.API_KEY}
    clean = sft_qc_record(panel(SFT_QC_PANEL_SIZE), _FixedJudge(Verdict.GOOD), population_size=SFT_QC_PANEL_SIZE)
    scanned = sft_qc_record(conversations, _FixedJudge(Verdict.GOOD), population_size=SFT_QC_PANEL_SIZE)
    assert scanned == clean
    assert not {"verdict", "admission", "blocked", "excluded"} & set(SftPiiScan.model_fields)
