# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Stage 6 triage must survive one slow judge answer instead of blocking its source."""

from dataclasses import field

from experiments.post_training.atlas_v2.adapters.llm_judges import RuntimeFailureTriageJudge
from experiments.post_training.atlas_v2.models import TriageClassification
from experiments.post_training.atlas_v2.stages.runtime_check import ControlFailure

FAILURE = ControlFailure(
    task_id="7", control_kind="noop", reward=1.0, exit_code=0, stderr="graded: reward=1.0; expected=0.0"
)
DECISION = (
    '{"decisions": [{"task_id": "7", "classification": "deterministic_source_causal", '
    '"signature": "empty_credit", "diagnosis": "the grader credits an empty submission"}]}'
)


class ScriptedClient:
    """A completion client that answers with scripted replies, raising scripted errors."""

    def __init__(self, replies: list[str | Exception], *, model: str = "judge-v1") -> None:
        self.replies = list(replies)
        self.model = model
        self.calls = 0

    def complete(self, *, system_prompt: str, user_prompt: str, model: str) -> str:
        self.calls += 1
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def test_triage_retries_a_slow_judge_and_keeps_its_verdict():
    client = ScriptedClient([TimeoutError("The read operation timed out"), DECISION])

    summary = RuntimeFailureTriageJudge(client, model_pin=client.model).judge(failures=[FAILURE], backend="shellbox")

    assert client.calls == 2
    assert [(decision.task_id, decision.classification) for decision in summary.decisions] == [
        ("7", TriageClassification.DETERMINISTIC_SOURCE_CAUSAL)
    ]


def test_triage_fails_safe_to_infra_when_every_attempt_times_out():
    client = ScriptedClient([TimeoutError("The read operation timed out")] * 2)

    summary = RuntimeFailureTriageJudge(client, model_pin=client.model).judge(failures=[FAILURE], backend="shellbox")

    assert client.calls == 2
    (decision,) = summary.decisions
    assert decision.signature == "triage_judge_failsafe"
    assert decision.classification is TriageClassification.INFRA_OR_NON_SOURCE
