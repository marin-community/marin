"""Separation of the terminal-pivot verifier judge from the loop-judge callback.

The #105 pool rebuild binds terminal-pivot-v2 (grader terminus-action-judge-v2,
rubric d47ec0f6183b00029d4c60e887bd9b6c99d8f562067458ce51623d14e063ca66) whose
tasks are graded by a verifyit judge on the task-spec grader path: the judge's
transport evidence (model, attempts, judge_responses) lives in
``VerificationResult.detail`` and its health is reported through ``GraderStats``
per-subset summaries. The loop-judge callback is a different judge over the
same rows: it writes its verdict under the ``loop_judge`` diagnostics key, its
accounting under ``generate/loop_judge/*`` rollout metrics, its penalty under
the ``loop_judge`` reward-shaping component, and its traces under its own
``trace_root``. Both judges may call GLM-5.3-Flash, but through distinct
transports (the verifyit grader's ``JudgeConnection``/``VERIFYIT_JUDGE_*``
environment versus the callback's frozen ``JudgeSpec``), so no judge's
accounting may appear in the other's channel. This test pins that separation.
"""

import json

import pytest
from skyrl_gym.verification import VerificationResult
from skyrl_train.grader_reporting import GraderStats
from skyrl_train.rollouts import loop_judge
from skyrl_train.rollouts.finalization import finalize_trajectory_batch
from skyrl_train.rollouts.loop_judge import LoopJudgeCallback, LoopJudgeConfig, METRIC_PREFIX
from skyrl_train.task_inputs import TrajectoryMetadata
from skyrl_train.trajectory_runners.types import BatchMetadata, PreferenceRequestBatch, TrajectoryID
from skyrl_train.trajectory_runners.trajectory_processing import (
    GENERATE_OUTCOME_METRIC_PREFIX,
    rollout_counter_metrics,
)
from verifyit.modes.grade_judge import JudgeReply

try:
    from test_loop_judge import Tokenizer, batch, traces, verdict
except ImportError:  # direct pytest invocation from the vendor root
    from tests.cpu.test_loop_judge import Tokenizer, batch, traces, verdict

# The transport-evidence keys a verifyit judge-mode grader records in Reward
# detail (verifyit.modes.grade_judge._attempt_detail), which reach the
# verification record through GradeResult.detail.
VERIFIER_JUDGE_DETAIL = {
    "model": "zai-org/GLM-5.3-Flash",
    "attempt_count": 1,
    "attempts": [{"finish_reason": "stop", "completion_tokens": 40}],
    "judge_responses": ["SCORE: 1"],
    "reasoning": "The final action matches the reference.",
}


def judged_batch():
    """A failed trajectory whose verifier verdict came from the terminal-pivot judge."""
    request, output = batch([0.0])
    result = VerificationResult.verified(
        0.0,
        passed=False,
        detail=VERIFIER_JUDGE_DETAIL,
    )
    output["verification_results"] = [result]
    return request, output


@pytest.mark.asyncio
async def test_verifier_judge_evidence_and_loop_judge_evidence_stay_separate(tmp_path, monkeypatch):
    def reply(spec, messages):
        return JudgeReply(
            json.dumps(verdict(looping=True)),
            {
                "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
                "response_message": {"reasoning_content": "The trace repeats itself."},
            },
        )

    monkeypatch.setattr(loop_judge, "judge_reply", reply)
    request, output = judged_batch()
    callback = LoopJudgeCallback(LoopJudgeConfig(enabled=True, penalty=0.7, trace_root=str(tmp_path)), Tokenizer())
    await finalize_trajectory_batch(request, output, {}, None, callback)

    # The loop-judge callback's channels exist: metrics, component, evidence, trace.
    metrics = rollout_counter_metrics([output["rollout_metrics"]])
    assert metrics[METRIC_PREFIX + "calls"] == 1
    assert metrics[METRIC_PREFIX + "total_tokens"] == 15
    assert output["reward_shaping_components"][0]["loop_judge"] == -0.7
    (trace,) = traces(tmp_path)
    assert trace["penalty"] == -0.7
    record = output["verification_results"][0]
    assert record.detail == VERIFIER_JUDGE_DETAIL

    # The verifier judge's transport evidence is untouched by the callback: the
    # judge evidence rides a separate diagnostics key and the detail mapping is
    # exactly what the verifyit grader recorded.
    evidence = record.diagnostics[loop_judge.JUDGE_EVIDENCE_KEY]
    assert evidence["rubric_sha256"] == loop_judge.RUBRIC_SHA256
    assert evidence["penalty"] == -0.7
    assert set(record.diagnostics) == {loop_judge.JUDGE_EVIDENCE_KEY}

    # The loop-judge's namespace carries only its own counters, and no
    # verifier-judge transport key leaks into it.
    loop_judge_metrics = {name for name in metrics if name.startswith(METRIC_PREFIX)}
    assert "attempt_count" not in loop_judge_metrics
    assert not any("judge_responses" in name for name in loop_judge_metrics)

    # Conversely the verifier judge's counters never ride the loop-judge's
    # metric prefix: the metrics the callback initialized are exactly the
    # counters it owns.
    assert sorted(loop_judge_metrics) == sorted(
        METRIC_PREFIX + name
        for name in (
            "calls",
            "flags",
            "fail_closed",
            "fail_closed_transport",
            "fail_closed_parse",
            "latency_total",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "penalty_total",
            "floor_clipped_delta",
        )
    )


@pytest.mark.asyncio
async def test_grader_report_counts_verdicts_without_loop_judge_accounting(tmp_path, monkeypatch):
    """GraderStats is the verifier judge's health channel; the loop judge's judge
    calls must not inflate its counts, and its per-subset summary must not carry
    the loop-judge's metric names."""
    monkeypatch.setattr(loop_judge, "judge_reply", lambda *_: JudgeReply(json.dumps(verdict(looping=True)), {}))
    request, output = judged_batch()
    callback = LoopJudgeCallback(LoopJudgeConfig(enabled=True, penalty=0.7, trace_root=str(tmp_path)), Tokenizer())
    await callback.apply(request, output)

    metadata = [
        TrajectoryMetadata(
            uid="task-0",
            metric_class="train",
            data_source="atlas-terminal-pivot-v2-20261202",
            task_id="terminal-pivot-row",
            subset_id="terminal-pivot",
        )
    ]
    stats = GraderStats()
    stats.add(output, metadata)
    summary = stats.summary()
    (subset,) = summary["subsets"]
    assert subset["subset_id"] == "terminal-pivot"
    # One judged row by the verifier judge, not two: the loop-judge callback's
    # judge call is not a graded rollout.
    assert subset["attempted"] == 1
    assert subset["verified"] == 1
    assert subset["passed"] == 0
    assert subset["success_rate"] == 0.0
    assert subset["verification_statuses"] == {"verified": 1}
    # No loop-judge accounting leaks into the grader report channel.
    assert not any("loop_judge" in name for name in subset)


@pytest.mark.asyncio
async def test_rollout_counter_metrics_do_not_sweep_verifier_judge_detail(tmp_path, monkeypatch):
    """The counter aggregation forwards the five rollout prefixes; the verifier
    judge's detail must stay on the verification record, and any generic rollout
    metric a grader might set must not be renamed into the loop-judge namespace."""
    monkeypatch.setattr(loop_judge, "judge_reply", lambda *_: JudgeReply(json.dumps(verdict(looping=True)), {}))
    request, output = judged_batch()
    # A generic grader metric riding the generate/outcome prefix, as the
    # verifier-judge grader family reports outcome fractions.
    output["rollout_metrics"] = {
        f"{GENERATE_OUTCOME_METRIC_PREFIX}graded": 1.0,
    }
    callback = LoopJudgeCallback(LoopJudgeConfig(enabled=True, penalty=0.7, trace_root=str(tmp_path)), Tokenizer())
    await callback.apply(request, output)

    metrics = rollout_counter_metrics([output["rollout_metrics"]])
    assert metrics[f"{GENERATE_OUTCOME_METRIC_PREFIX}graded"] == 1.0
    assert metrics[METRIC_PREFIX + "calls"] == 1
    # The grader metric kept its own name; the loop-judge namespace gained only
    # its own counters.
    assert not any(name.startswith(GENERATE_OUTCOME_METRIC_PREFIX) for name in metrics if name.startswith(METRIC_PREFIX))
    record = output["verification_results"][0]
    assert record.detail == VERIFIER_JUDGE_DETAIL
