# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import gzip
import hashlib
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from verifyit.modes.grade_judge import JudgeConnection

from experiments.post_training.loop_rubric_judge.judge import (
    ADDED_CATEGORIES,
    BASE_CATEGORIES,
    BASE_RUBRIC_SHA256,
    MODEL,
    MODEL_REVISION,
    Category,
    SignalSource,
    judge_trace,
    run_split,
)
from experiments.post_training.loop_rubric_judge.reward_data import freeze_completed
from experiments.post_training.loop_rubric_judge.reward_metrics import regression_metrics
from experiments.post_training.loop_rubric_judge.score import TraceIdentity
from experiments.post_training.loop_rubric_judge.trace_input import native_trace, retained_trace
from experiments.post_training.mochi_assets import MOCHI_TOKENIZER_REVISION


def connection(verdict: dict, finish_reason: str = "stop") -> JudgeConnection:
    return JudgeConnection(
        "https://judge.test/v1",
        "test",
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200,
                json={
                    "id": "response",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "test",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": finish_reason,
                            "message": {"role": "assistant", "content": json.dumps(verdict)},
                        }
                    ],
                },
            )
        ),
    )


def verdict(names: tuple[str, ...]) -> dict:
    return {name: {"flag": False, "confidence": 0.9, "evidence_span": ""} for name in names} | {"verdict": "clean"}


def test_judged_rewards_respect_length_and_preserve_archived_loop_signal():
    clean = connection(verdict(BASE_CATEGORIES + ADDED_CATEGORIES))
    short = judge_trace("short trace", generated_tokens=128, input_tokens=100, input_complete=True, connection=clean)
    long = judge_trace("long trace", generated_tokens=32768, input_tokens=40000, input_complete=True, connection=clean)
    assert short.reward is not None and long.reward is not None
    assert 0 < short.reward < long.reward == 1.0
    archived = {
        name: Category(
            name == "looping", 0.9, "repeats the same derivation" if name == "looping" else "", SignalSource.ARCHIVED_105
        )
        for name in BASE_CATEGORIES
    }
    reused = judge_trace(
        "loop trace",
        generated_tokens=32768,
        input_tokens=40000,
        input_complete=True,
        connection=connection(verdict(ADDED_CATEGORIES)),
        archived=archived,
    )
    assert reused.reward == -1.0
    assert reused.categories["looping"] == archived["looping"]
    assert reused.categories["long_stall"].source == SignalSource.NEW_JUDGE


@pytest.mark.parametrize("failure", ["missing_verdict", "missing_category", "truncated_reply", "truncated_input"])
def test_failed_judgments_never_produce_a_score(failure: str):
    response = verdict(BASE_CATEGORIES + ADDED_CATEGORIES)
    if failure == "missing_verdict":
        del response["verdict"]
    if failure == "missing_category":
        del response["looping"]
    result = judge_trace(
        "a recorded trace",
        generated_tokens=32768,
        input_tokens=100,
        input_complete=failure != "truncated_input",
        connection=connection(response, "length" if failure == "truncated_reply" else "stop"),
    )
    assert result.reward is None
    assert result.error is not None


def test_native_trace_restores_each_reasoning_turn_and_preserves_observations():
    tokenizer = Tokenizer(WordLevel({"task": 0, "first_reasoning": 1, "second_reasoning": 2}))
    trace = native_trace(
        [
            {
                "conversation_index": 0,
                "messages": [
                    {"message": {"role": "user", "content": "task"}, "generation": None},
                    {
                        "message": {"role": "assistant", "content": "stripped answer"},
                        "generation": {"prompt_token_ids": [0], "response_token_ids": [1]},
                    },
                    {"message": {"role": "tool", "content": "new evidence"}, "generation": None},
                    {
                        "message": {"role": "assistant", "content": "another stripped answer"},
                        "generation": {"prompt_token_ids": [0, 1], "response_token_ids": [2]},
                    },
                ],
                "unanswered_request": None,
            }
        ],
        tokenizer,
        stop_reason="stop",
    )
    assert trace.complete
    assert trace.generated_tokens == 2
    assert trace.text.count("first_reasoning") == 1
    assert trace.text.count("second_reasoning") == 1
    assert "new evidence" in trace.text
    assert "stripped answer" not in trace.text


@pytest.mark.parametrize("embedded_tools", [False, True])
def test_retained_trace_keeps_tool_feedback_between_distinct_sampled_turns(embedded_tools: bool):
    tokenizer = Tokenizer(WordLevel({"task": 0, "first_reasoning": 1, "second_reasoning": 2}))
    trace = retained_trace(
        {
            "prompt": {"token_ids": [0]},
            "response": {
                "token_ids": [1, 0, 2] if embedded_tools else [1, 2],
                "loss_mask": [1, 0, 1] if embedded_tools else [1, 1],
                "stop_reason": "stop",
                "step_boundaries": (
                    [{"token_start": 0, "token_end": 3}]
                    if embedded_tools
                    else [{"token_start": 0, "token_end": 1}, {"token_start": 1, "token_end": 2}]
                ),
                "messages": [
                    {"role": "assistant", "content": "stripped"},
                    {"role": "tool", "content": "new evidence"},
                    {"role": "assistant", "content": "stripped"},
                ],
            },
        },
        tokenizer,
    )
    assert trace.complete
    assert trace.generated_tokens == 2
    assert trace.text.index("first_reasoning") < trace.text.index("new evidence") < trace.text.index("second_reasoning")
    assert trace.text.count("first_reasoning") == trace.text.count("second_reasoning") == 1


def test_training_ineligible_response_keeps_its_observed_reasoning_and_length():
    tokenizer = Tokenizer(WordLevel({"task": 10, "reasoning": 11, "answer": 12}))
    record = {
        "prompt": {"token_ids": [10]},
        "response": {
            "token_ids": [11, 12],
            "loss_mask": [0, 0],
            "step_boundaries": [{"token_start": 0, "token_end": 2, "prompt_token_ids": [10]}],
            "messages": [{"role": "user", "content": "task"}, {"role": "assistant", "content": "answer"}],
            "stop_reason": "stop",
        },
        "disposition": {"exception_type": "VerifierRuntimeError"},
    }
    trace = retained_trace(record, tokenizer)
    assert trace.complete and trace.generated_tokens == 2
    assert "reasoning" in trace.text

    record["response"]["token_ids"] = [0]
    record["response"]["loss_mask"] = [0]
    record["response"]["step_boundaries"][0]["token_end"] = 1
    missing = retained_trace(record, tokenizer)
    assert not missing.complete and missing.generated_tokens == 0


def test_reward_snapshot_freezes_completed_runs_and_rejects_corrupt_labels(tmp_path: Path):
    prefix = tmp_path / "results" / "105" / "completed"
    prefix.mkdir(parents=True)
    rows = []
    for attempt, reward in enumerate((1.0, -1.0, None)):
        identity = TraceIdentity("105", "completed", "control", "rollout", str(attempt))
        rows.append(
            {
                "schema_version": 1,
                "series": identity.series,
                "run": identity.run,
                "arm": identity.arm,
                "rollout_id": identity.rollout_id,
                "attempt_id": identity.attempt_id,
                "key": identity.key,
                "split": run_split(identity.run),
                "input_sha256": "a" * 64,
                "judge_model": MODEL,
                "judge_model_revision": MODEL_REVISION,
                "base_rubric_sha256": BASE_RUBRIC_SHA256,
                "decoder_revision": MOCHI_TOKENIZER_REVISION,
                "input_complete": reward is not None,
                "judge_input_tokens": 40000,
                "generated_tokens": 32768,
                "reward": reward,
                "error": "missing verdict" if reward is None else None,
                "archived_105_source": None,
                "source": {"commit": "frozen", "records_uri": "retained-source"},
                "categories": {
                    name: {"flag": name == "looping" and reward == -1, "confidence": 0.9, "source": "new_judge"}
                    for name in BASE_CATEGORIES + ADDED_CATEGORIES
                },
            }
        )
    data = gzip.compress("\n".join(json.dumps(row) for row in rows).encode(), mtime=0)
    shard = prefix / "part-000000.jsonl.gz"
    shard.write_bytes(data)
    (prefix / "coverage.json").write_text(
        json.dumps(
            {
                "coverage_complete": True,
                "run": {"run": "completed", "source_commit": "frozen", "records_uri": "retained-source"},
                "results": {"attempted": 3, "scored": 2, "negative": 1},
            }
        )
    )
    partial = tmp_path / "results" / "105" / "in-progress"
    partial.mkdir()
    (partial / "part-000000.jsonl.gz").write_bytes(b"not a complete published run")
    model = tmp_path / "model.json"
    model.write_text(json.dumps({"model": "public-model", "revision": "b" * 40}))
    output = tmp_path / "snapshot.json"
    freeze_completed(str(tmp_path / "results"), str(output), str(model), 65536)
    manifest = json.loads(output.read_text())
    assert [run["name"] for run in manifest["runs"]] == ["completed"]
    assert manifest["counts"] == {"attempted": 3, "scored": 2, "negative": 1, "archived_105": 0}
    assert manifest["runs"][0]["shards"] == [{"uri": str(shard), "sha256": hashlib.sha256(data).hexdigest()}]

    rows[0]["reward"] = -1.0
    shard.write_bytes(gzip.compress("\n".join(json.dumps(row) for row in rows).encode(), mtime=0))
    with pytest.raises(AssertionError):
        freeze_completed(str(tmp_path / "results"), str(tmp_path / "corrupt.json"), str(model), 65536)


def test_reward_metrics_use_zero_sign_boundary_and_keep_regression_errors():
    result = regression_metrics(np.array([-0.5, 0.2, 0.3, 0.8]), np.array([-1.0, -1.0, 0.1, 1.0]))
    assert result["n"] == 4
    assert result["sign_accuracy"] == 0.75
    assert result["mse"] == pytest.approx(0.4425)
    constant = regression_metrics(np.ones(4), np.array([-1.0, -1.0, 0.1, 1.0]))
    assert constant["sign_accuracy"] == 0.5
    assert constant["pearson"] is None and constant["spearman"] is None
