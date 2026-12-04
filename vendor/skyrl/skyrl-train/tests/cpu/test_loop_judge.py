"""Outcome gating, trace durability, and bounded asynchronous loop judging."""

import asyncio
import copy
import json
import threading

import pytest
from skyrl_gym.verification import VerificationResult
from skyrl_train.rollouts import loop_judge
from skyrl_train.rollouts.finalization import finalize_trajectory_batch
from skyrl_train.rollouts.loop_judge import (
    JudgeEndpointConfig,
    LoopJudgeCallback,
    LoopJudgeConfig,
    METRIC_PREFIX,
    judge_context,
    parse_loop_verdict,
)
from skyrl_train.trajectory_runners.types import BatchMetadata, PreferenceRequestBatch, TrajectoryID
from skyrl_train.trajectory_runners.trajectory_processing import rollout_counter_metrics
from verifyit.modes.grade_judge import JudgeReply


class Tokenizer:
    def decode(self, tokens):
        return {1: "task", 2: "<|start_think|>recheck recheck<|end_think|>answer"}[tokens[0]]


def verdict(*, looping=False, off_policy=False):
    return {
        name: {"flag": flag, "confidence": 0.9, "evidence_span": "recheck" if flag else ""}
        for name, flag in (("looping", looping), ("rambling", False), ("off_policy", off_policy))
    }


@pytest.mark.parametrize(
    "reply",
    [
        # A complete verdict followed by trailing prose: the run's observed failure mode
        # ("Extra data": strict first-{-to-last-} spanning mixed both into one document).
        '{"looping": {"flag": true, "confidence": 0.9, "evidence_span": "recheck"}, '
        '"rambling": {"flag": false, "confidence": 0.9, "evidence_span": ""}, '
        '"off_policy": {"flag": false, "confidence": 0.9, "evidence_span": ""}} '
        "The trace loops on the same recheck step.",
        # Braces inside string values must not end the object early or swallow the tail.
        'Prefix prose. {"looping": {"flag": true, "confidence": 0.9, "evidence_span": "while (true) { edge }"}, '
        '"rambling": {"flag": false, "confidence": 0.9, "evidence_span": ""}, '
        '"off_policy": {"flag": false, "confidence": 0.9, "evidence_span": ""}}',
        # Escaped quotes inside strings stay inside strings.
        '{"looping": {"flag": false, "confidence": 0.9, "evidence_span": "say \\"}\\""}, '
        '"rambling": {"flag": false, "confidence": 0.9, "evidence_span": ""}, '
        '"off_policy": {"flag": false, "confidence": 0.9, "evidence_span": ""}}',
    ],
    ids=["trailing-prose", "braces-in-strings", "escaped-quotes"],
)
def test_parse_accepts_first_complete_json_object(reply):
    verdict = parse_loop_verdict(reply)
    assert verdict.looping.flag is True or verdict.looping.flag is False
    assert verdict.off_policy.flag is False


def test_parse_rejects_truncated_json():
    with pytest.raises(ValueError, match="no complete JSON object"):
        parse_loop_verdict('{"looping": {"flag": true, "confidence": 0.9, "evidence_span": "recheck"')


def batch(scores, *, phase="train", token_rewards=False):
    ids = [TrajectoryID(f"task-{i}", 0) for i in range(len(scores))]
    request = PreferenceRequestBatch(
        prompts=tuple([] for _ in scores),
        preferences=tuple({} for _ in scores),
        metadata=(),
        trajectory_ids=tuple(ids),
        batch_metadata=BatchMetadata(global_step=7, training_phase=phase),
    )
    output = {
        "trajectory_ids": ids,
        "prompt_token_ids": [[1] for _ in scores],
        "response_ids": [[2, 2] for _ in scores],
        "loss_masks": [[1, 1] for _ in scores],
        "rewards": [[0.0, score] for score in scores] if token_rewards else list(scores),
        "evidence_messages": [[{"role": "assistant", "content": "answer"}] for _ in scores],
        "verification_results": [VerificationResult.verified(score, passed=score > 0) for score in scores],
        "stop_reasons": ["stop" for _ in scores],
    }
    return request, output


def traces(path):
    return [json.loads(p.read_text()) for p in path.rglob("*.json")]


@pytest.mark.asyncio
async def test_passes_masked_and_unverified_rollouts_are_never_judged(tmp_path, monkeypatch):
    def unexpected(*args):
        pytest.fail("ineligible trajectory reached the judge")

    monkeypatch.setattr(loop_judge, "judge_reply", unexpected)
    request, output = batch([1.0, 0.0, 0.0, 0.0])
    output["exclude_from_baseline"] = [False, True, False, False]
    output["verification_results"][2] = VerificationResult.unavailable("verifier outage")
    output["loss_masks"][3] = [0, 0]
    callback = LoopJudgeCallback(LoopJudgeConfig(enabled=True, trace_root=str(tmp_path)), Tokenizer())
    await callback.apply(request, output)
    assert output["rewards"] == [1.0, 0.0, 0.0, 0.0]
    assert traces(tmp_path) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("token_rewards", [False, True])
async def test_failed_flag_charges_once_and_persists_exact_judge_input(tmp_path, monkeypatch, token_rewards):
    def reply(spec, messages, connection=None):
        assert spec.sampling.temperature is None
        assert spec.reasoning_effort == "low"
        return JudgeReply(
            json.dumps(verdict(looping=True)),
            {
                "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
                "response_message": {"reasoning_content": "The trace repeats itself."},
            },
        )

    monkeypatch.setattr(loop_judge, "judge_reply", reply)
    request, output = batch([0.0], token_rewards=token_rewards)
    callback = LoopJudgeCallback(LoopJudgeConfig(enabled=True, penalty=0.7, trace_root=str(tmp_path)), Tokenizer())
    await finalize_trajectory_batch(request, output, {}, callback)
    assert output["rewards"] == ([[0.0, -0.7]] if token_rewards else [-0.7])
    assert output["unshaped_rewards"] == [0.0]
    assert output["reward_shaping_components"][0]["loop_judge"] == -0.7
    (trace,) = traces(tmp_path)
    assert "<|start_think|>recheck recheck<|end_think|>answer" in trace["messages"][0]["content"]
    assert "[assistant] answer\n" not in trace["messages"][0]["content"]
    assert trace["result"]["detail"]["response_message"]["reasoning_content"] == "The trace repeats itself."
    assert trace["penalty"] == -0.7
    metrics = rollout_counter_metrics([output["rollout_metrics"], output["rollout_metrics"]])
    assert metrics[METRIC_PREFIX + "calls"] == 2
    assert metrics[METRIC_PREFIX + "total_tokens"] == 30
    assert metrics[METRIC_PREFIX + "floor_clipped_delta"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("token_rewards", [False, True])
async def test_reward_floor_clamps_judged_failures_without_touching_components(tmp_path, monkeypatch, token_rewards):
    monkeypatch.setattr(loop_judge, "judge_reply", lambda *_: JudgeReply(json.dumps(verdict(looping=True)), {}))
    # A static stack already at -1.5 plus the judge penalty -1.0 would reach -2.5; the
    # floor must clamp the terminal reward to -2.0 while the component keeps the full charge.
    request, output = batch([-1.5], token_rewards=token_rewards)
    callback = LoopJudgeCallback(
        LoopJudgeConfig(enabled=True, penalty=1.0, reward_floor=-2.0, trace_root=str(tmp_path)), Tokenizer()
    )
    await callback.apply(request, output)
    assert output["rewards"] == ([[0.0, -2.0]] if token_rewards else [-2.0])
    assert output["reward_shaping_components"][0]["loop_judge"] == -1.0
    assert output["rollout_metrics"][METRIC_PREFIX + "floor_clipped_delta"] == -0.5
    # The floor is per-judged-row: a second judged row at a shallow stack does not clip.
    request, output = batch([0.0], token_rewards=token_rewards)
    callback.config = LoopJudgeConfig(enabled=True, penalty=1.0, reward_floor=-2.0, trace_root=str(tmp_path))
    await callback.apply(request, output)
    assert output["rewards"] == ([[0.0, -1.0]] if token_rewards else [-1.0])
    assert output["rollout_metrics"][METRIC_PREFIX + "floor_clipped_delta"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("token_rewards", [False, True])
async def test_disabled_floor_leaves_the_full_penalty_in_place(tmp_path, monkeypatch, token_rewards):
    monkeypatch.setattr(loop_judge, "judge_reply", lambda *_: JudgeReply(json.dumps(verdict(looping=True)), {}))
    request, output = batch([-1.5], token_rewards=token_rewards)
    callback = LoopJudgeCallback(
        LoopJudgeConfig(enabled=True, penalty=1.0, reward_floor=0.0, trace_root=str(tmp_path)), Tokenizer()
    )
    await callback.apply(request, output)
    assert output["rewards"] == ([[0.0, -2.5]] if token_rewards else [-2.5])
    assert output["rollout_metrics"][METRIC_PREFIX + "floor_clipped_delta"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["transport", "parse", "string_flag", "off_policy"])
async def test_judge_faults_and_off_policy_only_flags_leave_rewards_unchanged(tmp_path, monkeypatch, fault):
    def reply(*args):
        if fault == "transport":
            raise RuntimeError("provider unavailable")
        payload = verdict(off_policy=True)
        if fault == "string_flag":
            payload["looping"]["flag"] = "false"
        return JudgeReply("not JSON" if fault == "parse" else json.dumps(payload), {})

    monkeypatch.setattr(loop_judge, "judge_reply", reply)
    request, output = batch([0.0])
    callback = LoopJudgeCallback(LoopJudgeConfig(enabled=True, trace_root=str(tmp_path)), Tokenizer())
    await callback.apply(request, output)
    assert output["rewards"] == [0.0]
    (trace,) = traces(tmp_path)
    assert trace["penalty"] == 0
    failed = fault != "off_policy"
    assert (trace["result"]["error"] is not None) == failed
    assert output["rollout_metrics"][METRIC_PREFIX + "fail_closed"] == int(failed)
    if failed:
        # Strict-schema rejections are parse; provider/timeout failures are transport.
        cause = "parse" if fault in ("parse", "string_flag") else "transport"
        assert trace["result"]["error"]["cause"] == cause
        assert output["rollout_metrics"][METRIC_PREFIX + f"fail_closed_{cause}"] == 1
        assert output["rollout_metrics"][METRIC_PREFIX + f"fail_closed_{('transport' if cause == 'parse' else 'parse')}"] == 0


@pytest.mark.asyncio
async def test_eval_judging_is_diagnostic_and_storage_failure_blocks_training(tmp_path, monkeypatch):
    monkeypatch.setattr(loop_judge, "judge_reply", lambda *_: JudgeReply(json.dumps(verdict(looping=True)), {}))
    request, output = batch([0.0], phase="eval")
    callback = LoopJudgeCallback(LoopJudgeConfig(enabled=True, trace_root=str(tmp_path)), Tokenizer())
    await callback.apply(request, output)
    assert output["rewards"] == [0.0]
    assert traces(tmp_path)[0]["result"]["verdict"]["looping"]["flag"]
    request, output = batch([0.0])

    def fail_write(*args):
        raise OSError("storage unavailable")

    monkeypatch.setattr(loop_judge.io, "write_bytes_atomic", fail_write)
    with pytest.raises(OSError, match="storage unavailable"):
        await callback.apply(request, output)
    assert output["rewards"] == [0.0]


@pytest.mark.asyncio
async def test_concurrency_is_bounded_across_simultaneous_batches(tmp_path, monkeypatch):
    entered = threading.Event()
    release = threading.Event()
    lock = threading.Lock()
    active = 0
    peak = 0

    def reply(*args):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
            if active == 2:
                entered.set()
        assert release.wait(10)
        with lock:
            active -= 1
        return JudgeReply(json.dumps(verdict(looping=True)), {})

    monkeypatch.setattr(loop_judge, "judge_reply", reply)
    callback = LoopJudgeCallback(LoopJudgeConfig(enabled=True, max_concurrent=2, trace_root=str(tmp_path)), Tokenizer())
    request, output = batch([0.0, 0.0, 0.0])
    tasks = [asyncio.create_task(callback.apply(request, copy.deepcopy(output))) for _ in range(2)]
    try:
        assert await asyncio.to_thread(entered.wait, 10)
        assert peak == 2
        assert all(trace["result"] is None for trace in traces(tmp_path))
    finally:
        release.set()
        await asyncio.gather(*tasks)
    assert peak == 2
    assert len(traces(tmp_path)) == 6


def test_replay_context_preserves_reasoning_and_exact_head_tail_policy():
    response = "head" + "x" * 480_000 + "tail"
    context = judge_context("task", [{"role": "assistant", "content": "stripped"}], response, "length", "none")
    assert "[assistant] head" in context
    assert "stripped" not in context
    assert "[... middle elided for length ...]" in context
    assert "tail\n" in context
    assert context.endswith("=== VERIFIER OUTPUT ===\nnone\n")


def test_enabled_config_requires_a_resolvable_endpoint(monkeypatch, tmp_path):
    monkeypatch.delenv("VERIFYIT_JUDGE_BASE_URL", raising=False)
    values = {"enabled": True, "penalty": 1.0, "reward_floor": -2.0, "trace_root": str(tmp_path)}
    with pytest.raises(ValueError, match="no judge endpoint resolves"):
        LoopJudgeConfig.from_mapping(values)
    monkeypatch.setenv("VERIFYIT_JUDGE_BASE_URL", "https://judge.example/v1")
    assert LoopJudgeConfig.from_mapping(values).enabled


def test_endpoint_config_needs_base_url_and_key_env():
    with pytest.raises(ValueError, match="needs both base_url and api_key_env"):
        JudgeEndpointConfig.from_mapping({"base_url": "https://judge.example/v1"})
    assert JudgeEndpointConfig.from_mapping({}) is None
    assert JudgeEndpointConfig.from_mapping(
        {"base_url": "", "api_key_env": "", "model": ""}
    ) is None


def test_callback_resolves_the_configured_endpoint_connection(monkeypatch, tmp_path):
    monkeypatch.setenv("LOOP_JUDGE_TEST_KEY", "fixture-key")
    seen = {}

    def reply(spec, messages, connection):
        seen["model"] = spec.model
        seen["base_url"] = connection.base_url
        seen["key"] = connection.api_key
        return JudgeReply(json.dumps(verdict(looping=True)), {})

    monkeypatch.setattr(loop_judge, "judge_reply", reply)
    callback = LoopJudgeCallback(
        LoopJudgeConfig.from_mapping(
            {
                "enabled": True,
                "penalty": 1.0,
                "reward_floor": -2.0,
                "trace_root": str(tmp_path),
                "judge_endpoint": {
                    "base_url": "https://judge.example/v1",
                    "api_key_env": "LOOP_JUDGE_TEST_KEY",
                    "model": "fixture-judge",
                },
            }
        ),
        Tokenizer(),
    )
    request, output = batch([0.0])
    asyncio.run(finalize_trajectory_batch(request, output, {}, callback))
    assert seen == {
        "model": "fixture-judge",
        "base_url": "https://judge.example/v1",
        "key": "fixture-key",
    }
    assert output["reward_shaping_components"][0]["loop_judge"] == -1.0


def test_callback_fails_fast_when_the_key_env_is_missing(monkeypatch, tmp_path):
    monkeypatch.delenv("LOOP_JUDGE_TEST_KEY", raising=False)
    with pytest.raises(RuntimeError, match="LOOP_JUDGE_TEST_KEY"):
        LoopJudgeCallback(
            LoopJudgeConfig.from_mapping(
                {
                    "enabled": True,
                    "penalty": 1.0,
                    "reward_floor": -2.0,
                    "trace_root": str(tmp_path),
                    "judge_endpoint": {
                        "base_url": "https://judge.example/v1",
                        "api_key_env": "LOOP_JUDGE_TEST_KEY",
                    },
                }
            ),
            Tokenizer(),
        )
