"""Outcome gating, trace durability, and bounded asynchronous loop judging."""

import asyncio
import copy
import dataclasses
import json
import threading

import httpx
import numpy as np
import pytest
from omegaconf import DictConfig, OmegaConf
from rigging.task_errors import AGENT_TIMEOUT_ERROR
from rolloutengine.harness.external import AgentHarness
from rolloutengine.harness.step import StepHarness
from rolloutengine.models import GradedRolloutInterrupted, Prompt, Transition
from rolloutengine.test_support import arithmetic_task, engine, rollout_spec
from skyrl_gym.verification import VerificationResult
from skyrl_train.group_admission import AdmissionRejection, GroupAdmissionPolicy, GroupAdvantageInvariant
from skyrl_train.batch_assembly import BatchPlan, assemble_slice, forward_input
from skyrl_train.config.utils import get_default_config
from skyrl_train.rollouts.buffer import RowFacts
from skyrl_train.inference_engines.inference_engine_client import InferenceEngineClient
from skyrl_train.inference_engines.vllm.streamed_routes import StreamedExpertRoutes
from skyrl_train.rollouts import loop_judge
from skyrl_train.rollouts.finalization import finalize_trajectory_batch, judge_trajectory_batch
from skyrl_train.rollouts.loop_judge import METRIC_PREFIX, LoopJudgeCallback, LoopJudgeConfig, judge_context
from skyrl_train.rollouts.task_projections import WholeTaskProjection
from skyrl_train.rollouts.task_worker import TaskRolloutWorkerSpec, _failed_rollout, _model_turn
from skyrl_train.rollouts.training_record import training_rollout
from skyrl_train.task_error_handling import ErrorHandlingConfig
from skyrl_train.trajectory_runners.model_clients import DirectModelClient, RetainedModelClient
from skyrl_train.trajectory_runners.routed_experts import encode_routed_experts
from skyrl_train.trajectory_runners.trajectory_processing import rollout_counter_metrics, token_reward_rows
from skyrl_train.trajectory_runners.types import (
    JUDGE_TIMEOUT_LOSS_MASKS_KEY,
    BatchMetadata,
    BatchFields,
    PreferenceRequestBatch,
    TaskRequestBatch,
    TrajectoryID,
)
from taskcompendium.grading_result import GradeResult, Outcome
from verifyit.modes.grade_judge import JudgeConnection, JudgeReply

from tests.cpu.task_specs import lowered_task, task_input, text_task


class Tokenizer:
    def decode(self, tokens):
        return {1: "task", 2: "<|start_think|>recheck recheck<|end_think|>answer"}[tokens[0]]


def verdict(*, looping=False, off_policy=False):
    return {
        name: {"flag": flag, "confidence": 0.9, "evidence_span": "recheck" if flag else ""}
        for name, flag in (("looping", looping), ("rambling", False), ("off_policy", off_policy))
    }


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


def masked_timeout_batch(*, phase="train", token_rewards=False):
    """A judged wall-clock timeout: withheld loss mask, baseline exclusion, zero task reward."""
    request, output = batch([0.0], phase=phase, token_rewards=token_rewards)
    output["loss_masks"] = [[0, 0]]
    output["exclude_from_baseline"] = [True]
    output[JUDGE_TIMEOUT_LOSS_MASKS_KEY] = [[1, 1]]
    output["stop_reasons"] = ["total_turn_timeout"]
    return request, output


def timeout_callback(tmp_path, **overrides):
    return LoopJudgeCallback(
        LoopJudgeConfig(enabled=True, trace_root=str(tmp_path), judge_masked_timeouts=True, **overrides),
        Tokenizer(),
    )


@pytest.mark.asyncio
async def test_restored_105_model_reaches_together_and_changes_persisted_judge_identity(tmp_path, monkeypatch):
    requests = []

    def respond(request):
        assert str(request.url) == "https://api.together.xyz/v1/chat/completions"
        payload = json.loads(request.content)
        requests.append(payload)
        return httpx.Response(
            200,
            json={
                "id": "fixture-judge",
                "object": "chat.completion",
                "created": 0,
                "model": payload["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": json.dumps(verdict(looping=True))},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    current_model = loop_judge.MODEL
    receipts = []
    for index, model in enumerate(("deepseek-ai/DeepSeek-V4.1-Flash-1017", current_model)):
        monkeypatch.setattr(loop_judge, "MODEL", model)
        connection = JudgeConnection(
            "https://api.together.xyz/v1", "fixture-key", transport=httpx.MockTransport(respond)
        )
        callback = LoopJudgeCallback(
            LoopJudgeConfig(enabled=True, trace_root=str(tmp_path / str(index))), Tokenizer(), connection
        )
        request, output = batch([0.0])
        await callback.apply(request, output)
        assert output["rewards"] == [-1.0]
        (receipt,) = traces(tmp_path / str(index))
        receipts.append(receipt)

    expected_models = ["deepseek-ai/DeepSeek-V4.1-Flash-1017", "zai-org/GLM-5.3-Flash"]
    assert [request["model"] for request in requests] == expected_models
    assert [receipt["model"] for receipt in receipts] == expected_models
    assert receipts[0]["rubric_sha256"] == receipts[1]["rubric_sha256"]
    assert receipts[0]["judge_sha256"] != receipts[1]["judge_sha256"]
    # Pin the validated rubric and complete JudgeSpec, including its transport limits.
    assert receipts[1]["judge_sha256"] == "24d4b05119306dde910db55c718489fe9c9dc46c24e03b798003efe21ff1b169"
    for request in requests:
        assert "provider" not in request
        assert "temperature" not in request
        assert "top_p" not in request
        assert request["max_completion_tokens"] == 8192
        assert request["reasoning_effort"] == "low"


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
    await finalize_trajectory_batch(request, output, {})
    await judge_trajectory_batch(request, output, callback)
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
    # floor clamps the terminal reward to -2.0 and the component records the net charge.
    request, output = batch([-1.5], token_rewards=token_rewards)
    callback = LoopJudgeCallback(
        LoopJudgeConfig(enabled=True, penalty=1.0, reward_floor=-2.0, trace_root=str(tmp_path)), Tokenizer()
    )
    await callback.apply(request, output)
    assert output["rewards"] == ([[0.0, -2.0]] if token_rewards else [-2.0])
    assert output["reward_shaping_components"][0]["loop_judge"] == -0.5
    assert output["rollout_metrics"][METRIC_PREFIX + "floor_clipped_delta"] == -0.5
    # The floor is per-judged-row: a second judged row at a shallow stack does not clip.
    request, output = batch([0.0], token_rewards=token_rewards)
    callback.config = LoopJudgeConfig(enabled=True, penalty=1.0, reward_floor=-2.0, trace_root=str(tmp_path))
    await callback.apply(request, output)
    assert output["rewards"] == ([[0.0, -1.0]] if token_rewards else [-1.0])
    assert output["reward_shaping_components"][0]["loop_judge"] == -1.0
    assert output["rollout_metrics"][METRIC_PREFIX + "floor_clipped_delta"] == 0
    # A row already below the floor stays at its pre-judge value: judging never rescues.
    request, output = batch([-2.5], token_rewards=token_rewards)
    callback.config = LoopJudgeConfig(enabled=True, penalty=1.0, reward_floor=-2.0, trace_root=str(tmp_path))
    await callback.apply(request, output)
    assert output["rewards"] == ([[0.0, -2.5]] if token_rewards else [-2.5])
    assert output["reward_shaping_components"][0]["loop_judge"] == 0.0
    assert output["rollout_metrics"][METRIC_PREFIX + "floor_clipped_delta"] == -1.0


@pytest.mark.asyncio
@pytest.mark.parametrize("token_rewards", [False, True])
async def test_flagged_masked_timeout_rejoins_training_on_the_loop_penalty(tmp_path, monkeypatch, token_rewards):
    monkeypatch.setattr(loop_judge, "judge_reply", lambda *_: JudgeReply(json.dumps(verdict(looping=True)), {}))
    request, output = masked_timeout_batch(token_rewards=token_rewards)
    await timeout_callback(tmp_path, penalty=0.7).apply(request, output)
    assert output["loss_masks"] == [[1, 1]]
    assert output["exclude_from_baseline"] == [False]
    assert output["rewards"] == ([[0.0, -0.7]] if token_rewards else [-0.7])
    assert output["reward_shaping_components"][0]["loop_judge"] == -0.7
    metrics = output["rollout_metrics"]
    assert metrics[METRIC_PREFIX + "timeouts_judged"] == 1
    assert metrics[METRIC_PREFIX + "timeouts_flagged"] == 1
    assert metrics[METRIC_PREFIX + "timeouts_unmasked"] == 1
    assert metrics[METRIC_PREFIX + "penalty_total"] == -0.7
    assert JUDGE_TIMEOUT_LOSS_MASKS_KEY not in output
    (trace,) = traces(tmp_path)
    assert trace["penalty"] == -0.7


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["clean", "transport", "parse"])
async def test_unflagged_or_failed_masked_timeout_stays_masked(tmp_path, monkeypatch, fault):
    def reply(*args):
        if fault == "transport":
            raise RuntimeError("provider unavailable")
        return JudgeReply("not JSON" if fault == "parse" else json.dumps(verdict()), {})

    monkeypatch.setattr(loop_judge, "judge_reply", reply)
    request, output = masked_timeout_batch()
    await timeout_callback(tmp_path).apply(request, output)
    assert output["loss_masks"] == [[0, 0]]
    assert output["exclude_from_baseline"] == [True]
    assert output["rewards"] == [0.0]
    assert output["reward_shaping_components"][0].get("loop_judge", 0.0) == 0.0
    metrics = output["rollout_metrics"]
    assert metrics[METRIC_PREFIX + "timeouts_judged"] == 1
    assert metrics[METRIC_PREFIX + "timeouts_flagged"] == 0
    assert metrics[METRIC_PREFIX + "timeouts_unmasked"] == 0
    assert len(traces(tmp_path)) == 1


@pytest.mark.asyncio
async def test_flagged_masked_timeout_records_an_eval_verdict_without_unmasking(tmp_path, monkeypatch):
    monkeypatch.setattr(loop_judge, "judge_reply", lambda *_: JudgeReply(json.dumps(verdict(looping=True)), {}))
    request, output = masked_timeout_batch(phase="eval")
    await timeout_callback(tmp_path).apply(request, output)
    assert output["loss_masks"] == [[0, 0]]
    assert output["exclude_from_baseline"] == [True]
    assert output["rewards"] == [0.0]
    assert traces(tmp_path)[0]["result"]["verdict"]["looping"]["flag"]
    metrics = output["rollout_metrics"]
    assert metrics[METRIC_PREFIX + "timeouts_judged"] == 1
    assert metrics[METRIC_PREFIX + "timeouts_flagged"] == 1
    assert metrics[METRIC_PREFIX + "timeouts_unmasked"] == 0


@pytest.mark.asyncio
async def test_unmasked_timeout_counts_toward_the_group_admission_floor(tmp_path, monkeypatch):
    monkeypatch.setattr(loop_judge, "judge_reply", lambda *_: JudgeReply(json.dumps(verdict(looping=True)), {}))
    # One prompt with a passing row and a timeout that failed grading. The
    # minimum-baseline-eligible floor is two, so the group is short while the
    # timeout stays masked and admitted once the verdict restores it.
    request, output = batch([1.0, 0.0])
    output["loss_masks"] = [[1, 1], [0, 0]]
    output["exclude_from_baseline"] = [False, True]
    output[JUDGE_TIMEOUT_LOSS_MASKS_KEY] = [None, [1, 1]]
    policy = GroupAdmissionPolicy(
        GroupAdvantageInvariant.minimum_baseline_eligible(physical_group_size=2, minimum_group_size=2),
        rollout_logprobs_required=False,
    )
    (before,) = policy.evaluate_batch(output, ["prompt", "prompt"])
    assert before.decision.rejections == (AdmissionRejection.BELOW_MINIMUM_GROUP_SIZE,)
    await timeout_callback(tmp_path).apply(request, output)
    (after,) = policy.evaluate_batch(output, ["prompt", "prompt"])
    assert after.decision.accepted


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
        assert (
            output["rollout_metrics"][METRIC_PREFIX + f"fail_closed_{('transport' if cause == 'parse' else 'parse')}"]
            == 0
        )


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


def test_replay_context_restores_each_turn_from_its_own_tokens():
    # A multi-turn row's response suffix holds every turn's tokens plus the tool
    # observations between them; the last assistant message must show only the
    # final turn, and each assistant message its own turn's reasoning.
    messages = [
        {"role": "user", "content": "run the probe"},
        {"role": "assistant", "content": "stripped-first"},
        {"role": "user", "content": "output=3"},
        {"role": "assistant", "content": "stripped-last"},
    ]
    response = "first-turn-tokens observation-tokens last-turn-tokens"
    turn_texts = ["first reasoning", "last reasoning"]
    context = judge_context("task", messages, response, "stop", "none", turn_texts)
    assert "[assistant] first reasoning\n" in context
    assert "[assistant] last reasoning\n" in context
    assert "stripped-first" not in context
    assert "stripped-last" not in context
    # The whole-suffix splice must not leak earlier turns or observations.
    assert "observation-tokens" not in context
    assert "first-turn-tokens" not in context
    # Fewer turn texts than assistant messages: the last turn wins, earlier ones stand.
    partial = judge_context("task", messages, "full-suffix", "stop", "none", ["only reasoning"])
    assert "[assistant] only reasoning\n" in partial
    assert "[assistant] stripped-first\n" in partial


def test_worker_config_rejects_non_durable_trace_roots():
    with pytest.raises(ValueError, match="durable object-store prefix"):
        LoopJudgeConfig.from_mapping({"enabled": True, "trace_root": "/tmp/local-traces"})
    with pytest.raises(ValueError, match="required when judging is enabled"):
        LoopJudgeConfig.from_mapping({"enabled": True, "trace_root": ""})
    config = LoopJudgeConfig.from_mapping({"enabled": True, "trace_root": "s3://bucket/runs/loop_judge_traces"})
    assert config.max_concurrent == 4


def test_worker_build_rejects_judging_without_a_remote_judge_session(monkeypatch: pytest.MonkeyPatch):
    """A missing judge endpoint must surface at worker build, not at the first judged failure."""
    monkeypatch.setenv("JUDGE_KEY", "test-key")

    def config(with_session: bool) -> DictConfig:
        sessions = {"retry": {"policy": "never"}, "max_verifier_workers": 0}
        if with_session:
            sessions["remote_judge"] = {"base_url": "https://judge.internal", "api_key_env": "JUDGE_KEY"}
        return OmegaConf.create(
            {
                "generator": {"loop_judge": {"enabled": True}},
                "environment": {"task_sessions": sessions},
                "trajectory_runner": {"max_concurrent_tasks": 1},
                "trainer": {"step_wise_training": False},
            }
        )

    # Without a remote_judge session the worker build refuses judging up front,
    # before any rollout can generate a batch that would need the endpoint.
    spec = TaskRolloutWorkerSpec(config(False), [])
    with pytest.raises(ValueError, match="remote_judge"):
        spec.build(Tokenizer(), None)


class TimeoutTokenizer:
    eos_token_id = 9

    def decode(self, tokens, skip_special_tokens=False):
        return "".join({1: "task", 2: "12", 3: "recheck ", 4: "observation", 9: "<eos>"}[token] for token in tokens)

    def encode(self, text, add_special_tokens=False):
        return [9] if text == "<eos>" else [1, 1]


class TimeoutStream:
    """Inference boundary that samples evidence, then stalls until its caller cancels."""

    model_name = "policy"
    tokenizer = TimeoutTokenizer()

    def __init__(self, completed_turns, partial_tokens, logprobs=True):
        self.completed_turns = completed_turns
        self.partial_tokens = partial_tokens
        self.logprobs = logprobs
        self.closed = False

    async def tokenize(self, request):
        return {
            "tokens": [
                {"user": 1, "assistant": 2, "tool": 4}[message["role"]] for message in request["json"]["messages"]
            ]
        }

    async def chat_completion(self, request):
        prompt = request["json"]["_skyrl_exact_prompt_token_ids"]
        return {
            "choices": [
                {
                    "index": 0,
                    "token_ids": [2],
                    "message": {"role": "assistant", "content": "12"},
                    "logprobs": {"content": [{"logprob": -0.25}]},
                    "finish_reason": "stop",
                    "routed_experts": encode_routed_experts(np.full((len(prompt), 2, 2), 12, dtype=np.uint16)),
                }
            ]
        }

    async def chat_completion_stream(self, request):
        complete = self.completed_turns > 0
        self.completed_turns -= int(complete)
        tokens = [2] if complete else [3] * self.partial_tokens
        capture = StreamedExpertRoutes()
        with capture.capture("chatcmpl-timeout"):
            async for chunk in self._stream(tokens, complete, capture):
                yield chunk

    async def _stream(self, tokens, complete, capture):
        try:
            for token in tokens:
                # EngineCore returns prompt routes on prefill, then prediction
                # rows. The server must expose the tail for each sampled token.
                routes = np.full((3, 2, 2), token + 10, dtype=np.uint16)
                capture.observe("chatcmpl-timeout", routes, 1)
                choice = {
                    "index": 0,
                    "token_ids": [token],
                    "delta": {"content": self.tokenizer.decode([token])},
                    "finish_reason": None,
                    "policy_steps": [7],
                }
                if self.logprobs:
                    choice["logprobs"] = {"content": [{"logprob": -0.25}]}
                yield capture.attach("data: " + json.dumps({"id": "chatcmpl-timeout", "choices": [choice]}) + "\n\n")
            if complete:
                yield 'data: {"choices": [{"index": 0, "token_ids": [], "delta": {}, "finish_reason": "stop"}]}\n\n'
                return
            await asyncio.Future()
        finally:
            self.closed = True


@pytest.mark.asyncio
@pytest.mark.parametrize("transport,prompt_mode", [("direct", "chat"), ("retained", "chat"), ("retained", "pinned")])
async def test_successful_sample_keeps_router_replay_through_the_training_forward_input(transport, prompt_mode):
    serving = TimeoutStream(completed_turns=1, partial_tokens=0)
    client = DirectModelClient(serving) if transport == "direct" else RetainedModelClient(serving)

    class Model:
        async def complete(self, request):
            if prompt_mode == "pinned":
                request = dataclasses.replace(request, prompt_token_ids=(1,))
            return await _model_turn(
                client,
                request,
                sampling_params={"logprobs": 0},
                max_context_length=1024,
                max_prompt_length=None,
                chat_template_kwargs={},
                session_id="successful",
            )

    spec = rollout_spec(arithmetic_task())
    graded = await engine(Model()).run_task(spec)
    assert graded.grade.reward == 1
    rollout = training_rollout(graded, spec)
    config = OmegaConf.create(
        {
            "sampling_params": {"logprobs": 0},
            "apply_overlong_filtering": False,
            "engine_init_kwargs": {"enable_return_routed_experts": True},
        }
    )
    failed = dataclasses.replace(rollout, grade=GradeResult(Outcome.INFRA_ERROR, None, "grader unavailable"))
    placeholder = dataclasses.replace(
        failed,
        prompt_token_ids=(),
        response_token_ids=(),
        loss_mask=(),
        logprobs=None,
        steps=(),
        messages=(),
    )
    request = TaskRequestBatch(
        rows=(task_input(lowered_task(spec.task)),) * 3,
        trajectory_ids=tuple(TrajectoryID("arithmetic", i) for i in range(3)),
        batch_metadata=BatchMetadata(global_step=0, training_phase="train"),
    )
    batch = WholeTaskProjection(config, serving.tokenizer).project([rollout, failed, placeholder], request)
    assert batch["loss_masks"] == [[1], [0], [0]]
    assert batch["exclude_from_baseline"] == [False, True, True]
    batch["rewards"] = token_reward_rows(batch["rewards"], batch["response_ids"])
    facts = RowFacts.from_batch(batch)
    plan = BatchPlan(0, ("arithmetic",) * 3, (facts,), BatchFields.from_batch(batch), None, 16)
    training = assemble_slice(plan, range(3), batch, pad_token_id=0, algorithm=get_default_config().trainer.algorithm)
    micro_batches = forward_input(training).chunk(1)
    for micro, expected in zip(micro_batches, [12, 12, 0], strict=True):
        np.testing.assert_array_equal(
            micro.routed_experts_tensor().numpy(), np.full((1, 1, 2, 2), expected, dtype=np.uint8)
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("harness_kind", ["step", "agent"])
@pytest.mark.parametrize("prompt_mode", ["chat", "pinned"])
@pytest.mark.parametrize(
    "completed_turns,deadline,verdict_kind,partial_tokens,has_logprobs",
    [
        (0, "model", "flag", 2, True),
        (0, "model", "clean", 2, True),
        (0, "model", "transport", 2, True),
        (1, "model", "flag", 2, True),
        (0, "total", "flag", 2, True),
        (0, "model", "flag", 0, True),
        (0, "model", "flag", 2, False),
    ],
)
async def test_streamed_timeout_is_judged_and_only_usable_flagged_tokens_train(
    tmp_path,
    monkeypatch,
    completed_turns,
    deadline,
    verdict_kind,
    partial_tokens,
    has_logprobs,
    harness_kind,
    prompt_mode,
):
    def reply(*args):
        if verdict_kind == "transport":
            raise RuntimeError("judge unavailable")
        return JudgeReply(json.dumps(verdict(looping=verdict_kind == "flag")), {})

    monkeypatch.setattr(loop_judge, "judge_reply", reply)
    stream = TimeoutStream(completed_turns, partial_tokens, has_logprobs)
    inference = InferenceEngineClient(
        [stream],
        stream.tokenizer,
        OmegaConf.create(
            {
                "trainer": {"policy": {"model": {"path": "policy"}}},
                "generator": {
                    "backend": "vllm",
                    "enable_http_endpoint": False,
                    "http_endpoint_host": "127.0.0.1",
                    "http_endpoint_port": 0,
                    "weight_sync_pause_timeout_seconds": 30.0,
                },
            }
        ),
    )
    client = RetainedModelClient(inference)

    class Episode:
        async def prepare(self):
            return Prompt(
                ({"role": "user", "content": "task"},), {}, token_ids=(1,) if prompt_mode == "pinned" else None
            )

        async def advance(self, turn):
            return Transition(
                False,
                ({"role": "tool", "content": "observation"},),
                token_ids=(1, 2, 4) if prompt_mode == "pinned" else None,
            )

        async def close(self):
            pass

    class Model:
        async def complete(self, request):
            return await _model_turn(
                client,
                request,
                sampling_params={"logprobs": 0},
                max_context_length=1024,
                max_prompt_length=None,
                chat_template_kwargs={},
                session_id="timeout",
            )

    async def agent(context, complete):
        prompt = await Episode().prepare()
        turn = await complete(prompt)
        transition = await Episode().advance(turn)
        await complete(
            Prompt((*prompt.messages, turn.message, *transition.observations), {}, token_ids=transition.token_ids)
        )

    harness = StepHarness(lambda _: Episode()) if harness_kind == "step" else AgentHarness(agent)
    spec = rollout_spec(
        arithmetic_task(),
        harness="fixture",
        **{"model_turn_timeout" if deadline == "model" else "total_turn_timeout": 0.02},
    )
    try:
        graded = await engine(Model(), harnesses={"fixture": harness}).run_task(spec)
        rollout = training_rollout(graded, spec)
    except GradedRolloutInterrupted as interrupted:
        rollout = _failed_rollout(interrupted, spec, training_rollout(interrupted, spec))
    if completed_turns == 0:
        assert rollout.grade.status is Outcome.UNAVAILABLE
    config = OmegaConf.create(
        {
            "sampling_params": {"logprobs": 0},
            "engine_init_kwargs": {"enable_return_routed_experts": True},
            "apply_overlong_filtering": False,
            "loop_judge": {"enabled": True, "judge_masked_timeouts": True},
        }
    )
    handling = ErrorHandlingConfig(enable_error_classification=True, mask_exceptions=frozenset({AGENT_TIMEOUT_ERROR}))
    identity = TrajectoryID("timeout", 0)
    request = TaskRequestBatch(
        rows=(task_input(lowered_task(text_task())),),
        trajectory_ids=(identity,),
        batch_metadata=BatchMetadata(global_step=7, training_phase="train"),
    )
    output = WholeTaskProjection(config, stream.tokenizer, handling).project([rollout], request)
    output["trajectory_ids"] = [identity]
    assert output["exclude_from_baseline"] == [True]
    await LoopJudgeCallback(
        LoopJudgeConfig(enabled=True, penalty=0.7, trace_root=str(tmp_path), judge_masked_timeouts=True),
        stream.tokenizer,
    ).apply(request, output)
    (trace,) = traces(tmp_path)
    assert stream.closed
    assert output["rollout_metrics"][METRIC_PREFIX + "timeouts_judged"] == 1
    if partial_tokens:
        assert "recheck recheck " in trace["messages"][0]["content"]
        expected = [2, 4, 3, 3] if completed_turns else [3, 3]
        assert output["response_ids"] == [expected]
        routes = output["rollout_routed_experts"][0]
        np.testing.assert_array_equal(routes[:, 0, 0], [12, 0, 13, 13] if completed_turns else [13, 13])
        if has_logprobs:
            assert output["rollout_logprobs"][0].tolist() == (
                [-0.25, 0.0, -0.25, -0.25] if completed_turns else [-0.25, -0.25]
            )
    trainable = verdict_kind == "flag" and partial_tokens > 0 and has_logprobs
    assert output["rewards"] == [-0.7 if trainable else 0.0]
    assert output["exclude_from_baseline"] == [not trainable]
    if trainable:
        assert output["loss_masks"] == ([[1, 0, 1, 1]] if completed_turns else [[1, 1]])
    else:
        assert not any(output["loss_masks"][0])
