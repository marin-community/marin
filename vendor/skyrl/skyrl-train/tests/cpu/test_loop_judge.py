"""Outcome gating, trace durability, and bounded asynchronous loop judging."""

import asyncio
import copy
import json
import threading

import pytest
from omegaconf import DictConfig, OmegaConf
from rigging.task_errors import AGENT_TIMEOUT_ERROR
from rolloutengine.models import RolloutLimits, TaskRolloutSpec
from skyrl_gym.verification import VerificationResult
from skyrl_train.config.driver_validation import validate_loop_judge_config
from skyrl_train.group_admission import AdmissionRejection, GroupAdmissionPolicy, GroupAdvantageInvariant
from skyrl_train.metric_names import TIS_ALIGNED_TOKENS_METRIC
from skyrl_train.rollouts import loop_judge
from skyrl_train.rollouts.finalization import finalize_trajectory_batch, judge_trajectory_batch
from skyrl_train.rollouts.loop_judge import LoopJudgeCallback, LoopJudgeConfig, METRIC_PREFIX, judge_context
from skyrl_train.rollouts.task_worker import TaskRolloutWorkerSpec
from skyrl_train.task_inputs import TaskInput, TrajectoryMetadata
from skyrl_train.trajectory_runners.types import (
    JUDGE_TIMEOUT_LOSS_MASKS_KEY,
    BatchMetadata,
    TaskRequestBatch,
    TrajectoryID,
)
from skyrl_train.trajectory_runners.trajectory_processing import rollout_counter_metrics
from taskcompendium.convert.answers import numeric_answer_task
from taskcompendium.grader import verifyit_package
from taskcompendium.models import Source, TaskSpec
from taskcompendium.pipeline.models import RawRow
from verifyit.modes.grade_judge import JudgeReply
from verifyit.spec import JudgeSpec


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
    request = TaskRequestBatch(
        rows=(),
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
    finalize_trajectory_batch(request, output, {})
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
async def test_unmasked_timeout_refreshes_the_alignment_metric(tmp_path, monkeypatch):
    monkeypatch.setattr(loop_judge, "judge_reply", lambda *_: JudgeReply(json.dumps(verdict(looping=True)), {}))
    # Finalization counts alignment from the pre-judge masks, where the masked
    # timeout contributes nothing; the verdict restores two trainable tokens.
    request, output = masked_timeout_batch()
    output["rollout_metrics"] = {TIS_ALIGNED_TOKENS_METRIC: 0.0}
    await timeout_callback(tmp_path).apply(request, output)
    assert output["rollout_metrics"][TIS_ALIGNED_TOKENS_METRIC] == 2.0
    # A clean verdict keeps the metric exactly as finalization recorded it.
    monkeypatch.setattr(loop_judge, "judge_reply", lambda *_: JudgeReply(json.dumps(verdict()), {}))
    request, output = masked_timeout_batch()
    output["rollout_metrics"] = {TIS_ALIGNED_TOKENS_METRIC: 3.0}
    await timeout_callback(tmp_path).apply(request, output)
    assert output["rollout_metrics"][TIS_ALIGNED_TOKENS_METRIC] == 3.0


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


def test_worker_build_forwards_remote_judge_provider_pin_and_enforces_allowlist(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    monkeypatch.setenv("JUDGE_KEY", "test-key")
    provider_pin = {"provider": {"only": ["mistral", "together"], "allow_fallbacks": False}}
    cfg = OmegaConf.create(
        {
            "generator": {
                "backend": "vllm",
                "http_endpoint_host": "127.0.0.1",
                "http_endpoint_port": 8000,
                "weight_sync_pause_timeout_seconds": 30.0,
                "sampling_params": {
                    "max_generate_length": 64,
                    "temperature": 1.0,
                    "top_p": 1.0,
                    "top_k": -1,
                    "min_p": 0.0,
                    "logprobs": None,
                },
                "loop_judge": {"enabled": False},
            },
            "environment": {
                "task_sessions": {
                    "factory_order": ["shellsim"],
                    "retry": {},
                    "max_verifier_workers": 0,
                    "remote_judge": {
                        "base_url": "https://openrouter.ai/api/v1",
                        "api_key_env": "JUDGE_KEY",
                        "models": ["mistralai/mistral-5-flash", "deepseek/deepseek-v4.1-flash-1214"],
                        "extra_body": provider_pin,
                    },
                }
            },
            "trajectory_runner": {"max_concurrent_tasks": 1, "shutdown_timeout": 1.0},
            "trainer": {"step_wise_training": False, "export_path": str(tmp_path)},
            "runtime": {"attempt_id": "test-attempt", "run_id": "test-run"},
        }
    )
    worker = TaskRolloutWorkerSpec(cfg, []).build(Tokenizer(), None)
    assert worker.judge_connection is not None
    assert worker.judge_connection.extra_body == provider_pin

    source = Source(dataset="fixture", revision="0" * 64, row="0", importer_revision="1")
    task = numeric_answer_task(
        RawRow("judged-task", source, {}), prompt="What is 3 + 4?", answer="7", tolerance_abs=0, tolerance_rel=0
    )
    assert isinstance(task, TaskSpec)
    disallowed = task.model_copy(
        update={"grader": verifyit_package(JudgeSpec(references=("7",), model="unlisted/model")).grader}
    )
    limits = RolloutLimits(
        max_turns=1,
        max_total_tokens=None,
        model_turn_timeout=30.0,
        tool_turn_timeout=30.0,
        total_turn_timeout=60.0,
        attempt_timeout=60.0,
        verifier_timeout=30.0,
        cleanup_timeout=10.0,
    )
    spec = TaskRolloutSpec(
        task=disallowed, harness="exact_chat", task_machine=None, verifier_machine=None, limits=limits
    )
    request = TaskRequestBatch(
        rows=(TaskInput(spec=spec, metadata=TrajectoryMetadata(uid="judged-task", metric_class="default")),)
    )
    with pytest.raises(ValueError, match="outside task_sessions.remote_judge.models"):
        asyncio.run(worker.generate(request))


def test_judge_opt_in_requires_the_effective_timeout_treatment_to_be_mask():
    def config(error_handling: dict) -> DictConfig:
        return OmegaConf.create(
            {
                "generator": {
                    "loop_judge": {"enabled": True, "judge_masked_timeouts": True},
                    "error_handling": error_handling,
                },
                "trainer": {"step_wise_training": False},
            }
        )

    # Passthrough precedence wins over mask_exceptions, so a launch that lists
    # AgentTimeoutError in both never produces a masked timeout to judge.
    both = {
        "enable_error_classification": True,
        "mask_exceptions": [AGENT_TIMEOUT_ERROR],
        "passthrough_exceptions": [AGENT_TIMEOUT_ERROR],
    }
    with pytest.raises(ValueError, match="effective training treatment to be mask"):
        validate_loop_judge_config(config(both))

    # Dropping the passthrough override restores the mask treatment.
    masked = {"enable_error_classification": True, "mask_exceptions": [AGENT_TIMEOUT_ERROR]}
    validate_loop_judge_config(config(masked))

    # With classification disabled the projection masks every failure, so the
    # overrides need not name the timeout at all.
    validate_loop_judge_config(config({"enable_error_classification": False}))
