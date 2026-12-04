"""Outcome-gated loop judging before rollout buffer admission."""

import asyncio
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import re
from time import monotonic
from typing import Any
from uuid import uuid4

from openai.types.chat import ChatCompletionMessageParam
from rigging.redaction import redact_string
from marinskyrl.resource_locator import join_resource_path
from verifyit.judge_contract import validated_judge_spec
from verifyit.modes.grade_judge import JudgeConnection
from skyrl_train.metric_names import LOOP_JUDGE_METRIC_PREFIX as METRIC_PREFIX
from skyrl_gym.verification import VerificationStatus
from transformers import PreTrainedTokenizerBase
from verifyit.grade import GradingInfraError
from verifyit.modes.grade_judge import judge_reply
from verifyit.spec import JudgeSamplingParams, JudgeSpec

from skyrl_train.io import io
from skyrl_train.trajectory_runners.trajectory_reward_shaping import (
    NormalizedReward,
    refresh_trajectory_reward_shaping_metrics,
    shape_trajectory_rewards,
    shaping_groups,
)
from skyrl_train.trajectory_runners.types import TrajectoryBatch, TrajectoryRequestBatch

# Frozen validation artifact: https://github.com/marin-community/marin-logbooks/issues/103
# Preserve the rubric bytes, including its historical preamble, to retain its identity.
RUBRIC_SHA256 = "23bdcf6ee4f715b9063bbfdcef1a9398147f79e68d8c0b3787be67100ceab59c"
MODEL = "zai-org/GLM-5.3-Flash"
CONTEXT_LIMIT = 480_000
CONTEXT_HEAD = 120_000
CONTEXT_TAIL = 120_000
TASK_LIMIT = 20_000


@dataclass(frozen=True)
class JudgeEndpointConfig:
    """Config-shaped judge connection; the API key resolves from an environment variable."""

    base_url: str = ""
    api_key_env: str = ""
    model: str = ""

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None) -> "JudgeEndpointConfig | None":
        if not values:
            return None
        config = cls(**values)
        if not config.base_url and not config.api_key_env and not config.model:
            return None
        if not config.base_url or not config.api_key_env:
            raise ValueError("loop_judge.judge_endpoint needs both base_url and api_key_env when set")
        return config


@dataclass(frozen=True)
class LoopJudgeConfig:
    enabled: bool = False
    penalty: float = 1.0
    reward_floor: float = -2.0
    "Terminal-reward floor for judged failed rows; the shaping stack cannot push below it."
    max_concurrent: int = 4
    trace_root: str = ""
    judge_endpoint: JudgeEndpointConfig | None = None

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "LoopJudgeConfig":
        endpoint = JudgeEndpointConfig.from_mapping(values.get("judge_endpoint"))
        config = cls(**{key: value for key, value in values.items() if key != "judge_endpoint"}, judge_endpoint=endpoint)
        if not math.isfinite(config.penalty) or config.penalty < 0 or config.max_concurrent < 1:
            raise ValueError("loop_judge needs a finite nonnegative penalty and positive concurrency")
        if not math.isfinite(config.reward_floor) or config.reward_floor > 0:
            raise ValueError("loop_judge.reward_floor must be a finite nonpositive number")
        if config.enabled and not config.trace_root:
            raise ValueError("loop_judge.trace_root is required when judging is enabled")
        if config.enabled and endpoint is None and not (os.environ.get("VERIFYIT_JUDGE_BASE_URL", "").strip()):
            raise ValueError(
                "loop_judge is enabled but no judge endpoint resolves: set loop_judge.judge_endpoint "
                "(base_url, api_key_env) or export VERIFYIT_JUDGE_BASE_URL in the task worker"
            )
        return config


def judge_context(task: str, messages: list[dict[str, Any]], response: str, stop: str, verifier: str) -> str:
    """Serialize task, reasoning-faithful conversation, stop reason, and verifier output."""
    last_assistant = next((i for i in reversed(range(len(messages))) if messages[i].get("role") == "assistant"), None)
    parts = [
        f"[{message.get('role', '?')}] {response if i == last_assistant and response else message.get('content') or ''}\n"
        for i, message in enumerate(messages)
    ]
    if not parts and response:
        parts.append(f"[assistant] {response}\n")
    conversation = "\n".join(parts)
    if len(conversation) > CONTEXT_LIMIT:
        conversation = (
            conversation[:CONTEXT_HEAD] + "\n\n[... middle elided for length ...]\n\n" + conversation[-CONTEXT_TAIL:]
        )
    return (
        "\n\n".join(
            (
                f"=== TASK ===\n{(task or '(not recorded)')[:TASK_LIMIT]}",
                f"=== RECORDED CONVERSATION ===\n{conversation}",
                f"=== HOW THE EPISODE ENDED ===\n{stop or '(unknown)'}",
                f"=== VERIFIER OUTPUT ===\n{verifier or '(none)'}",
            )
        )
        + "\n"
    )


@dataclass(frozen=True)
class JudgeCategory:
    flag: bool
    confidence: float
    evidence_span: str


@dataclass(frozen=True)
class LoopVerdict:
    looping: JudgeCategory
    rambling: JudgeCategory
    off_policy: JudgeCategory

    @property
    def flagged(self) -> bool:
        return self.looping.flag or self.rambling.flag


def _end_of_first_json_object(text: str, start: int) -> int | None:
    """The index of the ``}`` closing the first complete JSON object, or ``None``.

    Brace-aware and string-aware: braces inside JSON string values do not count,
    and a stray opening quote never swallows the rest of the reply. Judges
    append trailing prose after the verdict often enough that spanning from the
    first ``{`` to the last ``}`` mixes both into one invalid document.
    """
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index
    return None


@dataclass(frozen=True)
class JudgeResult:
    reply: str | None
    detail: dict[str, Any]
    verdict: LoopVerdict | None
    error: dict[str, str] | None
    latency: float


@dataclass(frozen=True)
class JudgeTrace:
    schema_version: int
    rubric_sha256: str
    model: str
    sampling: dict[str, Any]
    trajectory_id: str
    global_step: int | None
    phase: str
    messages: list[ChatCompletionMessageParam]
    verifier_score: float | None
    verifier_passed: bool | None
    unshaped_reward: float
    result: JudgeResult | None = None
    penalty: float = 0.0


def write_judge_trace(path: str, trace: JudgeTrace) -> None:
    io.write_bytes_atomic(path, json.dumps(asdict(trace), ensure_ascii=False, allow_nan=False).encode())


def parse_loop_verdict(text: str) -> LoopVerdict:
    """Read the three category verdicts; reject incomplete or malformed schemas."""
    start = text.find("{")
    if start < 0:
        raise ValueError("judge returned no JSON object")
    end = _end_of_first_json_object(text, start)
    if end is None:
        raise ValueError("judge returned no complete JSON object")
    verdict = json.loads(text[start : end + 1])
    if not isinstance(verdict, dict):
        raise ValueError("judge verdict must be an object")
    categories = []
    for name in ("looping", "rambling", "off_policy"):
        category = verdict.get(name)
        if not isinstance(category, dict) or type(category.get("flag")) is not bool:
            raise ValueError(f"judge verdict lacks a boolean {name}.flag")
        confidence = category.get("confidence")
        if type(confidence) not in (float, int) or not 0 <= confidence <= 1:
            raise ValueError(f"judge verdict lacks a valid {name}.confidence")
        if not isinstance(category.get("evidence_span"), str):
            raise ValueError(f"judge verdict lacks {name}.evidence_span")
        categories.append(JudgeCategory(category["flag"], float(confidence), category["evidence_span"]))
    return LoopVerdict(*categories)


def _judge_connection(endpoint: JudgeEndpointConfig | None, default_model: str) -> JudgeConnection | None:
    """Resolve the config-shaped judge connection; the key comes from the environment.

    The task worker runs outside the grading child, so the contract injects no
    ``VERIFYIT_JUDGE_*`` there. An explicit endpoint resolves here; otherwise the
    connection stays ``None`` and verifyit's environment fallback applies.
    """
    if endpoint is None:
        return None
    api_key = os.environ.get(endpoint.api_key_env)
    if not api_key:
        raise RuntimeError(
            f"loop_judge.judge_endpoint.api_key_env {endpoint.api_key_env!r} is not set in the task worker"
        )
    return JudgeConnection(
        base_url=endpoint.base_url, api_key=api_key, default_model=endpoint.model or default_model
    )


@dataclass(frozen=True)
class _JudgeFailure(Exception):
    """Internal carrier for the fail-closed cause of a judge attempt."""

    cause: str
    exception: Exception


def _fail_closed(cause: str, exception: Exception) -> _JudgeFailure:
    return _JudgeFailure(cause, exception)


async def call_loop_judge(
    spec: JudgeSpec, messages: list[ChatCompletionMessageParam], connection: JudgeConnection | None = None
) -> JudgeResult:
    """Convert provider or parser failures to recorded, non-charging results."""
    started = monotonic()
    verdict = None
    reply_text = None
    detail = {}
    error = None
    try:
        try:
            reply = await asyncio.to_thread(judge_reply, spec, messages, connection)
        except Exception as exception:
            # Provider/transport failures (including GradingInfraError from judge_reply's
            # transport and deserialization paths) are delivery failures.
            raise _fail_closed("transport", exception) from exception
        reply_text, detail = reply.text, reply.detail
        try:
            verdict = parse_loop_verdict(reply_text)
        except Exception as exception:
            # A reply that survives transport but violates the strict verdict schema
            # is a parse rejection; relaxing it is a recorded design change, not a retry.
            raise _fail_closed("parse", exception) from exception
    except _JudgeFailure as failure:
        # Explicit fail-closed boundary: judge failures never turn into task penalties.
        # Trace I/O and reward mutation stay outside this handler and propagate failures.
        error = {
            "cause": failure.cause,
            "type": type(failure.exception).__name__,
            "message": redact_string(str(failure.exception)),
        }
        if isinstance(failure.exception, GradingInfraError):
            detail = json.loads(redact_string(json.dumps(failure.exception.detail)))
    return JudgeResult(reply_text, detail, verdict, error, monotonic() - started)


class LoopJudgeCallback:
    """Judge eligible failures asynchronously, with bounded calls per rollout worker.

    Every attempted call is persisted before its penalty can enter training. Judge
    failures leave rewards unchanged; trace-storage failures propagate so training
    cannot consume an unrecorded verdict. Evaluation records verdicts without
    changing evaluation rewards.
    """

    def __init__(self, config: LoopJudgeConfig, tokenizer: PreTrainedTokenizerBase):
        self.config = config
        self.tokenizer = tokenizer
        self.slots = asyncio.Semaphore(config.max_concurrent)
        self.connection = _judge_connection(config.judge_endpoint, MODEL)
        rubric = Path(__file__).with_name("loop_judge_rubric.md").read_bytes()
        if hashlib.sha256(rubric).hexdigest() != RUBRIC_SHA256:
            raise ValueError("loop-judge rubric differs from the validated rubric")
        match = re.search(r"```\n(.*?)\n```", rubric.decode(), re.DOTALL)
        if match is None:
            raise ValueError("loop-judge rubric has no prompt fence")
        self.prompt = match.group(1)
        self.spec = JudgeSpec(
            rubric="checklist",
            criteria=("trace verdict",),
            model=(self.connection.default_model if self.connection is not None else MODEL),
            sampling=JudgeSamplingParams(),
            reasoning_effort="low",
            max_completion_tokens=8192,
            request_timeout=600.0,
            transport_attempts=6,
            transport_budget=1800.0,
        )
        validated_judge_spec(self.spec)

    async def apply(self, request: TrajectoryRequestBatch, output: TrajectoryBatch) -> None:
        if output.get("reward_shaping_components") is None:
            shape_trajectory_rewards(output, {"enabled": True})
        size = len(output["response_ids"])
        identities = output.get("trajectory_ids")
        if identities is None or len(identities) != size or request.batch_metadata is None:
            raise ValueError("loop judging requires trajectory IDs and batch metadata")
        raw = output.get("unshaped_rewards")
        if raw is None:
            raw = [NormalizedReward.from_output(reward).outcome for reward in output["rewards"]]
            output["unshaped_rewards"] = raw
        excluded = output.get("exclude_from_baseline") or [False] * size
        verifications = output["verification_results"]
        eligible = []
        for group in shaping_groups(output.get("is_last_step"), size):
            last = group[-1]
            result = verifications[last]
            if result is None or result.status != VerificationStatus.VERIFIED or result.passed is True:
                continue
            if raw[last] > 0 or any(excluded[i] for i in group) or not any(output["loss_masks"][last]):
                continue
            eligible.append(group)
        metrics = output.get("rollout_metrics") or {}
        output["rollout_metrics"] = metrics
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
        ):
            metrics[METRIC_PREFIX + name] = 0.0
        await asyncio.gather(*(self._judge(request, output, group) for group in eligible))
        if output.get("reward_shaping_components") is not None:
            refresh_trajectory_reward_shaping_metrics(output)

    async def _judge(self, request: TrajectoryRequestBatch, output: TrajectoryBatch, group: list[int]) -> None:
        async with self.slots:
            await self._judge_in_slot(request, output, group)

    async def _judge_in_slot(self, request: TrajectoryRequestBatch, output: TrajectoryBatch, group: list[int]) -> None:
        last = group[-1]
        verification = output["verification_results"][last]
        assert verification is not None
        identities = output.get("trajectory_ids")
        assert identities is not None
        identity = identities[last]
        batch = request.batch_metadata
        assert batch is not None
        context = judge_context(
            self.tokenizer.decode(output["prompt_token_ids"][group[0]]),
            (output.get("evidence_messages") or [None] * len(output["rewards"]))[last] or [],
            self.tokenizer.decode(output["response_ids"][last]),
            (output.get("stop_reasons") or [""] * len(output["rewards"]))[last],
            verification.reason or "",
        )
        messages: list[ChatCompletionMessageParam] = [{"role": "user", "content": f"{self.prompt}\n\n{context}\nJSON:"}]
        outcomes = output.get("unshaped_rewards")
        assert outcomes is not None
        trace = JudgeTrace(
            schema_version=1,
            rubric_sha256=RUBRIC_SHA256,
            model=self.spec.model,
            sampling={"temperature": self.spec.sampling.temperature, "reasoning_effort": self.spec.reasoning_effort},
            trajectory_id=identity.to_string(),
            global_step=batch.global_step,
            phase=batch.training_phase,
            messages=messages,
            verifier_score=verification.score,
            verifier_passed=verification.passed,
            unshaped_reward=outcomes[last],
        )
        path = join_resource_path(
            self.config.trace_root, batch.training_phase, str(batch.global_step), f"{uuid4().hex}.json"
        )
        await asyncio.to_thread(write_judge_trace, path, trace)
        result = await call_loop_judge(self.spec, messages, self.connection)
        flagged = result.verdict is not None and result.verdict.flagged
        penalty = -self.config.penalty if flagged and batch.training_phase == "train" else 0.0
        await asyncio.to_thread(write_judge_trace, path, replace(trace, result=result, penalty=penalty))
        metrics = output.get("rollout_metrics") or {}
        output["rollout_metrics"] = metrics
        counts = {
            "calls": 1,
            "flags": int(flagged),
            "fail_closed": int(result.error is not None),
            "fail_closed_transport": int(result.error is not None and result.error["cause"] == "transport"),
            "fail_closed_parse": int(result.error is not None and result.error["cause"] == "parse"),
            "latency_total": result.latency,
            "penalty_total": penalty,
        }
        usage = result.detail.get("usage") or {}
        counts.update(
            {f"{kind}_tokens": usage.get(f"{kind}_tokens", 0) or 0 for kind in ("prompt", "completion", "total")}
        )
        for name, value in counts.items():
            key = METRIC_PREFIX + name
            metrics[key] = metrics.get(key, 0.0) + value
        if penalty:
            components = output.get("reward_shaping_components")
            if components is None:
                raise ValueError("loop judging requires reward shaping components")
            components[last]["loop_judge"] = penalty
            shaped = NormalizedReward.from_output(output["rewards"][last]).with_penalty(
                output["loss_masks"][last], penalty
            )
            floor = self.config.reward_floor
            if floor < 0:
                # The judge floor clamps the terminal reward of a judged failed row so the
                # shaping stack cannot exceed the design's worst-case charge; 0 disables it.
                # The metric records how far below the floor the unclamped reward would sit.
                normalized = NormalizedReward.from_output(shaped)
                clipped = min(0.0, normalized.total - floor)
                if clipped < 0:
                    shaped = normalized.with_penalty(output["loss_masks"][last], -clipped)
                    metrics[METRIC_PREFIX + "floor_clipped_delta"] = (
                        metrics.get(METRIC_PREFIX + "floor_clipped_delta", 0.0) + clipped
                    )
            output["rewards"][last] = shaped
