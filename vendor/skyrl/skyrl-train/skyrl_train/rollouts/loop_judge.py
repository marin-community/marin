"""Outcome-gated loop judging before rollout buffer admission."""

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import math
from pathlib import Path
import re
from time import monotonic
from typing import Any
from uuid import uuid4

from openai.types.chat import ChatCompletionMessageParam
from rigging.redaction import redact_string
from marinskyrl.resource_locator import is_cloud_uri, join_resource_path
from skyrl_train.metric_names import LOOP_JUDGE_METRIC_PREFIX as METRIC_PREFIX
from skyrl_train.metric_names import TIS_ALIGNED_TOKENS_METRIC
from skyrl_gym.verification import VerificationStatus
from transformers import PreTrainedTokenizerBase
from verifyit.grade import GradingInfraError, InvalidTask
from verifyit.judge_contract import validated_judge_spec
from verifyit.modes.grade_judge import JudgeConnection, judge_reply
from verifyit.spec import JudgeSamplingParams, JudgeSpec

from skyrl_train.io import io
from skyrl_train.trajectory_runners.trajectory_reward_shaping import (
    NormalizedReward,
    refresh_trajectory_reward_shaping_metrics,
    shape_trajectory_rewards,
    shaping_groups,
)
from skyrl_train.trajectory_runners.types import (
    JUDGE_TIMEOUT_LOSS_MASKS_KEY,
    TaskRequestBatch,
    TrajectoryBatch,
)

# Frozen validation artifact: https://github.com/marin-community/marin-logbooks/issues/103
# Preserve the rubric bytes, including its historical preamble, to retain its identity.
RUBRIC_SHA256 = "23bdcf6ee4f715b9063bbfdcef1a9398147f79e68d8c0b3787be67100ceab59c"
MODEL = "zai-org/GLM-5.3-Flash"
CONTEXT_LIMIT = 480_000
CONTEXT_HEAD = 120_000
CONTEXT_TAIL = 120_000
TASK_LIMIT = 20_000
FLOOR_CLIPPED_DELTA = "floor_clipped_delta"


@dataclass(frozen=True)
class LoopJudgeConfig:
    enabled: bool = False
    penalty: float = 1.0
    reward_floor: float = -2.0
    "Terminal-reward floor for judged failed rows; the shaping stack cannot push below it."
    max_concurrent: int = 4
    trace_root: str = ""
    judge_masked_timeouts: bool = False
    "Judge masked wall-clock timeouts and train a flagged one on its loop penalty."

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "LoopJudgeConfig":
        config = cls(**values)
        if not math.isfinite(config.penalty) or config.penalty < 0 or config.max_concurrent < 1:
            raise ValueError("loop_judge needs a finite nonnegative penalty and positive concurrency")
        if not math.isfinite(config.reward_floor) or config.reward_floor > 0:
            raise ValueError("loop_judge.reward_floor must be a finite nonpositive number")
        if config.enabled and not config.trace_root:
            raise ValueError("loop_judge.trace_root is required when judging is enabled")
        if config.enabled and not is_cloud_uri(config.trace_root):
            raise ValueError(
                "loop_judge.trace_root must be a durable object-store prefix (s3:// or gs://) when judging is enabled"
            )
        return config


def _judgeable_groups(
    output: TrajectoryBatch,
    raw: list[float],
    excluded: list[bool],
    timeout_masks: list[list[int] | None] | None,
) -> list[list[int]]:
    """Return groups ending in a verified failure or an eligible masked timeout."""
    verifications = output["verification_results"]
    judgeable = []
    for group in shaping_groups(output.get("is_last_step"), len(raw)):
        last = group[-1]
        result = verifications[last]
        if result is None or result.passed is True or raw[last] > 0:
            continue
        timeout_mask = None if timeout_masks is None else timeout_masks[last]
        if timeout_mask is not None and excluded[last]:
            # A masked wall-clock timeout is judged through the transcript the
            # verdict may restore; the rest of its group must stay judgeable.
            if any(excluded[index] for index in group if index != last) or not any(timeout_mask):
                continue
        elif (
            result.status != VerificationStatus.VERIFIED
            or any(excluded[index] for index in group)
            or not any(output["loss_masks"][last])
        ):
            continue
        judgeable.append(group)
    return judgeable


def judge_context(
    task: str,
    messages: list[dict[str, Any]],
    response: str,
    stop: str,
    verifier: str,
    turn_texts: Sequence[str] | None = None,
) -> str:
    """Serialize task, reasoning-faithful conversation, stop reason, and verifier output.

    ``response`` is the decoded full response suffix of the row and restores the
    reasoning tokens the recorded messages strip. ``turn_texts`` decodes each
    model turn's own sampled tokens, oldest first; when present, each trailing
    assistant message is restored from its own turn instead of the whole suffix,
    so multi-turn rows never repeat earlier turns or tool observations inside an
    assistant message.
    """
    restored = _restored_assistant_texts(messages, response, turn_texts)
    parts = [
        f"[{message.get('role', '?')}] {text or message.get('content') or ''}\n"
        for message, text in zip(messages, restored, strict=True)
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


def _restored_assistant_texts(
    messages: list[dict[str, Any]], response: str, turn_texts: Sequence[str] | None
) -> list[str]:
    """Return per-message replacement text: empty string where the recorded content stands.

    Assistant messages are matched to turns from the end, so each is restored from
    its own turn's tokens. Without turn text (``turn_texts is None``), the last
    assistant message falls back to the full decoded response suffix — exactly
    one turn for a step row or a single-turn conversation. With fewer turns than
    assistant messages, the trailing messages pair with the available turns and
    the unmatched earlier messages keep their recorded content.
    """
    if turn_texts is None:
        last = next((i for i in reversed(range(len(messages))) if messages[i].get("role") == "assistant"), None)
        if last is None or not response:
            return ["" for _ in messages]
        return [""] * last + [response] + [""] * (len(messages) - last - 1)
    assistant_positions = [i for i, message in enumerate(messages) if message.get("role") == "assistant"]
    restored: dict[int, str] = {}
    for position, text in zip(reversed(assistant_positions), reversed(turn_texts), strict=False):
        if text:
            restored[position] = text
    return [restored.get(i, "") for i in range(len(messages))]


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


@dataclass(frozen=True)
class JudgeError:
    """The recorded cause of a failed judge attempt."""

    cause: str
    type: str
    message: str


@dataclass(frozen=True)
class JudgeResult:
    reply: str | None
    detail: dict[str, Any]
    verdict: LoopVerdict | None
    error: JudgeError | None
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
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        raise ValueError("judge returned no JSON object")
    verdict = json.loads(text[start : end + 1])
    if not isinstance(verdict, dict):
        raise ValueError("judge verdict must be an object")
    categories = []
    for name in ("looping", "rambling", "off_policy"):
        category = verdict.get(name)
        if not isinstance(category, dict):
            raise ValueError(f"judge verdict lacks a boolean {name}.flag")
        flag = category.get("flag")
        if not isinstance(flag, bool):
            raise ValueError(f"judge verdict lacks a boolean {name}.flag")
        confidence = category.get("confidence")
        if not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
            raise ValueError(f"judge verdict lacks a valid {name}.confidence")
        evidence_span = category.get("evidence_span")
        if not isinstance(evidence_span, str):
            raise ValueError(f"judge verdict lacks {name}.evidence_span")
        categories.append(JudgeCategory(flag, float(confidence), evidence_span))
    return LoopVerdict(*categories)


@dataclass(frozen=True)
class _JudgeFailure(Exception):
    """Internal carrier for the fail-closed cause of a judge attempt."""

    cause: str
    exception: Exception


FAIL_CLOSED_TRANSPORT = "transport"
FAIL_CLOSED_PARSE = "parse"

_CALL_METRICS = (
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
    FLOOR_CLIPPED_DELTA,
    "timeouts_judged",
    "timeouts_flagged",
    "timeouts_unmasked",
)


def _judge_failure_cause(exception: Exception) -> str:
    """Classify a judge_reply failure as delivery (transport) or reply (parse).

    A ``GradingInfraError`` carrying the delivered provider response — the full
    reply (``judge_response``) or a truncated/empty one (``response_message``) —
    rejected the reply's shape after successful delivery; that is a parse-class
    rejection. Everything else — provider outages, exhausted transport budgets,
    HTTP and deserialization failures — is a transport failure.
    """
    if isinstance(exception, GradingInfraError) and (
        "judge_response" in exception.detail or "response_message" in exception.detail
    ):
        return FAIL_CLOSED_PARSE
    return FAIL_CLOSED_TRANSPORT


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
        except InvalidTask as exception:
            # A misconfigured endpoint is a deployment error, not a per-call failure to
            # swallow; fail loudly so the run stops instead of silently not judging.
            raise
        except Exception as exception:
            raise _JudgeFailure(_judge_failure_cause(exception), exception) from exception
        reply_text, detail = reply.text, reply.detail
        try:
            verdict = parse_loop_verdict(reply_text)
        except Exception as exception:
            # A reply that survives transport but violates the strict verdict schema
            # is a parse rejection; relaxing it is a recorded design change, not a retry.
            raise _JudgeFailure(FAIL_CLOSED_PARSE, exception) from exception
    except _JudgeFailure as failure:
        # Explicit fail-closed boundary: judge failures never turn into task penalties.
        # Trace I/O and reward mutation stay outside this handler and propagate failures.
        error = JudgeError(
            cause=failure.cause,
            type=type(failure.exception).__name__,
            message=redact_string(str(failure.exception)),
        )
        if isinstance(failure.exception, GradingInfraError):
            detail = json.loads(redact_string(json.dumps(failure.exception.detail)))
    return JudgeResult(reply_text, detail, verdict, error, monotonic() - started)


class LoopJudgeCallback:
    """Judge eligible failures asynchronously, with bounded calls per rollout worker.

    Every attempted call is persisted before its penalty can enter training. Judge
    failures leave rewards unchanged; trace-storage failures propagate so training
    cannot consume an unrecorded verdict. Evaluation records verdicts without
    changing evaluation rewards. A masked wall-clock timeout the projection marks
    judge-eligible is judged like any other failure: a flag restores the loss mask
    it withholds and rejoins the group baseline, while an unflagged or failed call
    leaves it exactly as masked as before.
    """

    def __init__(
        self,
        config: LoopJudgeConfig,
        tokenizer: PreTrainedTokenizerBase,
        judge_connection: JudgeConnection | None = None,
    ):
        self.config = config
        self.tokenizer = tokenizer
        self.judge_connection = judge_connection
        self.slots = asyncio.Semaphore(config.max_concurrent)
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
            model=MODEL,
            sampling=JudgeSamplingParams(),
            reasoning_effort="low",
            max_completion_tokens=8192,
            request_timeout=600.0,
            transport_attempts=6,
            transport_budget=1800.0,
        )
        validated_judge_spec(self.spec)

    async def apply(self, request: TaskRequestBatch, output: TrajectoryBatch) -> None:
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
        timeout_masks = output.get(JUDGE_TIMEOUT_LOSS_MASKS_KEY)
        if timeout_masks is not None and len(timeout_masks) != size:
            raise ValueError("judge timeout masks must have one entry per generated row")
        metrics = output.get("rollout_metrics") or {}
        output["rollout_metrics"] = metrics
        metrics.update({METRIC_PREFIX + name: 0.0 for name in _CALL_METRICS})
        await asyncio.gather(
            *(
                self._judge(request, output, group)
                for group in _judgeable_groups(
                    output, raw, excluded, timeout_masks if self.config.judge_masked_timeouts else None
                )
            )
        )
        if output.get("reward_shaping_components") is not None:
            refresh_trajectory_reward_shaping_metrics(output)
        if timeout_masks is not None:
            # The restore masks exist only for this pass; no later consumer reads them.
            del output[JUDGE_TIMEOUT_LOSS_MASKS_KEY]

    async def _judge(self, request: TaskRequestBatch, output: TrajectoryBatch, group: list[int]) -> None:
        async with self.slots:
            await self._judge_in_slot(request, output, group)

    async def _judge_in_slot(self, request: TaskRequestBatch, output: TrajectoryBatch, group: list[int]) -> None:
        """Judge one group and apply its verdict: build context, call, persist, charge."""
        last = group[-1]
        trace, messages = self._trajectory_trace(request, output, group)
        path = join_resource_path(
            self.config.trace_root, trace.phase, str(trace.global_step), f"{uuid4().hex}.json"
        )
        await asyncio.to_thread(write_judge_trace, path, trace)
        result = await call_loop_judge(self.spec, messages, self.judge_connection)
        flagged = result.verdict is not None and result.verdict.flagged
        penalty = -self.config.penalty if flagged and trace.phase == "train" else 0.0
        await asyncio.to_thread(write_judge_trace, path, replace(trace, result=result, penalty=penalty))
        timeout_mask = self._timeout_mask(output, last)
        unmasked = timeout_mask is not None and penalty < 0
        self._record_call_metrics(output, result, flagged, penalty, timeout_mask, unmasked)
        if unmasked:
            self._unmask_timeout(output, last, timeout_mask)
        if penalty:
            self._apply_penalty(output, last, penalty)

    def _timeout_mask(self, output: TrajectoryBatch, last: int) -> list[int] | None:
        """Return the restore mask of a masked timeout the projection left judge-eligible."""
        if not self.config.judge_masked_timeouts:
            return None
        masks = output.get(JUDGE_TIMEOUT_LOSS_MASKS_KEY)
        return None if masks is None else masks[last]

    def _unmask_timeout(self, output: TrajectoryBatch, last: int, mask: list[int]) -> None:
        """Restore a judged timeout's trainable transcript and rejoin the group baseline.

        Projection already zeroed the task reward, so the row trains on the loop penalty alone.
        """
        if any(output["loss_masks"][last]):
            raise ValueError("a masked timeout already carries trainable tokens")
        if len(mask) != len(output["response_ids"][last]):
            raise ValueError("the restore mask must align with the timeout's response tokens")
        excluded = output.get("exclude_from_baseline")
        if excluded is None:
            raise ValueError("un-masking a judged timeout requires baseline exclusions")
        output["loss_masks"][last] = list(mask)
        excluded[last] = False
        metrics = output.get("rollout_metrics")
        if metrics is not None and TIS_ALIGNED_TOKENS_METRIC in metrics:
            # Alignment metrics are recorded before the judge pass, so a restored
            # timeout adds the trainable tokens its verdict makes aligned again.
            metrics[TIS_ALIGNED_TOKENS_METRIC] += sum(bool(value) for value in mask)
            output["rollout_metrics"] = metrics

    def _trajectory_trace(
        self, request: TaskRequestBatch, output: TrajectoryBatch, group: list[int]
    ) -> tuple[JudgeTrace, list[ChatCompletionMessageParam]]:
        """Build the judge prompt and its pre-call trace record for one group."""
        last = group[-1]
        verification = output["verification_results"][last]
        assert verification is not None
        identities = output.get("trajectory_ids")
        assert identities is not None
        identity = identities[last]
        batch = request.batch_metadata
        assert batch is not None
        turn_texts = self._turn_texts(output, last)
        context = judge_context(
            self.tokenizer.decode(output["prompt_token_ids"][group[0]]),
            (output.get("evidence_messages") or [None] * len(output["rewards"]))[last] or [],
            self.tokenizer.decode(output["response_ids"][last]),
            (output.get("stop_reasons") or [""] * len(output["rewards"]))[last],
            verification.reason or "",
            turn_texts,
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
        return trace, messages

    def _turn_texts(self, output: TrajectoryBatch, last: int) -> list[str] | None:
        """Decode each model turn's own sampled tokens for the judged row."""
        spans = (output.get("response_turn_spans") or [None] * len(output["rewards"]))[last]
        if not spans:
            return None
        response_ids = output["response_ids"][last]
        return [self.tokenizer.decode(response_ids[start:end]) for start, end in spans]

    def _record_call_metrics(
        self,
        output: TrajectoryBatch,
        result: JudgeResult,
        flagged: bool,
        penalty: float,
        timeout_mask: list[int] | None,
        unmasked: bool,
    ) -> None:
        """Accumulate this call's counters onto the batch's rollout metrics."""
        failed = result.error is not None
        timeout = int(timeout_mask is not None)
        counts = {
            "calls": 1,
            "flags": int(flagged),
            "fail_closed": int(failed),
            "fail_closed_transport": int(failed and result.error.cause == FAIL_CLOSED_TRANSPORT),
            "fail_closed_parse": int(failed and result.error.cause == FAIL_CLOSED_PARSE),
            "latency_total": result.latency,
            "penalty_total": penalty,
            "timeouts_judged": timeout,
            "timeouts_flagged": int(flagged and timeout),
            "timeouts_unmasked": int(unmasked),
        }
        usage = result.detail.get("usage") or {}
        counts.update(
            {f"{kind}_tokens": usage.get(f"{kind}_tokens", 0) or 0 for kind in ("prompt", "completion", "total")}
        )
        self._accumulate_metrics(output, counts)

    def _apply_penalty(self, output: TrajectoryBatch, last: int, penalty: float) -> None:
        """Charge the terminal reward of a judged failed row, clamped at the floor.

        The clamp never raises the reward above its pre-judge value, so judging a
        row can only charge it, never rescue it, relative to an unjudged one.
        """
        components = output.get("reward_shaping_components")
        if components is None:
            raise ValueError("loop judging requires reward shaping components")
        loss_mask = output["loss_masks"][last]
        pre_judge = NormalizedReward.from_output(output["rewards"][last])
        shaped = pre_judge.with_penalty(loss_mask, penalty)
        floor = self.config.reward_floor
        if floor < 0:
            # The floor clamps the terminal reward of a judged failed row so the
            # shaping stack cannot push below the design's worst-case charge; 0 disables it.
            post_judge = NormalizedReward.from_output(shaped)
            bound = min(floor, pre_judge.total)
            clipped = min(0.0, post_judge.total - bound)
            if clipped < 0:
                shaped = post_judge.with_penalty(loss_mask, -clipped)
                self._accumulate_metrics(output, {FLOOR_CLIPPED_DELTA: clipped})
                penalty -= clipped
        components[last]["loop_judge"] = penalty
        output["rewards"][last] = shaped

    def _accumulate_metrics(self, output: TrajectoryBatch, counts: Mapping[str, float]) -> None:
        metrics = output.get("rollout_metrics") or {}
        output["rollout_metrics"] = metrics
        for name, value in counts.items():
            key = METRIC_PREFIX + name
            metrics[key] = metrics.get(key, 0.0) + value
