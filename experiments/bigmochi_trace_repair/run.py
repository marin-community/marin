# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the trace-repair pipeline for one slice of one family.

Each attempt goes through: locate the first wrong step, rewrite the reasoning at that point, continue
the attempt with the served model, and grade the result with the task's own grader. Results are one JSON
row per attempt, published beside the served model; assembly into training records happens separately.
"""

import argparse
import asyncio
import gzip
import hashlib
import json
import logging
import os
import random
import re
import shutil
import subprocess
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from time import monotonic
from typing import Any

from shellbox.deployment import ShellboxConfig
from taskcompendium.chat import conversation_event
from taskcompendium.grading import answer_submission, grade_answer
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import (
    ConversationTrace,
    ExitCodeReward,
    FileReward,
    GradingAttempt,
    RewardFileFormat,
    ScriptGrader,
    TaskSpec,
)
from taskcompendium.runtime.resources import resource_bytes

from experiments.bigmochi_trace_repair import agentic, common, deepseek_continue, quality, round4_inputs
from experiments.bigmochi_trace_repair.repair import (
    Cut,
    check_machine_pivot,
    find_cut,
    locate,
    render_transcript,
    rewrite,
    source_cut,
    thinking_prefix,
)
from experiments.bigmochi_trace_repair.round3_inputs import COHORT, STAGED

logger = logging.getLogger(__name__)

SCRIPT_LOCK = threading.Lock()
TESTS = Path("/tests")
APP = Path("/app")
VALUE_LIMIT = 6000
CONVERSATION_ANSWERS = frozenset({"text", "number", "json"})
SPECIAL_TOKEN = re.compile(r"<\|[^|<>\n]{1,40}\|>|<\|?/?(?:start|end)?_?think\|?>", re.IGNORECASE)
HTML_TAG = re.compile(r"</?(?:div|span|p|br|html|body)\b", re.IGNORECASE)
GLUED_PREFIX = re.compile(r"^(?:[._|][a-z]|_ne\b|_output\b|\.home\b)")
CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
LEAK_TERMS = (
    "deepseek",
    "grader",
    "verifier",
    "the repair",
    "this repair",
    "locate step",
    "artifact",
    "reference answer",
    "hidden test",
)
REPAIR_LEAK = re.compile("|".join(re.escape(term) for term in LEAK_TERMS), re.IGNORECASE)
PANIC_TERMS = ("Pause/Reflect:",)


@dataclass
class Repair:
    status: str
    stage: str | None = None
    detail: str | None = None
    cut: dict[str, Any] | None = None
    locate: dict[str, Any] | None = None
    rewrite: str | None = None
    tail: dict[str, Any] | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    replay: dict[str, Any] | None = None
    grade: dict[str, Any] | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    trials: list[dict[str, Any]] = field(default_factory=list)
    validation: dict[str, Any] | None = None


def compact_rows(family: str) -> list[dict[str, Any]]:
    names = sorted(str(path) for path in common.StoragePath(f"{common.COMPACT}/{family}/*.jsonl.gz").glob())
    rows: list[dict[str, Any]] = []
    for name in names:
        with common.StoragePath(name).open("rb") as handle:
            rows.extend(json.loads(line) for line in gzip.decompress(handle.read()).decode().splitlines() if line)
    return rows


def wire_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Render the recorded conversation (with the repaired turn substituted) as OpenAI chat messages."""
    wire = []
    for entry in messages:
        role = entry.get("role")
        if role == "assistant":
            message: dict[str, Any] = {"role": "assistant", "content": entry.get("content") or ""}
            calls = entry.get("tool_calls") or []
            if calls:
                message["tool_calls"] = [
                    {
                        "id": call["id"],
                        "type": "function",
                        "function": {"name": call["name"], "arguments": call["arguments_json"]},
                    }
                    for call in calls
                ]
            wire.append(message)
        elif role == "tool":
            wire.append({"role": "tool", "tool_call_id": entry.get("tool_call_id"), "content": entry.get("content")})
        else:
            wire.append({"role": role or "user", "content": entry.get("content") or entry.get("content_json") or ""})
    return wire


def stage_script(spec: TaskSpec) -> None:
    if TESTS.exists():
        shutil.rmtree(TESTS)
    TESTS.mkdir(parents=True)
    for resource in spec.resources.verifier:
        target = TESTS / resource.path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(resource_bytes(resource))


def run_script(
    grader: ScriptGrader, answer: bytes, messages: list[dict[str, Any]], stop_reason: str | None
) -> GradeResult:
    """Run the task's script grader the way the training path does: staged inputs, then its reward protocol."""
    APP.mkdir(parents=True, exist_ok=True)
    answer_path = Path(grader.answer_path or "/app/answer.txt")
    answer_path.parent.mkdir(parents=True, exist_ok=True)
    answer_path.write_bytes(answer)
    if grader.conversation_path:
        conversation_path = Path(grader.conversation_path)
        conversation_path.parent.mkdir(parents=True, exist_ok=True)
        conversation_path.write_text(json.dumps(messages, allow_nan=False))
    for reward_file in getattr(grader.reward, "files", ()):
        Path(reward_file.path).parent.mkdir(parents=True, exist_ok=True)
        Path(reward_file.path).unlink(missing_ok=True)
    environment = dict(os.environ)
    environment.update(grader.env or {})
    if stop_reason is not None:
        environment["TASKCOMPENDIUM_STOP_REASON"] = stop_reason
    argv = [sys.executable if argument == "python3" else argument for argument in grader.argv]
    try:
        finished = subprocess.run(
            argv, cwd=grader.cwd or "/", env=environment, capture_output=True, text=True, timeout=grader.timeout
        )
    except subprocess.TimeoutExpired:
        return GradeResult(Outcome.INFRA_ERROR, None, "grader timeout")
    detail = {
        "exit_code": finished.returncode,
        "stdout": finished.stdout,
        "stderr": finished.stderr,
    }
    if isinstance(grader.reward, ExitCodeReward):
        passed = finished.returncode == 0
        return GradeResult(Outcome.GRADED, float(passed), None, detail)
    if isinstance(grader.reward, FileReward):
        for reward_file in grader.reward.files:
            path = Path(reward_file.path)
            if not path.exists():
                continue
            text = path.read_text().strip()
            if not text:
                return GradeResult(Outcome.INFRA_ERROR, None, f"empty reward file {path}", detail)
            if reward_file.format is RewardFileFormat.NUMBER:
                return GradeResult(Outcome.GRADED, float(text), None, detail)
            document = json.loads(text)
            if reward_file.format is RewardFileFormat.VERDICT_JSON:
                return GradeResult(Outcome.GRADED, float(document["reward"]), None, detail)
            metrics = document if reward_file.format is RewardFileFormat.JSON_METRICS else None
            detail = {**detail, **(metrics or document.get("detail") or {})}
            return GradeResult(Outcome.GRADED, float(document[reward_file.key]), None, detail)
        return GradeResult(Outcome.INFRA_ERROR, None, "grader wrote no reward file", detail)
    if finished.returncode != 0:
        return GradeResult(Outcome.INFRA_ERROR, None, "grader exited nonzero", detail)
    lines = [line.strip() for line in finished.stdout.splitlines() if line.strip()]
    try:
        reward = float(lines[-1]) if lines else None
    except ValueError:
        reward = None
    if reward is None:
        return GradeResult(Outcome.INFRA_ERROR, None, "grader printed no reward", detail)
    return GradeResult(Outcome.GRADED, reward, None, detail)


def grade_text(spec: TaskSpec, messages: list[dict[str, Any]], stop_reason: str | None) -> dict[str, Any]:
    if isinstance(spec.grader, ScriptGrader):
        # The stage directory is a fixed path that task scripts expect, so script grading runs one at a time.
        with SCRIPT_LOCK:
            return _grade_text_locked(spec, messages, stop_reason)
    return _grade_text_locked(spec, messages, stop_reason)


def _grade_text_locked(spec: TaskSpec, messages: list[dict[str, Any]], stop_reason: str | None) -> dict[str, Any]:
    attempt = GradingAttempt(
        ConversationTrace(events=tuple(conversation_event(message) for message in messages)), {}, stop_reason
    )
    try:
        submission = answer_submission(spec, attempt)
        value = getattr(submission, "value", None)
        answer_bytes = value.encode() if isinstance(value, str) else json.dumps(value).encode()
    except Exception as error:
        return {"status": "submission_failure", "reason": f"{type(error).__name__}: {error}", "value": None}
    try:
        if isinstance(spec.grader, ScriptGrader):
            stage_script(spec)
            result = run_script(spec.grader, answer_bytes, messages, stop_reason)
        else:
            result = grade_answer(spec, attempt)
    except Exception as error:
        return {"status": "grading_error", "reason": f"{type(error).__name__}: {error}", "value": value[:VALUE_LIMIT]}
    return {
        "status": result.status.value,
        "reward": result.reward,
        "reason": result.error,
        "value": value[:VALUE_LIMIT] if isinstance(value, str) else value,
        "detail": result.detail or {},
    }


def _cjk_in(text: str) -> bool:
    return bool(CJK.search(text))


def _repeats(text: str, window: int = 200, count: int = 3) -> bool:
    if len(text) < window * count:
        return False
    seen: dict[str, int] = {}
    for index in range(0, len(text) - window, window):
        chunk = text[index : index + window]
        seen[chunk] = seen.get(chunk, 0) + 1
        if seen[chunk] >= count:
            return True
    return False


def validate_repair(
    task_messages: list[dict[str, Any]],
    thinking: str,
    answer: str,
    family: str,
    *,
    answer_required: bool = True,
    retained: str = "",
) -> list[str]:
    """Output-quality gates from the user's spec; a violation discards the repair and it is retried."""
    prompt_text = " ".join(str(message.get("content") or "") for message in task_messages)
    issues = quality.flags(prompt_text, thinking, answer, family)
    if quality.escaped_reasoning(retained):
        issues.append("serialized reasoning in the retained prefix")
    if (
        family == "ifeval"
        and quality.literal_count_error(retained)
        and "incorrect literal count in reasoning" not in issues
    ):
        issues.append("incorrect literal count in retained reasoning")
    if answer_required and not answer.strip():
        issues.append("empty answer")
    if SPECIAL_TOKEN.search(answer):
        issues.append("special token in the answer")
    if HTML_TAG.search(answer):
        issues.append("html in the answer")
    if GLUED_PREFIX.search(answer.lstrip()):
        issues.append("glued token at the start of the answer")
    if any(term in answer for term in PANIC_TERMS):
        issues.append("meta commentary in the answer")
    if _cjk_in(answer) and not _cjk_in(prompt_text):
        issues.append("cjk text in a non-cjk task")
    if REPAIR_LEAK.search(answer) or REPAIR_LEAK.search(thinking) or quality.MODEL_IDENTITY.search(retained):
        issues.append("leak of the repair or the model name")
    boxes = re.findall(r"\\boxed\{", answer)
    if family == "polaris" and len(boxes) > 1:
        issues.append("more than one boxed answer")
    thinking_boxes = re.findall(r"\\boxed\{([^{}]*)\}", thinking)
    answer_boxes = re.findall(r"\\boxed\{([^{}]*)\}", answer)
    if thinking_boxes and answer_boxes and thinking_boxes[-1].strip() != answer_boxes[-1].strip():
        issues.append("answer contradicts the thinking")
    if family == "stem_mcqa_rima":
        answer_letter = re.fullmatch(r"\s*(?:[Aa]nswer:\s*)?\*{0,2}([A-Z])[.)]?\*{0,2}\s*", answer)
        choices = re.findall(
            r"(?:final answer|(?:correct|best) option|(?:answer|choice) is|I (?:choose|select))"
            r"\s*[:=]?\s*\*{0,2}([A-Z])\b(?=[.!,:;)\s]|$)",
            thinking,
        )
        if answer_letter and choices and choices[-1] != answer_letter[1]:
            issues.append("option contradicts the thinking")
    if family == "if_calendar" and answer.strip():
        try:
            schedule = json.loads(answer)
        except json.JSONDecodeError:
            issues.append("calendar answer is not bare JSON")
        else:
            decoder = json.JSONDecoder()
            for match in reversed(list(re.finditer(r"\[", thinking))):
                try:
                    proposed, _ = decoder.raw_decode(thinking[match.start() :])
                except json.JSONDecodeError:
                    continue
                if (
                    isinstance(schedule, list)
                    and isinstance(proposed, list)
                    and proposed
                    and all(
                        isinstance(event, dict) and isinstance(event.get("event_id"), int)
                        for event in proposed + schedule
                    )
                ):
                    proposed_by_id = {event["event_id"]: event for event in proposed}
                    schedule_by_id = {event["event_id"]: event for event in schedule}
                    if proposed_by_id.keys() != schedule_by_id.keys():
                        continue
                    if proposed_by_id != schedule_by_id:
                        issues.append("calendar JSON contradicts the thinking")
                    break
    if _repeats(thinking):
        issues.append("repetition loop in the thinking")
    if len(thinking.strip()) < 80:
        issues.append("rewrite too short")
    return issues


def _notes(row: dict[str, Any], steering: str) -> str:
    """The steering note plus the lane's verdict cause, which carries no reference value."""
    parts = [part for part in (steering, (row.get("verdict") or {}).get("cause") or "") if part]
    return "\n".join(parts)


def is_multiple_choice(row: dict[str, Any]) -> bool:
    """Identify authored multiple-choice prompts for the continuation budget."""
    if row["attempt"]["family"] == "stem_mcqa_rima":
        return True
    prompt = "\n".join(str(entry.get("content") or "") for entry in row["messages"] if entry["role"] == "user")
    return bool(
        quality.option_labels(prompt)
        or re.search(
            r"\bmultiple[- ]choice\b|\b(?:choose|select|pick) (?:one|the (?:correct|best)) (?:option|answer)\b"
            r"|\b(?:options|choices)\s*:\s*(?:[-*]\s*)?(?:sentence\s+)?[A-Z]\s*[:.)]",
            prompt,
            re.I,
        )
    )


def repair_with_retries(
    row: dict[str, Any],
    spec: TaskSpec,
    endpoint: common.Endpoint,
    steering: str,
    retries: int,
    *,
    round4: bool = False,
    deployment: ShellboxConfig | None = None,
    min_reasoning_chars: int = deepseek_continue.MIN_REASONING_CHARS,
) -> tuple[Repair, int]:
    if row["attempt"]["family"] == "stem_mcqa_rima" or (round4 and is_multiple_choice(row)):
        retries = min(retries, 1)
    repair = repair_row(
        row,
        endpoint,
        spec,
        steering=steering,
        round4=round4,
        deployment=deployment,
        min_reasoning_chars=min_reasoning_chars,
    )
    tries = 0
    while tries < retries and not (repair.status == "running" and (repair.grade or {}).get("reward") == 1.0):
        tries += 1
        logger.info(
            "retry %d for %s (%s/%s)",
            tries,
            row["attempt"]["rollout_id"][:12],
            repair.status,
            (repair.grade or {}).get("reward"),
        )
        repair = repair_row(
            row,
            endpoint,
            spec,
            steering=steering,
            round4=round4,
            deployment=deployment,
            min_reasoning_chars=min_reasoning_chars,
        )
    return repair, tries


def prepare_pivot(
    row: dict[str, Any],
    endpoint: common.Endpoint,
    steering: str,
    *,
    round4: bool,
    extra_guidance: str = "",
    forced_cut: Cut | None = None,
    pivot_samples: int = 2,
    grounded_machine: bool = False,
) -> Repair:
    conversation = row["messages"]
    result = Repair(status="running")
    located = None
    cut = forced_cut
    if cut is None and round4:
        try:
            cut = source_cut(conversation, row["attempt"]["family"])
        except ValueError as error:
            return Repair(status="failed", stage="cut", detail=str(error))
    if cut is None:
        for attempt_index in range(3):
            try:
                located = locate(
                    endpoint,
                    row,
                    conversation,
                    "" if round4 else _notes(row, steering),
                    strict=attempt_index > 0,
                    see_original_grade=not round4,
                )
            except Exception as error:
                result.history.append({"stage": "locate", "attempt": attempt_index, "error": str(error)[:500]})
                continue
            try:
                cut = find_cut(conversation, located)
                break
            except Exception as error:
                result.history.append({"stage": "cut", "attempt": attempt_index, "error": str(error)[:300]})
        result.locate = located
        if cut is None:
            result.status, result.stage = "failed", "cut" if located else "locate"
            result.detail = result.history[-1]["error"]
            return result
    result.cut = {
        "turn": cut.turn,
        "char_offset": cut.char_offset,
        "failure_type": cut.failure_type,
        "quote": cut.quote,
        "analysis": cut.analysis,
        "served_text": conversation[cut.turn].get("served_text") or "",
    }
    family = row["attempt"]["family"]
    history = common.render_messages(conversation[: cut.turn], with_thinking=False)
    prompt = "\n".join(str(message.get("content") or "") for message in history)
    prefix = thinking_prefix(conversation[cut.turn], cut.char_offset)
    multiple_choice = is_multiple_choice(row)
    thinking = None
    for attempt_index in range(pivot_samples):
        try:
            pivot = rewrite(
                endpoint,
                conversation,
                cut.turn,
                prefix,
                family,
                extra_guidance=extra_guidance,
                grounded_machine=grounded_machine,
            )
            pivot = quality.trim_pivot_answer(pivot, multiple_choice=multiple_choice)
            if not pivot:
                raise ValueError("no complete steering sentence precedes the final answer")
            issues = quality.flags(prompt, pivot, "", family, pivot_end=pivot)
            if quality.pivot_states_answer(pivot, multiple_choice=multiple_choice):
                issues.append("the pivot states the final answer")
            if quality.pivot_repeats_prefix(prefix, pivot):
                issues.append("the pivot repeats the already retained reasoning")
            if issues:
                raise ValueError(", ".join(issues))
            if grounded_machine:
                check_machine_pivot(endpoint, conversation, cut.turn, prefix, pivot)
            thinking = pivot
            break
        except Exception as error:
            result.history.append({"stage": "rewrite", "attempt": attempt_index, "error": str(error)[:500]})
    if thinking is None:
        result.status, result.stage, result.detail = "failed", "rewrite", result.history[-1]["error"]
        return result
    if prefix and not prefix[-1].isspace() and thinking[0].isalnum():
        thinking = " " + thinking
    result.rewrite = thinking
    return result


def repair_row(
    row: dict[str, Any],
    endpoint: common.Endpoint,
    spec: TaskSpec,
    *,
    steering: str,
    round4: bool = False,
    deployment: ShellboxConfig | None = None,
    min_reasoning_chars: int = deepseek_continue.MIN_REASONING_CHARS,
    forced_cut: Cut | None = None,
    pivot_guidance: str = "",
    budget: agentic.ContinuationBudget | None = None,
) -> Repair:
    result = prepare_pivot(
        row,
        endpoint,
        steering,
        round4=round4,
        extra_guidance=pivot_guidance,
        forced_cut=forced_cut,
        pivot_samples=1 if budget else 2,
        grounded_machine=budget is not None,
    )
    if result.status != "running":
        return result
    conversation = row["messages"]
    cut = Cut(**{key: result.cut[key] for key in ("turn", "char_offset", "failure_type", "analysis", "quote")})
    family = row["attempt"]["family"]
    history = common.render_messages(conversation[: cut.turn], with_thinking=False)
    prefix = thinking_prefix(conversation[cut.turn], cut.char_offset)
    thinking = result.rewrite
    prefill = prefix + thinking
    if budget and agentic.OUT_OF_SCOPE.search(thinking):
        result.status, result.stage, result.detail = "failed", "scope", "generated pivot changed the task scope"
        return result
    if budget or spec.answer_type not in CONVERSATION_ANSWERS or any(entry.get("tool_calls") for entry in conversation):
        try:
            outcome = asyncio.run(
                agentic.run_agentic(
                    row,
                    spec,
                    cut,
                    prefill,
                    endpoint,
                    deployment=deployment,
                    min_reasoning_chars=min_reasoning_chars,
                    budget=budget,
                )
            )
        except Exception as error:
            logger.exception("machine stage failed")
            result.status, result.stage, result.detail = "failed", "machine", f"{type(error).__name__}: {error}"[:500]
            return result
        result.status = str(outcome.get("status"))
        result.stage = outcome.get("stage")
        result.detail = outcome.get("detail")
        result.tail = outcome.get("tail")
        result.messages = outcome.get("messages") or []
        result.grade = outcome.get("grade")
        result.replay = outcome.get("replay")
        result.validation = outcome.get("validation")
        if result.status == "running":
            first = result.messages[cut.turn]
            issues = validate_repair(
                history,
                thinking + (result.tail or {}).get("reasoning", ""),
                first.get("content") or "",
                family,
                answer_required=not first.get("tool_calls"),
                retained=prefix,
            )
            if issues:
                result.status, result.stage, result.detail = "failed", "validate", "; ".join(issues)
                result.validation = {
                    "source": "joined_first_turn",
                    "reasons": issues,
                    "graded": result.grade is not None,
                }
        return result
    return continue_text(row, spec, endpoint, result, min_reasoning_chars=min_reasoning_chars)


def continue_text(
    row: dict[str, Any],
    spec: TaskSpec,
    endpoint: common.Endpoint,
    result: Repair,
    *,
    seed: int | None = None,
    long: bool = False,
    min_reasoning_chars: int = deepseek_continue.MIN_REASONING_CHARS,
) -> Repair:
    """Generate one independent completion from a checked or archived pivot."""
    conversation = row["messages"]
    family = row["attempt"]["family"]
    assert result.cut is not None and result.rewrite is not None
    turn = result.cut["turn"]
    thinking = result.rewrite
    prefix = thinking_prefix(conversation[turn], result.cut["char_offset"])
    history = common.render_messages(conversation[:turn], with_thinking=False)
    result = replace(result)
    max_tokens = deepseek_continue.LONG_CONTINUATION_LIMIT if long else deepseek_continue.CONTINUATION_LIMIT
    response_limit = deepseek_continue.LONG_RESPONSE_LIMIT if long else deepseek_continue.RESPONSE_LIMIT
    try:
        continuation = deepseek_continue.complete(
            endpoint,
            history,
            prefix + thinking,
            temperature=0.7 if family == "polaris" else 1.0,
            max_tokens=max_tokens,
            response_limit=response_limit,
            seed=seed,
        )
    except deepseek_continue.UnclosedContinuation as error:
        result.status, result.stage, result.detail = "failed", "continue", str(error)
        result.tail = {
            "closed": False,
            "finish_reason": error.finish_reason,
            "generated_tokens": error.generated_tokens,
            "elapsed": error.elapsed,
            "max_new_tokens": max_tokens,
            "response_limit": response_limit,
        }
        return result
    except Exception as error:
        result.status, result.stage, result.detail = "failed", "continue", str(error)[:500]
        return result
    result.tail = {
        **asdict(continuation),
        "closed": True,
        "max_new_tokens": max_tokens,
        "response_limit": response_limit,
    }
    answer = continuation.text
    continued = continuation.reasoning
    logger.info(
        "continued prefill_tokens=%d generated_tokens=%d reasoning_chars=%d answer_chars=%d elapsed=%.1f",
        continuation.prefill_tokens,
        continuation.generated_tokens,
        len(continued),
        len(answer),
        continuation.elapsed,
    )
    if continuation.finish_reason == "length":
        result.status, result.stage, result.detail = "failed", "continue", "continuation reached the token limit"
        return result
    issues = validate_repair(history, thinking + continued, answer, family, retained=prefix)
    prompt = "\n".join(str(message.get("content") or "") for message in history)
    issues.extend(issue for _, issue in quality.early_cut_issues(prompt, prefix, family))
    issues.extend(quality.continuation_issues(prompt, thinking, continued, answer, family))
    if len(continued.strip()) < min_reasoning_chars:
        issues.append("insufficient continued reasoning after the rewrite")
    if issues:
        result.status, result.stage, result.detail = "failed", "validate", "; ".join(issues)
        if not long:
            return result
    messages = wire_messages(conversation[:turn])
    messages.append({"role": "assistant", "content": answer})
    if not issues:
        result.messages = messages
    try:
        result.grade = grade_text(spec, messages, continuation.finish_reason)
    except Exception as error:
        result.grade = {"status": "grading_error", "reason": f"{type(error).__name__}: {error}"}
    return result


def measure_from_pivot(
    row: dict[str, Any],
    spec: TaskSpec,
    endpoint: common.Endpoint,
    *,
    length_fallback: bool = False,
    min_reasoning_chars: int = deepseek_continue.MIN_REASONING_CHARS,
    extra_guidance: str = "",
) -> tuple[Repair, int]:
    """Measure independent samples and keep the first full-credit filtered answer."""
    family = row["attempt"]["family"]
    archived = row.get("archived_pivot")
    if archived:
        turn = archived["cut"]["turn"]
        if archived["cut"]["served_text"] != row["messages"][turn]["served_text"]:
            raise ValueError("archived pivot no longer matches the original turn")
        pivot = Repair(status="running", cut=archived["cut"], rewrite=archived["rewrite"], locate=archived["locate"])
        budget = 1
    else:
        pivot = prepare_pivot(row, endpoint, "", round4=True, extra_guidance=extra_guidance)
        if pivot.status != "running":
            return pivot, 0
        budget = 2 if is_multiple_choice(row) else 4
    if spec.answer_type not in CONVERSATION_ANSWERS or any(entry.get("tool_calls") for entry in row["messages"]):
        return Repair(status="unsupported", stage="spec", detail="same-pivot experiment requires a text grader"), 0
    seed_base = int.from_bytes(hashlib.sha256(row["attempt"]["rollout_id"].encode()).digest()[:4], "big")
    trials = []
    can_extend = length_fallback and not archived and budget == 4 and family in {"polaris", "reasoning_gym"}
    for index in range(budget + int(can_extend)):
        fallback = index == budget
        if fallback and not any(trial["finish_reason"] == "length" for trial in trials):
            break
        seed = seed_base + index
        result = continue_text(
            row,
            spec,
            endpoint,
            pivot,
            seed=seed,
            long=bool(archived) or fallback,
            min_reasoning_chars=min_reasoning_chars,
        )
        tail = result.tail or {}
        trials.append(
            {
                "try": index + 1,
                "seed": seed,
                "status": result.status,
                "stage": result.stage,
                "detail": result.detail,
                "reward": (result.grade or {}).get("reward"),
                "closed": tail.get("closed"),
                "generated_tokens": tail.get("generated_tokens"),
                "reasoning_tokens": tail.get("reasoning_tokens"),
                "finish_reason": tail.get("finish_reason"),
                "elapsed": tail.get("elapsed"),
                "length_fallback": fallback,
            }
        )
        if result.status == "running" and (result.grade or {}).get("reward") == 1:
            break
    return replace(result, trials=trials), len(trials) - 1


def regrade(family: str, version: str) -> None:
    """Re-grade published rows with their stored messages, without generating again."""
    for name in sorted(
        str(path) for path in common.StoragePath(f"{common.OUTPUT}/repaired/{version}/{family}/*.jsonl.gz").glob()
    ):
        with common.StoragePath(name).open("rb") as handle:
            rows = [json.loads(line) for line in gzip.decompress(handle.read()).decode().splitlines() if line]
        for row in rows:
            if not row.get("messages") or row.get("status") != "running":
                continue
            tail = (row.get("tail") or {}).get("text")
            if tail is not None:
                row["messages"][-1] = {"role": "assistant", "content": tail}
            try:
                spec = TaskSpec.model_validate(common.task_spec_blob(row["task_id"]))
            except Exception as error:
                row["grade"] = {"status": "grading_error", "reason": str(error)[:300]}
                continue
            row["grade"] = grade_text(spec, row["messages"], (row.get("tail") or {}).get("finish_reason") or "stop")
        common.StoragePath(name).write_bytes(gzip.compress("\n".join(json.dumps(row) for row in rows).encode()))
        passed = sum(1 for row in rows if (row.get("grade") or {}).get("reward") == 1.0)
        logger.info("regraded %s rows=%d full_credit=%d", name, len(rows), passed)


def report(url: str, original_rows: dict[str, dict[str, Any]] | None = None) -> None:
    with common.StoragePath(url).open("rb") as handle:
        rows = [json.loads(line) for line in gzip.decompress(handle.read()).decode().splitlines() if line]
    for row in rows:
        cut = row.get("cut") or {}
        tail = (row.get("tail") or {}).get("text") or ""
        grade = row.get("grade") or {}
        logger.info(
            "row %s status=%s stage=%s type=%s quote=%r tail=%d finish=%s grade=%s/%s value=%r detail=%r history=%s",
            row.get("rollout_id", "")[:12],
            row.get("status"),
            row.get("stage"),
            cut.get("failure_type"),
            (cut.get("quote") or "")[:160],
            len(tail),
            (row.get("tail") or {}).get("finish_reason"),
            grade.get("status"),
            grade.get("reward"),
            str(grade.get("value"))[:200],
            str(grade.get("reason"))[:200],
            row.get("detail"),
        )
        logger.info("grade detail: %s", json.dumps(grade.get("detail"))[:1200])
        if original_rows is None:
            continue
        original = original_rows[row["rollout_id"]]["messages"]
        parts = [
            f"FULL TRACE {row['task_id']} {row['rollout_id']}",
            render_transcript(original, unabridged=True),
            f"Cut: {cut.get('char_offset')} quote: {cut.get('quote')}",
            f"Reason: {cut.get('analysis')}",
            "REWRITE",
            row.get("rewrite") or "",
            "CONTINUED REASONING",
            (row.get("tail") or {}).get("reasoning") or "",
            "ANSWER",
            tail,
            "FULL TRACE END",
        ]
        text = "\n".join(parts).replace(common.START_THINK, "").replace(common.END_THINK, "")
        print(text, flush=True)
    logger.info("rows=%d", len(rows))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[repair] %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", required=True)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--version", default="v1")
    parser.add_argument("--steering", default="")
    parser.add_argument("--report", default="")
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--candidates", action="store_true")
    parser.add_argument("--task-id", action="append")
    parser.add_argument("--regrade", action="store_true")
    parser.add_argument("--round3", action="store_true", help="Run the frozen and screened Round 3 family slice")
    parser.add_argument("--round4", action="store_true", help="Run the frozen and screened Round 4 family slice")
    parser.add_argument("--long-pivots", action="store_true", help="Replay Round 3 length stops with a 65,536-token cap")
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    if args.report:
        originals = {row["attempt"]["rollout_id"]: row for row in compact_rows(args.family)} if args.inspect else None
        if args.report == "family":
            for name in sorted(
                str(path)
                for path in common.StoragePath(
                    f"{common.OUTPUT}/repaired/{args.version}/{args.family}/*.jsonl.gz"
                ).glob()
            ):
                report(name, originals)
        else:
            report(args.report, originals)
        return
    if args.regrade:
        regrade(args.family, args.version)
        return
    skipped = []
    if args.long_pivots:
        archived = {row["rollout_id"]: row for row in round4_inputs.length_stops(args.family)}
        rows = [
            {**row, "archived_pivot": archived[row["attempt"]["rollout_id"]]}
            for row in common.jsonl_gz(f"{STAGED}/compact/{args.family}.jsonl.gz")
            if row["attempt"]["rollout_id"] in archived
        ]
        if not rows or len(rows) != len(archived):
            raise ValueError("the paired length experiment needs every selected Round 3 pivot")
    elif args.round4:
        if args.task_id or args.offset:
            parser.error("the Round 4 cohort fixes the selection and offset")
        selection = json.loads(round4_inputs.SELECTION.read_text())[args.family]
        available = {
            row["attempt"]["rollout_id"]: row
            for row in common.jsonl_gz(f"{round4_inputs.STAGED}/compact/{args.family}.jsonl.gz")
        }
        rows = [available[rollout] for rollout in selection]
    elif args.round3:
        if args.task_id or args.offset:
            parser.error("the Round 3 cohort fixes the selection and offset")
        cohort = json.loads(COHORT.read_text())
        screened = json.loads(COHORT.with_name("round3-screen.json").read_text())
        if {row["rollout_id"] for row in cohort["rows"]} != screened.keys():
            raise ValueError("screen must account for exactly the frozen cohort")
        selected = [row for row in cohort["rows"] if row["family"] == args.family]
        staged = common.StoragePath(f"{STAGED}/compact/{args.family}.jsonl.gz")
        available = (
            {row["attempt"]["rollout_id"]: row for row in common.jsonl_gz(str(staged))} if staged.isfile() else {}
        )
        rows = []
        for row in selected:
            rollout = row["rollout_id"]
            disposition = screened[rollout]
            if disposition == "eligible" and rollout in available:
                rows.append(available[rollout])
            else:
                reason = "missing_extraction" if disposition == "eligible" else disposition
                skipped.append({**row, "status": "skipped", "stage": "cohort", "detail": reason})
    else:
        rows = select_slice(args.family, args.task_id or [], args.offset, args.limit)
    if args.candidates:
        for row in rows:
            spec = common.task_spec_blob(row["attempt"]["task_id"])
            prompt = "\n".join(
                message.get("content") or message.get("content_json") or ""
                for message in row["messages"]
                if message.get("role") == "user"
            )
            print(
                json.dumps(
                    {"task_id": row["attempt"]["task_id"], "prompt": prompt, "answer_type": spec.get("answer_type")}
                ),
                flush=True,
            )
        return
    run_rows(args, rows, skipped)


def select_slice(family: str, task_ids: list[str], offset: int, limit: int) -> list[dict[str, Any]]:
    rows = compact_rows(family)
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sorted(rows, key=lambda row: row["attempt"]["rollout_id"]):
        by_task[row["attempt"]["task_id"]].append(row)
    rng = random.Random(20261216)
    tasks = sorted(by_task)
    rng.shuffle(tasks)
    for attempts in by_task.values():
        rng.shuffle(attempts)
    rows = [
        by_task[task][index]
        for index in range(max((len(attempts) for attempts in by_task.values()), default=0))
        for task in tasks
        if index < len(by_task[task])
    ]
    if task_ids:
        tasks = set(task_ids)
        rows = [row for row in rows if row["attempt"]["task_id"] in tasks]
    return rows[offset : offset + limit]


def run_rows(args: argparse.Namespace, rows: list[dict[str, Any]], skipped: list[dict[str, Any]]) -> None:
    started = monotonic()
    endpoints = common.read_endpoints() if rows else []
    logger.info("family=%s rows=%d endpoints=%d workers=%d", args.family, len(rows), len(endpoints), args.workers)
    target = f"{common.OUTPUT}/repaired/{args.version}/{args.family}/part-{args.offset:05d}.jsonl.gz"
    done: dict[str, dict[str, Any]] = {}
    if common.StoragePath(target).isfile():
        with common.StoragePath(target).open("rb") as handle:
            for line in gzip.decompress(handle.read()).decode().splitlines():
                if line.strip():
                    existing = json.loads(line)
                    if existing.get("status") == "running" and (existing.get("grade") or {}).get("reward") == 1.0:
                        done[existing["rollout_id"]] = existing
    results = [*skipped, *done.values()]

    def process(index: int, row: dict[str, Any]) -> dict[str, Any] | None:
        attempt = row["attempt"]
        reference = row.get("reference") or {}
        if reference.get("reference_ok") is False:
            return {
                **attempt,
                "status": "skipped",
                "stage": "reference",
                "detail": "the task reference does not grade to full credit",
            }
        if attempt["rollout_id"] in done:
            return None
        try:
            spec = TaskSpec.model_validate(common.task_spec_blob(attempt["task_id"]))
        except Exception as error:
            return {**attempt, "status": "failed", "stage": "spec", "detail": str(error)[:500]}
        endpoint = endpoints[index % len(endpoints)]
        logger.info("[%d/%d] %s %s", index + 1, len(rows), attempt["task_id"][:48], attempt["rollout_id"][:12])
        row_start = monotonic()
        if args.long_pivots or (
            args.round4 and args.family in {"polaris", "reasoning_gym", "stem_mcqa_rima", "if_calendar"}
        ):
            repair, tries = measure_from_pivot(row, spec, endpoint)
        else:
            repair, tries = repair_with_retries(row, spec, endpoint, args.steering, args.retries, round4=args.round4)
        record = {
            **attempt,
            "status": repair.status,
            "stage": repair.stage,
            "detail": repair.detail,
            "cut": repair.cut,
            "locate": repair.locate,
            "rewrite": repair.rewrite,
            "tail": repair.tail,
            "messages": repair.messages,
            "replay": repair.replay,
            "grade": repair.grade,
            "history": repair.history,
            "trials": repair.trials,
            "elapsed": monotonic() - row_start,
            "model": endpoint.model,
            "prompt_versions": {"locate": "v3" if args.round4 else "v2", "rewrite": "v3", "continue": "token-ids-v2"},
            "steering": args.steering or None,
            "retries_used": tries,
        }
        logger.info(
            "[%d/%d] status=%s reward=%s retries=%d",
            index + 1,
            len(rows),
            record["status"],
            (record["grade"] or {}).get("reward"),
            tries,
        )
        if repair.detail:
            logger.info("stage=%s detail=%s", repair.stage, repair.detail)
        return record

    if not rows or skipped:
        common.StoragePath(target).write_bytes(gzip.compress("\n".join(map(json.dumps, results)).encode()))
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(process, index, row) for index, row in enumerate(rows)]
        for future in as_completed(futures):
            batch = future.result()
            if batch is not None:
                results.append(batch)
                common.StoragePath(target).write_bytes(
                    gzip.compress("\n".join(json.dumps(row) for row in results).encode())
                )
    logger.info("wrote %s rows=%d", target, len(results))
    logger.info("family=%s elapsed=%.1f", args.family, monotonic() - started)


if __name__ == "__main__":
    main()
