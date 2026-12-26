# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Runtime failure triage and task quality assessment judges for Atlas."""

import json
import logging
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict
from typing import Any, Protocol

from finestore.rl.curation import Cohort, SourceQualityResult, Verdict
from marin.inference.openai_chat import OpenAIChatClient
from taskcompendium.pipeline.assessment_review import (
    ASSESSMENT_RUBRIC,
    AssessmentModel,
)
from taskcompendium.pipeline.assessment_review import (
    _records as assessment_records,
)
from taskcompendium.pipeline.assessment_review import (
    _request as assessment_request,
)
from taskcompendium.pipeline.chat_requests import ChatClient, chat_output

from experiments.post_training.atlas_v2.models import TaskSpec, TriageClassification, normalize_qc_result
from experiments.post_training.atlas_v2.stages.qc_review import QcPanelJudgment
from experiments.post_training.atlas_v2.stages.runtime_check import (
    ControlFailure,
    FailureTriageDecision,
    TriageSummary,
)

TRIAGE_SYSTEM_PROMPT = (
    "You are an RL dataset runtime failure-triage judge. For each failed task, classify the root cause "
    "as either 'deterministic_source_causal' (caused by the dataset task/oracle/grader) or "
    "'infra_or_non_source' (caused by sandbox, disk, network, timeout, harness, or ambiguous cause). "
    "When uncertain, ALWAYS choose 'infra_or_non_source'. Respond strictly with JSON: "
    '{"decisions": [{"task_id": "...", "classification": "...", "signature": "...", "diagnosis": "..."}]}'
)

# Fits Qwen3.6-35B-A3B's 256k-token context alongside rubric, grader spec, and output tokens
# without truncating long-context tasks such as mrcr-32k (~130k chars) or mrcr-65k (~260k chars).
DEFAULT_MAX_PROMPT_CHARS = 700_000
MAX_GRADER_CONFIG_CHARS = 64_000
MAX_REFERENCE_PREVIEW_CHARS = 4_000

# One triage request covers every failure in the stage, so it carries a long payload and a low
# temperature; a short client timeout turns a slow answer into an all-infra fail-safe that blocks
# the source. The r6 wave lost its Go triage to a single 60s read timeout.
TRIAGE_ATTEMPTS = 2

logger = logging.getLogger(__name__)

TRUNCATION_RUBRIC_ADDENDUM = (
    "\n\nEvidence-packet truncation rule: a truncation marker (such as '...[truncated middle]...') "
    "or an entry in `omissions` is an evidence-packet size limitation, NEVER a defect in the "
    "underlying task. If the target item or context required to verify answerability may lie "
    "inside an omitted span, you MUST return verdict='unknown' (never 'bad' or 'some_issues')."
)


def _truncate_nested(obj: Any, max_str: int = 4_000) -> Any:
    if isinstance(obj, str):
        return obj if len(obj) <= max_str else obj[:max_str] + f"...[truncated {len(obj) - max_str} chars]"
    if isinstance(obj, Mapping):
        return {k: _truncate_nested(v, max_str) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_truncate_nested(v, max_str) for v in obj[:64]]
    return obj


def _compact_grader_config(grader_config: Mapping[str, Any]) -> dict[str, Any]:
    """Return grader_config preserving verifyit grader spec and answer_format within budget."""
    raw = json.dumps(grader_config, ensure_ascii=False, sort_keys=True)
    if len(raw) <= MAX_GRADER_CONFIG_CHARS:
        return dict(grader_config)
    compact: dict[str, Any] = {}
    for key, value in grader_config.items():
        if key == "taskcompendium_spec" and isinstance(value, Mapping):
            sub: dict[str, Any] = {
                k: value[k]
                for k in ("grader", "answer_format", "answer_type", "final_tools", "intended_use")
                if k in value
            }
            if isinstance(sub.get("grader"), Mapping):
                sub["grader"] = {k: v for k, v in sub["grader"].items() if k != "placement"}
            compact[key] = _truncate_nested(sub)
        else:
            compact[key] = _truncate_nested(value)
    return compact


def build_qc_packet(
    task: TaskSpec,
    *,
    max_prompt_chars: int = DEFAULT_MAX_PROMPT_CHARS,
) -> dict[str, Any]:
    """Build a bounded QC evidence packet with full grader_config and context-aware prompt sizing."""
    prompt = task.prompt
    omissions: list[dict[str, Any]] = []
    if len(prompt) > max_prompt_chars:
        half = max_prompt_chars // 2
        omissions.append(
            {
                "field": "prompt",
                "original_chars": len(prompt),
                "kept_prefix": half,
                "kept_suffix": half,
            }
        )
        prompt = prompt[:half] + "\n...[truncated middle]...\n" + prompt[-half:]

    ref = task.reference_solution
    if ref is not None and len(ref) > MAX_REFERENCE_PREVIEW_CHARS:
        ref = ref[:MAX_REFERENCE_PREVIEW_CHARS] + "…"

    task_payload: dict[str, Any] = {
        "task_id": task.task_id,
        "prompt": prompt,
        "grader_type": task.grader_type.value,
        "grader_config": _compact_grader_config(task.grader_config),
        "has_reference": bool(task.reference_solution),
    }
    if ref is not None:
        task_payload["reference_preview"] = ref

    return {
        "task_id": task.task_id,
        "cohort": Cohort.ADMITTED.value,
        "packet_json": json.dumps({"task": task_payload}, ensure_ascii=False),
        "omissions": omissions,
    }


class CompletionClient(Protocol):
    """Minimal injectable LLM completion interface for offline-testable judges."""

    def complete(self, *, system_prompt: str, user_prompt: str, model: str) -> str: ...


class ChatTransport(Protocol):
    """Single-request OpenAI chat transport matching marin.inference.openai_chat.OpenAIChatClient."""

    def complete(self, body: Mapping[str, Any]) -> dict[str, Any]: ...


class OpenAICompatibleLlmClient:
    """CompletionClient backed by marin.inference.openai_chat.OpenAIChatClient with explicit parameters."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        timeout: float = 60.0,
        priority: str = "bulk",
        temperature: float = 0.0,
        transport: ChatTransport | None = None,
    ) -> None:
        self._transport: ChatTransport = (
            transport
            if transport is not None
            else OpenAIChatClient(base_url=base_url, token=api_key, timeout=timeout, priority=priority)
        )
        self._temperature = temperature

    def complete(self, *, system_prompt: str, user_prompt: str, model: str) -> str:
        response = self._transport.complete(
            {
                "model": model,
                "temperature": self._temperature,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
        )
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("Chat completion response missing non-empty 'choices'")
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise ValueError("Chat completion response missing string message content")
        return content


def _strip_code_fences(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return text


class RuntimeFailureTriageJudge:
    """Stage 6 mandatory LLM triage judge with fail-safe default to infra_or_non_source."""

    def __init__(self, client: CompletionClient, *, model_pin: str) -> None:
        self._client = client
        self._model_pin = model_pin

    @property
    def model_pin(self) -> str:
        return self._model_pin

    def _fallback_all_infra(self, failures: list[ControlFailure], reason: str) -> TriageSummary:
        return TriageSummary(
            decisions=[
                FailureTriageDecision(
                    task_id=f.task_id,
                    classification=TriageClassification.INFRA_OR_NON_SOURCE,
                    signature="triage_judge_failsafe",
                    diagnosis=reason,
                )
                for f in failures
            ]
        )

    def judge(self, *, failures: list[ControlFailure], backend: str) -> TriageSummary:
        if not failures:
            return TriageSummary()

        user_payload = json.dumps(
            {"backend": backend, "failures": [asdict(f) for f in failures]},
            sort_keys=True,
        )
        parsed: Any = None
        last_error: Exception | None = None
        for attempt in range(1, TRIAGE_ATTEMPTS + 1):
            try:
                raw = self._client.complete(
                    system_prompt=TRIAGE_SYSTEM_PROMPT,
                    user_prompt=user_payload,
                    model=self._model_pin,
                )
                parsed = json.loads(_strip_code_fences(raw))
                break
            except Exception as exc:
                last_error = exc
                if attempt < TRIAGE_ATTEMPTS:
                    logger.warning("triage judge attempt %d failed (%s); retrying", attempt, exc)
        if parsed is None:
            return self._fallback_all_infra(
                failures,
                f"triage judge error (fail-safe to infra) after {TRIAGE_ATTEMPTS} attempts: {last_error}",
            )

        raw_decisions = parsed.get("decisions") if isinstance(parsed, dict) else None
        if not isinstance(raw_decisions, list):
            return self._fallback_all_infra(failures, "triage judge returned malformed schema")

        by_task: dict[str, dict[str, Any]] = {}
        for item in raw_decisions:
            if isinstance(item, dict) and item.get("task_id"):
                by_task[str(item["task_id"])] = item

        decisions: list[FailureTriageDecision] = []
        for failure in failures:
            entry = by_task.get(failure.task_id)
            if entry is None:
                decisions.append(
                    FailureTriageDecision(
                        task_id=failure.task_id,
                        classification=TriageClassification.INFRA_OR_NON_SOURCE,
                        signature="triage_missing_decision",
                        diagnosis="judge omitted task_id; failing safe to infra_or_non_source",
                    )
                )
                continue
            raw_cls = str(entry.get("classification") or "")
            try:
                classification = TriageClassification(raw_cls)
            except ValueError:
                classification = TriageClassification.INFRA_OR_NON_SOURCE
            decisions.append(
                FailureTriageDecision(
                    task_id=failure.task_id,
                    classification=classification,
                    signature=str(entry.get("signature") or "ambiguous_runtime_failure"),
                    diagnosis=str(entry.get("diagnosis") or "no diagnosis provided"),
                )
            )
        return TriageSummary(decisions=decisions)


class QcPanelJudge:
    """Review a panel of retained Atlas tasks with cited judgments."""

    def __init__(
        self,
        chat_client: ChatClient,
        *,
        model: AssessmentModel | None = None,
        model_id: str | None = None,
        rubric: str = ASSESSMENT_RUBRIC,
        max_concurrent: int = 8,
        max_prompt_chars: int = DEFAULT_MAX_PROMPT_CHARS,
    ) -> None:
        if model is None:
            if not model_id:
                raise ValueError("QcPanelJudge requires either model or model_id")
            model = AssessmentModel(model=model_id, revision=model_id, max_tokens=32768)
        self._chat_client = chat_client
        self._model = model
        self._rubric = (
            rubric if "Evidence-packet truncation rule:" in rubric else f"{rubric}{TRUNCATION_RUBRIC_ADDENDUM}"
        )
        self._max_concurrent = max_concurrent
        self._max_prompt_chars = max_prompt_chars

    @property
    def model_id(self) -> str:
        return self._model.model

    def review_panel(self, tasks: list[TaskSpec]) -> QcPanelJudgment:
        if not tasks:
            raise ValueError("QcPanelJudge.review_panel requires a non-empty task panel")

        packets: dict[str, dict[str, Any]] = {}
        requests_by_id: dict[str, dict[str, Any]] = {}
        for task in tasks:
            packet = build_qc_packet(task, max_prompt_chars=self._max_prompt_chars)
            packets[task.task_id] = packet
            requests_by_id[task.task_id] = assessment_request(
                packet,
                curation={"source_id": task.metadata.get("source_id")},
                rubric=self._rubric,
                model=self._model.model,
                max_tokens=self._model.max_tokens,
            )

        # Retry unavailable task judgments up to max_attempts (matching assessment_review._grade_shard).
        pending_ids = list(packets)
        resolved: dict[str, Any] = {}
        coerced: set[str] = set()
        for _attempt in range(1, max(1, self._model.max_attempts) + 1):
            if not pending_ids:
                break
            attempt_packets = {tid: packets[tid] for tid in pending_ids}
            attempt_requests = [requests_by_id[tid] for tid in pending_ids]
            output = chat_output(self._chat_client, attempt_requests, max_concurrent=self._max_concurrent)
            attempt_coerced: set[str] = set()
            attempt_records = assessment_records(output.output, attempt_packets, coerced=attempt_coerced)
            next_pending: list[str] = []
            for rec in attempt_records:
                resolved[rec.task_id] = rec
                if rec.value is None:
                    next_pending.append(rec.task_id)
                elif rec.task_id in attempt_coerced:
                    coerced.add(rec.task_id)
            pending_ids = next_pending

        records = [resolved[task.task_id] for task in tasks]

        rows: list[dict[str, Any]] = []
        defective_ids: list[str] = []
        defect_counts: Counter[str] = Counter()
        unavailable_reasons: Counter[str] = Counter()
        unavailable_count = 0
        uncertain_count = 0

        for rec in records:
            value = rec.value
            if value is None:
                unavailable_count += 1
                unavailable_reasons[rec.detail or "Judgment unavailable"] += 1
                rows.append(
                    {
                        "task_id": rec.task_id,
                        "verdict": Verdict.UNKNOWN.value,
                        "defective": False,
                        "explanation": rec.detail or "Judgment unavailable",
                        "evidence_ids": [],
                        "coercions": [],
                    }
                )
                continue
            if value.verdict == Verdict.UNKNOWN:
                uncertain_count += 1
            is_issue = value.verdict in (Verdict.SOME_ISSUES, Verdict.BAD)
            if is_issue:
                defective_ids.append(rec.task_id)
                defect_counts[value.verdict.value] += 1
            rows.append(
                {
                    "task_id": rec.task_id,
                    "verdict": value.verdict.value,
                    "defective": is_issue,
                    "explanation": value.explanation,
                    "evidence_ids": list(value.evidence_ids),
                    "coercions": ["evidence_ids"] if rec.task_id in coerced else [],
                }
            )

        reviewed = len(tasks) - unavailable_count - uncertain_count
        quality = SourceQualityResult(
            reviewed=reviewed,
            issue_count=len(defective_ids),
            issues=sorted(defect_counts),
            repair_recommendation="",
            unavailable_count=unavailable_count,
            uncertain_count=uncertain_count,
        )
        if reviewed == 0 or (unavailable_count / reviewed) > 0.05:
            top_reasons = dict(unavailable_reasons.most_common(5))
            raise ValueError(
                f"QC assessment exceeded 5% unavailable tolerance (reviewed={reviewed}, "
                f"unavailable={unavailable_count}, uncertain={uncertain_count}, reasons={top_reasons})"
            )

        raw_verdict = "SOME_ISSUES" if quality.verdict == Verdict.UNKNOWN else quality.verdict.value
        return QcPanelJudgment(
            verdict=normalize_qc_result(raw_verdict),
            defective_task_ids=sorted(defective_ids),
            defect_counts=dict(defect_counts),
            rows=rows,
            unavailable_count=quality.unavailable_count,
            uncertain_count=quality.uncertain_count,
        )
