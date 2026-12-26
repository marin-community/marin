# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Runtime failure triage and task quality assessment judges for Atlas."""

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict
from typing import Any, Protocol

from finestore.rl.curation import Cohort, SourceQualityResult, Verdict
from marin.inference.openai_chat import OpenAIChatClient
from taskcompendium.pipeline.assessment_review import (
    ASSESSMENT_RUBRIC,
    AssessmentModel,
    assessment_records,
    assessment_request,
)
from taskcompendium.pipeline.chat_requests import ChatClient, chat_output

from experiments.post_training.atlas_v2.models import TaskSpec, TriageClassification, normalize_qc_result
from experiments.post_training.atlas_v2.stages.qc_review import MAX_QC_UNAVAILABLE_SHARE, QcPanelJudgment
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

TRUNCATION_RUBRIC_ADDENDUM = (
    "\n\nEvidence-packet truncation rule: a truncation marker (such as '...[truncated middle]...') "
    "or an entry in `omissions` is an evidence-packet size limitation, NEVER a defect in the "
    "underlying task. If the target item or context required to verify answerability may lie "
    "inside an omitted span, you MUST return verdict='unknown' (never 'bad' or 'some_issues')."
)

GRADER_SCOPE_RUBRIC_ADDENDUM = (
    "\n\nGrader-scope rule: ALWAYS judge each task against what its `grader_config` actually "
    "measures. When `grader_config` specifies a format- or markup-only mode (for example, "
    "`verifyit` `reasoning_markup`), judge ONLY whether the prompt elicits that format/markup "
    "behavior and whether the grader checks it correctly; references to unavailable workspace "
    "files, tools, or external data in mined prompt prefixes are NOT defects for a format-only "
    "grader."
)


def _compact_grader_config(grader_config: Mapping[str, Any]) -> dict[str, Any]:
    """Return grader_config preserving verifyit grader spec and answer_format without duplicating prompt context."""
    compact: dict[str, Any] = {}
    for key, value in grader_config.items():
        if key == "taskcompendium_spec" and isinstance(value, Mapping):
            compact[key] = {
                k: value[k]
                for k in ("grader", "answer_format", "answer_type", "final_tools", "intended_use")
                if k in value
            }
        else:
            compact[key] = value
    raw = json.dumps(compact, ensure_ascii=False, sort_keys=True)
    if len(raw) <= MAX_GRADER_CONFIG_CHARS:
        return compact
    return {
        k: v
        for k, v in compact.items()
        if k in ("recipe_name", "recipe_version", "taskcompendium_spec", "grader", "family", "turns")
    }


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
        try:
            raw = self._client.complete(
                system_prompt=TRIAGE_SYSTEM_PROMPT,
                user_prompt=user_payload,
                model=self._model_pin,
            )
            parsed = json.loads(_strip_code_fences(raw))
        except Exception as exc:
            return self._fallback_all_infra(failures, f"triage judge error (fail-safe to infra): {exc}")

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
                decisions.append(
                    FailureTriageDecision(
                        task_id=failure.task_id,
                        classification=TriageClassification.INFRA_OR_NON_SOURCE,
                        signature="triage_unparsed_classification",
                        diagnosis=(
                            f"judge returned unrecognized classification {raw_cls!r}; "
                            "failing safe to infra_or_non_source"
                        ),
                    )
                )
                continue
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
            model = AssessmentModel(model=model_id, revision=model_id)
        self._chat_client = chat_client
        self._model = model
        self._rubric = rubric
        if "Evidence-packet truncation rule:" not in self._rubric:
            self._rubric = f"{self._rubric}{TRUNCATION_RUBRIC_ADDENDUM}"
        if "Grader-scope rule:" not in self._rubric:
            self._rubric = f"{self._rubric}{GRADER_SCOPE_RUBRIC_ADDENDUM}"
        self._max_concurrent = max_concurrent
        self._max_prompt_chars = max_prompt_chars

    @property
    def model_id(self) -> str:
        return self._model.model

    def review_panel(self, tasks: list[TaskSpec]) -> QcPanelJudgment:
        if not tasks:
            raise ValueError("QcPanelJudge.review_panel requires a non-empty task panel")

        packets: dict[str, dict[str, Any]] = {}
        requests: list[dict[str, Any]] = []
        for task in tasks:
            packet = build_qc_packet(task, max_prompt_chars=self._max_prompt_chars)
            packets[task.task_id] = packet
            requests.append(
                assessment_request(
                    packet,
                    curation={"source_id": task.metadata.get("source_id")},
                    rubric=self._rubric,
                    model=self._model.model,
                    max_tokens=self._model.max_tokens,
                )
            )

        output = chat_output(self._chat_client, requests, max_concurrent=self._max_concurrent)
        coerced: set[str] = set()
        records = assessment_records(output.output, packets, coerced=coerced)

        rows: list[dict[str, Any]] = []
        defective_ids: list[str] = []
        defect_counts: Counter[str] = Counter()
        unavailable_count = 0
        uncertain_count = 0

        for rec in records:
            value = rec.value
            if value is None:
                unavailable_count += 1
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

        unavailable_share = unavailable_count / len(tasks)
        if unavailable_share > MAX_QC_UNAVAILABLE_SHARE:
            raise ValueError(
                f"QC assessment exceeded 5% unavailable tolerance "
                f"(unavailable={unavailable_count}/{len(tasks)}, uncertain={uncertain_count})"
            )

        reviewed = len(tasks) - unavailable_count - uncertain_count
        if reviewed > 0:
            # The verdict boundaries come from SourceQualityResult so the panel label never drifts
            # from the served catalog's own quality rule.
            quality = SourceQualityResult(
                reviewed=reviewed,
                issue_count=len(defective_ids),
                issues=sorted(defect_counts),
                repair_recommendation="",
                unavailable_count=unavailable_count,
                uncertain_count=uncertain_count,
            )
            verdict_label = quality.verdict.value
        else:
            # Complete review (<=5% unavailable) where all reviewed items were uncertain: never blocks admission.
            verdict_label = Verdict.SOME_ISSUES.value

        return QcPanelJudgment(
            verdict=normalize_qc_result(verdict_label),
            defective_task_ids=sorted(defective_ids),
            defect_counts=dict(defect_counts),
            rows=rows,
            unavailable_count=unavailable_count,
            uncertain_count=uncertain_count,
        )
