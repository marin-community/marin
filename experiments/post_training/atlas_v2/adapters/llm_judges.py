# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Concrete Stage 6 Failure-Triage Judge and Stage 7 QC Panel Judge adapters.

Stage 7 QC delegates directly to the canonical assessment pipeline:
`taskcompendium.pipeline.assessment`, `taskcompendium.pipeline.assessment_review`,
`taskcompendium.pipeline.chat_requests`, `finestore.rl.curation.SourceQualityResult`,
`marin.inference.openai_chat.OpenAIChatClient`, and `experiments.post_training.glm`.
"""

import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict
from functools import partial
from typing import Any, Protocol

from finestore.rl.curation import SourceQualityResult, Verdict
from marin.inference.openai_chat import OpenAIChatClient
from taskcompendium.pipeline.assessment import AssessmentSampling, TaskJudgment, prepare_assessment
from taskcompendium.pipeline.assessment_review import (
    ASSESSMENT_RUBRIC,
    TOOL_NAME,
    AssessmentModel,
    grade_assessment,
)
from taskcompendium.pipeline.chat_requests import ChatClient, chat_output
from taskcompendium.pipeline.review_requests import typed_batch_records
from taskcompendium.task_key import format_task_key
from zephyr.context import ZephyrContext

from experiments.post_training.atlas_v2.models import TaskSpec, TriageClassification, normalize_qc_result
from experiments.post_training.atlas_v2.stages.qc_review import QcPanelJudgment
from experiments.post_training.atlas_v2.stages.runtime_check import (
    ControlFailure,
    FailureTriageDecision,
    TriageSummary,
)
from experiments.post_training.glm import GLM_REQUEST_TIMEOUT, resolve_glm_base_url

TRIAGE_SYSTEM_PROMPT = (
    "You are an RL dataset runtime failure-triage judge. For each failed task, classify the root cause "
    "as either 'deterministic_source_causal' (caused by the dataset task/oracle/grader) or "
    "'infra_or_non_source' (caused by sandbox, disk, network, timeout, harness, or ambiguous cause). "
    "When uncertain, ALWAYS choose 'infra_or_non_source'. Respond strictly with JSON: "
    '{"decisions": [{"task_id": "...", "classification": "...", "signature": "...", "diagnosis": "..."}]}'
)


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


def run_taskcompendium_assessment(
    context: ZephyrContext,
    *,
    curated_root: str,
    inputs_root: str,
    output_root: str,
    cache_root: str,
    sampling: AssessmentSampling,
    model: AssessmentModel,
    token: str,
    rubric: str = ASSESSMENT_RUBRIC,
    base_url: str | None = None,
    relay_job: str | None = None,
    max_concurrent: int = 8,
) -> None:
    """Run origin/main's exact prepare_assessment + grade_assessment pipeline over OpenAIChatClient."""
    prepare_assessment(
        context,
        curated_root=curated_root,
        sampling=sampling,
        output_root=inputs_root,
    )
    resolved_base_url = base_url or resolve_glm_base_url(relay_job)
    submit = partial(
        chat_output,
        OpenAIChatClient(resolved_base_url, token, timeout=GLM_REQUEST_TIMEOUT),
        max_concurrent=max_concurrent,
    )
    grade_assessment(
        context,
        curated_root=curated_root,
        inputs_root=inputs_root,
        rubric=rubric,
        model=model,
        submit=submit,
        cache_root=cache_root,
        output_root=output_root,
    )


class QcPanelJudge:
    """Stage 7 QC judge delegating to taskcompendium.pipeline.assessment_review and SourceQualityResult."""

    def __init__(
        self,
        chat_client: ChatClient,
        *,
        model: AssessmentModel | None = None,
        model_id: str | None = None,
        rubric: str = ASSESSMENT_RUBRIC,
        max_concurrent: int = 8,
    ) -> None:
        if model is None:
            if not model_id:
                raise ValueError("QcPanelJudge requires either model or model_id")
            model = AssessmentModel(model=model_id, revision=model_id)
        self._chat_client = chat_client
        self._model = model
        self._rubric = rubric
        self._max_concurrent = max_concurrent

    @property
    def model_id(self) -> str:
        return self._model.model

    def review_panel(self, tasks: list[TaskSpec]) -> QcPanelJudgment:
        if not tasks:
            raise ValueError("QcPanelJudge.review_panel requires a non-empty task panel")

        schema = TaskJudgment.model_json_schema()
        requests: list[dict[str, Any]] = []
        allowed_by_task: dict[str, set[str]] = {}
        for task in tasks:
            evidence = {
                "task": {
                    "task_id": task.task_id,
                    "prompt": task.prompt,
                    "grader_type": task.grader_type.value,
                    "has_reference": bool(task.reference_solution),
                },
            }
            allowed = sorted({*evidence, "curation"})
            allowed_by_task[task.task_id] = set(allowed)
            task_schema = json.loads(json.dumps(schema))
            task_schema["properties"]["evidence_ids"]["items"] = {"type": "string", "enum": allowed}
            requests.append(
                {
                    "custom_id": task.task_id,
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": self._model.model,
                        "messages": [
                            {"role": "system", "content": self._rubric},
                            {
                                "role": "user",
                                "content": json.dumps(
                                    {
                                        "task_id": task.task_id,
                                        "cohort": "admitted",
                                        "evidence": evidence,
                                        "allowed_evidence_ids": allowed,
                                    },
                                    ensure_ascii=False,
                                    sort_keys=True,
                                ),
                            },
                        ],
                        "tools": [
                            {
                                "type": "function",
                                "function": {
                                    "name": TOOL_NAME,
                                    "description": "Record a cited task assessment",
                                    "strict": True,
                                    "parameters": task_schema,
                                },
                            }
                        ],
                        "tool_choice": {"type": "function", "function": {"name": TOOL_NAME}},
                        "parallel_tool_calls": False,
                        "max_tokens": self._model.max_tokens,
                    },
                }
            )

        output = chat_output(self._chat_client, requests, max_concurrent=self._max_concurrent)

        def _validate(raw_args: str, task_id: str) -> TaskJudgment:
            judgment = TaskJudgment.model_validate(json.loads(raw_args))
            if not set(judgment.evidence_ids).issubset(allowed_by_task[task_id]):
                raise ValueError("Judgment cites unknown evidence sections")
            return judgment

        records = typed_batch_records(
            output.output,
            [t.task_id for t in tasks],
            tool_name=TOOL_NAME,
            validate=_validate,
            identity_error="Assessment task ID does not match the request",
        )

        source_by_task = {
            t.task_id: str(t.metadata["source_id"])
            for t in tasks
            if isinstance(t.metadata.get("source_id"), str) and str(t.metadata["source_id"]).strip()
        }
        rows: list[dict[str, Any]] = []
        defective_ids: list[str] = []
        defect_counts: Counter[str] = Counter()
        unavailable_count = 0
        uncertain_count = 0

        for rec in records:
            value = rec.value
            source_id = source_by_task.get(rec.task_id)
            task_key_fields = {"task_key": format_task_key(source_id, rec.task_id)} if source_id is not None else {}
            if value is None:
                unavailable_count += 1
                rows.append(
                    {
                        "task_id": rec.task_id,
                        **task_key_fields,
                        "verdict": Verdict.UNKNOWN.value,
                        "defective": False,
                        "explanation": rec.detail or "Judgment unavailable",
                        "evidence_ids": [],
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
                    **task_key_fields,
                    "verdict": value.verdict.value,
                    "defective": is_issue,
                    "explanation": value.explanation,
                    "evidence_ids": list(value.evidence_ids),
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
        if quality.verdict == Verdict.UNKNOWN:
            raise ValueError(
                f"QC assessment produced inconclusive verdict (reviewed={reviewed}, "
                f"unavailable={unavailable_count}, uncertain={uncertain_count})"
            )

        return QcPanelJudgment(
            verdict=normalize_qc_result(quality.verdict.value),
            defective_task_ids=sorted(defective_ids),
            defect_counts=dict(defect_counts),
            rows=rows,
            unavailable_count=quality.unavailable_count,
            uncertain_count=quality.uncertain_count,
        )
