# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Concrete Stage 6 Failure-Triage Judge and Stage 7 QC Panel Judge adapters."""

import json
from collections.abc import Mapping
from dataclasses import asdict
from typing import Any, Protocol

from marin.inference.openai_chat import OpenAIChatClient

from experiments.post_training.atlas_v2.models import TaskSpec, TriageClassification
from experiments.post_training.atlas_v2.stages.qc_review import QcPanelJudgment
from experiments.post_training.atlas_v2.stages.runtime_check import (
    ControlFailure,
    FailureTriageDecision,
    TriageSummary,
)

VALID_QC_VERDICTS: frozenset[str] = frozenset({"Good", "Some issues", "Bad"})

TRIAGE_SYSTEM_PROMPT = (
    "You are an RL dataset runtime failure-triage judge. For each failed task, classify the root cause "
    "as either 'deterministic_source_causal' (caused by the dataset task/oracle/grader) or "
    "'infra_or_non_source' (caused by sandbox, disk, network, timeout, harness, or ambiguous cause). "
    "When uncertain, ALWAYS choose 'infra_or_non_source'. Respond strictly with JSON: "
    '{"decisions": [{"task_id": "...", "classification": "...", "signature": "...", "diagnosis": "..."}]}'
)

QC_SYSTEM_PROMPT = (
    "You are an RL dataset content quality reviewer. Evaluate each task in the panel for clarity, "
    "solvability, and grading alignment. Respond strictly with JSON: "
    '{"verdict": "Good|Some issues|Bad", "defective_task_ids": [...], '
    '"defect_counts": {"<category>": <int>}, "rows": [{"task_id": "...", "defective": bool, "note": "..."}]}'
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


class QcPanelJudge:
    """Stage 7 LLM content quality judge (SAMPLE or FULL panel; never excludes a source)."""

    def __init__(self, client: CompletionClient, *, model_id: str) -> None:
        self._client = client
        self._model_id = model_id

    @property
    def model_id(self) -> str:
        return self._model_id

    def review_panel(self, tasks: list[TaskSpec]) -> QcPanelJudgment:
        if not tasks:
            return QcPanelJudgment(verdict="Good", defective_task_ids=[], defect_counts={}, rows=[])

        user_payload = json.dumps(
            {
                "tasks": [
                    {
                        "task_id": t.task_id,
                        "prompt": t.prompt,
                        "grader_type": t.grader_type.value,
                        "has_reference": bool(t.reference_solution),
                    }
                    for t in tasks
                ]
            },
            sort_keys=True,
        )
        raw = self._client.complete(
            system_prompt=QC_SYSTEM_PROMPT,
            user_prompt=user_payload,
            model=self._model_id,
        )
        parsed = json.loads(_strip_code_fences(raw))
        if not isinstance(parsed, dict):
            raise ValueError("QC judge response must be a JSON object")

        verdict = str(parsed.get("verdict") or "Some issues")
        if verdict not in VALID_QC_VERDICTS:
            raise ValueError(f"Invalid QC verdict {verdict!r}; expected one of {sorted(VALID_QC_VERDICTS)}")

        valid_task_ids = {t.task_id for t in tasks}
        defective_ids = sorted(
            {str(tid) for tid in parsed.get("defective_task_ids") or [] if str(tid) in valid_task_ids}
        )
        raw_counts = parsed.get("defect_counts") or {}
        defect_counts = {str(k): int(v) for k, v in raw_counts.items()} if isinstance(raw_counts, dict) else {}
        rows = parsed.get("rows")
        if not isinstance(rows, list):
            rows = [{"task_id": t.task_id, "defective": t.task_id in defective_ids} for t in tasks]

        return QcPanelJudgment(
            verdict=verdict,
            defective_task_ids=defective_ids,
            defect_counts=defect_counts,
            rows=rows,
        )
