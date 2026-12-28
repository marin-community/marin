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
from pydantic import ValidationError
from taskcompendium.models import TaskSpec as CompendiumTaskSpec
from taskcompendium.pipeline.assessment import (
    TaskJudgment,
    bound_evidence,
    submission_contract,
    task_image_parts,
)
from taskcompendium.pipeline.assessment_review import (
    assessment_records,
    assessment_request,
)
from taskcompendium.pipeline.assessment_specs import AssessmentJudgeSpec
from taskcompendium.pipeline.chat_requests import ChatClient, chat_output
from taskcompendium.pipeline.review import review_payload
from taskcompendium.pipeline.review_requests import TypedBatchRecord

from experiments.post_training.atlas_v2.models import (
    TASKCOMPENDIUM_SPEC_KEY,
    TaskSpec,
    TriageClassification,
    normalize_qc_result,
)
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


class CompletionClient(Protocol):
    """Minimal injectable LLM completion interface for offline-testable judges."""

    def complete(self, *, system_prompt: str, user_prompt: str, model: str) -> str: ...


class ChatTransport(Protocol):
    """Single-request OpenAI chat transport matching marin.inference.openai_chat.OpenAIChatClient."""

    def complete(self, body: Mapping[str, Any]) -> dict[str, Any]: ...


QC_PACKET_BUDGET_CHARACTERS = 300_000
"""The evidence budget one QC request starts from.

A larger packet is rejected by the hosted judge endpoint (HTTP 400 between 300 k and 437 k
characters on a long-context task), so the budget stays inside that measured limit and every
section it shortens is recorded in ``omissions``.
"""
QC_PACKET_MAX_BYTES = 3_500_000
"""The encoded evidence ceiling, inside the transport's 4 MiB request budget and the judge window."""
QC_REVIEW_ATTEMPTS = 3
"""How many times a panel re-requests the tasks whose response did not parse."""
QC_RETRY_MAX_TOKENS = 8192
"""The completion budget a retried QC request climbs to, matching the review default."""
QC_EVIDENCE_SECTIONS = ("task", "grader", "reference", "submission")
QC_MIN_PACKET_CHARACTERS = 100_000
"""The smallest evidence budget the encoded-size guard climbs down to."""


def _encoded_bytes(value: dict[str, Any]) -> int:
    return len(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8"))


def qc_task_evidence(task: TaskSpec, budget: int = QC_PACKET_BUDGET_CHARACTERS) -> tuple[dict[str, Any], list[str]]:
    """Build the reviewer evidence for one retained task row, with its recorded omissions.

    A converted row carries the whole TaskCompendium TaskSpec, so the reviewer sees the answer
    contract, the resource roles and previews, and the grader. An archive-level row carries only
    the retained prompt plus its grader configuration and reference; those are the evidence the
    judge gets. Every section that a packet bound shortens is named in the omissions, because a
    truncated preview is never a task defect.
    """
    if not task.prompt.strip():
        raise ValueError(f"Retained task {task.task_id!r} has no prompt to review")
    spec = task.grader_config.get(TASKCOMPENDIUM_SPEC_KEY)
    omissions: list[str] = []
    if spec is not None:
        try:
            task_spec = CompendiumTaskSpec.model_validate(spec)
        except ValidationError:
            # A published release can carry a TaskSpec shape this schema no longer parses. Its
            # recorded text still quotes the public contract, so send it whole and say so.
            evidence = {"task": {"task_id": task.task_id, "prompt": task.prompt, "converted_task_spec": spec}}
            omissions.append(
                "task: the retained TaskSpec predates the current schema and is quoted as recorded, "
                "so resource roles and previews are unavailable"
            )
        else:
            evidence = {
                "task": review_payload(task_spec),
                "submission": asdict(submission_contract(task_spec)),
            }
    else:
        evidence = {"task": {"task_id": task.task_id, "prompt": task.prompt}}
        omissions.append("task: retained row carries no converted TaskSpec; the prompt is the public contract")
    grader = {key: value for key, value in task.grader_config.items() if key != TASKCOMPENDIUM_SPEC_KEY}
    if grader:
        evidence["grader"] = {**grader, "grader_type": task.grader_type.value}
    if task.reference_solution:
        evidence["reference"] = {"reference_solution": task.reference_solution}
    if task.dockerfile:
        evidence["environment"] = {"dockerfile": task.dockerfile}
    for section in QC_EVIDENCE_SECTIONS:
        if section in evidence:
            continue
        if section == "submission":
            omissions.append("submission: no converted TaskSpec, so no runtime answer-extraction contract")
        elif section == "grader":
            omissions.append("grader: the retained row records no grader configuration")
    bounded = bound_evidence(evidence, budget)
    # Multibyte prompts can exceed the request budget long before they exhaust the character
    # budget, so bound again on the encoded size the transport actually measures.
    while _encoded_bytes(bounded) > QC_PACKET_MAX_BYTES and budget > QC_MIN_PACKET_CHARACTERS:
        budget //= 2
        bounded = bound_evidence(evidence, budget)
    if bounded != evidence:
        omissions.append("evidence: bounded preview; the full value remains in the curation audit")
    return bounded, omissions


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
    """Review a panel of retained Atlas tasks with the pinned ``JudgeSpec`` it declares.

    Every request carries the retained task's own review evidence, not just its prompt: the
    TaskCompendium TaskSpec (answer contract, resource roles and previews, grader) when the
    row kept one, otherwise the grader configuration, the reference and the whole prompt that
    survived retention. Evidence larger than the packet budget degrades into head/tail
    previews with recorded omissions, so a reviewer never mistakes a packet bound for a task
    defect. Failed or unparseable responses are re-requested at a larger completion budget
    before a row is reported unavailable.
    """

    def __init__(
        self,
        chat_client: ChatClient,
        *,
        judge: AssessmentJudgeSpec,
        max_concurrent: int = 8,
        attempts: int = QC_REVIEW_ATTEMPTS,
        packet_characters: int = QC_PACKET_BUDGET_CHARACTERS,
    ) -> None:
        self._chat_client = chat_client
        self._judge = judge
        self._max_concurrent = max_concurrent
        self._attempts = attempts
        self._packet_characters = packet_characters

    @property
    def model_id(self) -> str:
        return self._judge.spec.model

    @property
    def judge_spec_id(self) -> str:
        return self._judge.spec_id

    def _image_parts(self, task: TaskSpec) -> list[dict[str, Any]]:
        """Attach image resources only for a reviewer that declares image input."""
        if not self._judge.accepts_images:
            return []
        spec = task.grader_config.get(TASKCOMPENDIUM_SPEC_KEY)
        if spec is None:
            return []
        return task_image_parts(CompendiumTaskSpec.model_validate(spec))

    def _packet(self, task: TaskSpec) -> dict[str, Any]:
        evidence, omissions = qc_task_evidence(task, self._packet_characters)
        if self._image_parts(task):
            omissions.append("images: attached as request image parts, not as evidence text")
        packet = {
            "task_id": task.task_id,
            "cohort": Cohort.ADMITTED.value,
            "packet_json": json.dumps(evidence, ensure_ascii=False, sort_keys=True),
            "omissions": omissions,
        }
        return packet

    def review_panel(self, tasks: list[TaskSpec]) -> QcPanelJudgment:
        if not tasks:
            raise ValueError("QcPanelJudge.review_panel requires a non-empty task panel")

        packets = {task.task_id: self._packet(task) for task in tasks}
        images = {task.task_id: self._image_parts(task) for task in tasks}
        curation = {task.task_id: {"source_id": task.metadata.get("source_id")} for task in tasks}
        pending = dict(packets)
        budgets = {task.task_id: self._judge.spec.max_completion_tokens for task in tasks}
        coerced: set[str] = set()
        outcomes: dict[str, TypedBatchRecord[TaskJudgment]] = {}

        for _ in range(self._attempts):
            if not pending:
                break
            requests = [
                assessment_request(
                    packet,
                    curation=curation[task_id],
                    rubric=self._judge.spec.system_prompt,
                    model=self._judge.spec.model,
                    max_tokens=budgets[task_id],
                    reasoning_effort=self._judge.spec.reasoning_effort,
                    images=images[task_id],
                )
                for task_id, packet in pending.items()
            ]
            output = chat_output(self._chat_client, requests, max_concurrent=self._max_concurrent)
            for record in assessment_records(output.output, pending, coerced=coerced):
                outcomes[record.task_id] = record
                if record.value is not None:
                    pending.pop(record.task_id)
                else:
                    budgets[record.task_id] = max(budgets[record.task_id], QC_RETRY_MAX_TOKENS)

        rows: list[dict[str, Any]] = []
        defective_ids: list[str] = []
        defect_counts: Counter[str] = Counter()
        unavailable_count = 0
        uncertain_count = 0

        for task in tasks:
            record = outcomes[task.task_id]
            value = record.value
            if value is None:
                unavailable_count += 1
                rows.append(
                    {
                        "task_id": record.task_id,
                        "verdict": Verdict.UNKNOWN.value,
                        "defective": False,
                        "explanation": record.detail or "Judgment unavailable",
                        "evidence_ids": [],
                        "coercions": [],
                    }
                )
                continue
            if value.verdict == Verdict.UNKNOWN:
                uncertain_count += 1
            is_issue = value.verdict in (Verdict.SOME_ISSUES, Verdict.BAD)
            if is_issue:
                defective_ids.append(record.task_id)
                defect_counts[value.verdict.value] += 1
            rows.append(
                {
                    "task_id": record.task_id,
                    "verdict": value.verdict.value,
                    "defective": is_issue,
                    "explanation": value.explanation,
                    "evidence_ids": list(value.evidence_ids),
                    "coercions": ["evidence_ids"] if record.task_id in coerced else [],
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
