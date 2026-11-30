# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Machine-less solve-review over recorded solver trials and shared author revision builder."""

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

from pydantic import TypeAdapter
from rolloutengine.models import Rollout
from taskcompendium.grading_result import GradeResult
from taskcompendium.models import format_conversation

from taskforge.config import TaskforgeConfig
from taskforge.effects.context import Context
from taskforge.effects.events import Billing
from taskforge.harness.loop import AgenticHarness
from taskforge.harness.protocol import Returned, Stopped, Tool
from taskforge.harness.role import Fresh, Visit, sitting
from taskforge.harness.tools.evidence import (
    TASK,
    TRIAL,
    Evidence,
    ReportTool,
    Source,
    evidence_tools,
    resource_sources,
    text_source,
)
from taskforge.harness.tools.submit import RevisedSubmitTool, SubmitTool
from taskforge.models import (
    CONTROLS,
    Accept,
    Confirm,
    Decision,
    EvidenceKind,
    MissingEvidence,
    Modify,
    Response,
    ReviewEnd,
    ReviewFinding,
    SolveReview,
    Submission,
    TrialResult,
    Workpiece,
    unique_findings,
)
from taskforge.policy import Policy
from taskforge.proposal import TaskProposal, render
from taskforge.resources.runtime import Resources
from taskforge.stages.rules import combined_trials, solved, task_manifest

_GRADE_ADAPTER = TypeAdapter(GradeResult | None)
_FATES = {
    Response.REQUESTED: "given to the author, who has not answered yet",
    Response.REVISED: "given to the author, who revised the task",
    Response.DECLINED: "the author declined it: {reason}",
    Response.STOPPED: "given to the author, who stopped without resubmitting",
}
_DISCARDED = "; the driver then restored the version before that attempted fix, so this submission does not carry it"


def _dump_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _render_message(message: Mapping[str, object]) -> str:
    reply = message.get("tool_call_id")
    parts = [f"{message.get('role', '?')}" + (f" (reply to {reply})" if reply else "") + ":"]
    for key in ("reasoning_content", "reasoning"):
        if isinstance(reasoning := message.get(key), str) and reasoning:
            parts.append(f"[reasoning] {reasoning}")
    if content := message.get("content"):
        parts.append(content if isinstance(content, str) else _dump_json(content))
    calls = message.get("tool_calls")
    for call in calls if isinstance(calls, list) else ():
        parts.append(f"[tool call] {_dump_json(call)}")
    return "\n".join(parts)


def trial_source(trial: TrialResult, rollout: Rollout | None) -> Source:
    """Build one evidence ``Source`` for ``trial``: messages, interruption marker, and grade."""
    messages = () if rollout is None else tuple(_render_message(m) for c in rollout.conversations for m in c.messages)
    failure = None if rollout is None else rollout.failure
    if messages and failure:
        messages = (*messages, f"[interrupted: the recording ends here ({failure.exception_type})]")
    grade = _GRADE_ADAPTER.dump_python(trial.grade, mode="json")
    parts = (*messages, "grader:\n" + _dump_json({"cause": trial.cause, "detail": trial.detail, "grade": grade}))
    if rollout is None or not messages:
        why = (
            "its recording holds no messages" if rollout else trial.detail or (trial.grade.error if trial.grade else "")
        )
        ended = f"no transcript ({why or trial.cause}); the grade is all there is"
    else:
        ended = f"stop={rollout.stop_reason}" + (
            f", interrupted: the recorder kept the prefix before {failure.exception_type}" if failure else ""
        )
    status = "ungraded" if trial.grade is None else f"{trial.grade.status} reward={trial.grade.reward}"
    summary = (
        f"{TRIAL}{trial.trial}: {status} cause={trial.cause} {ended}; parts={len(parts)} chars={sum(map(len, parts))}"
    )
    return Source(f"{TRIAL}{trial.trial}", summary, parts)


def task_sources(submission: Submission) -> tuple[Source, ...]:
    """Build ``task/*`` and ``resource/<role>/*`` evidence sources for ``submission``."""
    task = submission.task
    return (
        text_source(f"{TASK}task.json", task_manifest(task)),
        text_source(f"{TASK}prompt.md", format_conversation(task.context.events)),
        text_source(f"{TASK}controls.json", CONTROLS.dump_json(submission.controls, indent=1).decode()),
        *resource_sources(task),
    )


def build_evidence(
    submission: Submission, trials: Sequence[tuple[TrialResult, Rollout | None]], output_chars: int
) -> Evidence:
    """Build the read-only ``Evidence`` index over ``trials`` and ``submission``."""
    sources = (*(trial_source(t, r) for t, r in trials), *task_sources(submission))
    return Evidence.build(sources, frozenset(t.trial for t, _ in trials if not solved(t)), output_chars)


def revision_findings(decision: Modify) -> tuple[ReviewFinding, ...]:
    """Return the ordered review findings (revise first, then notes) sent to the author."""
    return (*decision.review, *decision.notes)


def finding_lines(findings: Sequence[ReviewFinding], start: int = 0) -> str:
    """Render ``findings`` numbered from ``start`` with their quoted evidence."""
    return "\n".join(
        f"{n}. [{f.kind}] {f.description}\n   Edit: {f.edit}\n"
        + "\n".join(f"   Evidence {c.source} #{c.start}..{c.end}: {c.quote}" for c in f.citations)
        for n, f in enumerate(findings, start)
    )


def render_revision_prompt(decision: Modify, policy: Policy, *, final_ordinal: int = 0, final_budget: int = 0) -> str:
    """Build the author's revision prompt with finding indices aligned to ``revision_findings``."""
    detail = "\n".join(decision.findings)
    if decision.review:
        detail += "\n\n" + policy.prompt("author.review").render(findings=finding_lines(decision.review, 0))
    if decision.notes:
        detail += "\n\n" + policy.prompt("author.notes").render(
            notes=finding_lines(decision.notes, len(decision.review))
        )
    kind = "the final review" if decision.final else "review"
    prompt = policy.prompt("author.revision").render(kind=kind, detail=detail)
    return f"{prompt}\n\nThis is final revision {final_ordinal} of {final_budget}." if decision.final else prompt


def revision_submit_tool(base: SubmitTool, decision: Decision | None) -> SubmitTool | RevisedSubmitTool:
    """Wrap ``base`` with ``RevisedSubmitTool`` using the exact ordering of ``revision_findings``."""
    if isinstance(decision, Modify) and (sent := revision_findings(decision)):
        return RevisedSubmitTool(base, sent)
    return base


async def solve_review(
    ctx: Context,
    config: TaskforgeConfig,
    resources: Resources,
    proposal: TaskProposal,
    submission: Submission,
    trials: Sequence[tuple[TrialResult, Rollout | None]],
    *,
    prompts: str = "solve_review",
    report: Callable[[Evidence], Tool[object]] = ReportTool,
    previous: str = "",
    bills: Billing = Billing.SOLVE_REVIEW,
    index: Evidence | None = None,
) -> SolveReview:
    """Run a machine-less solve-review over ``trials`` of ``submission``."""
    policy = config.policy
    index = build_evidence(submission, trials, policy.settings.tools.output_chars) if index is None else index
    has_messages = {t.trial: len(index.sources[f"{TRIAL}{t.trial}"].parts) > 1 for t, _ in trials}
    cut = [t.trial for t, r in trials if not has_messages[t.trial] or (r is not None and r.failure is not None)]
    missing = (MissingEvidence(EvidenceKind.TRANSCRIPTS, f"solver trials {cut} have no complete transcript"),) * bool(
        cut
    )
    if not any(has_messages.values()):
        return SolveReview(index.version, ReviewEnd.SKIPPED, missing=missing)
    user_body = policy.prompt(f"{prompts}.user").render(
        task=task_manifest(submission.task), proposal=render(proposal), evidence=index.listing(), previous=previous
    )
    opening = Fresh(policy.prompt(f"{prompts}.system").template, f"{user_body}\n\nEvidence version: {index.version}")
    role = config.solve_review
    if isinstance(role.harness, AgenticHarness):
        role = replace(role, harness=replace(role.harness, nudge=policy.prompt(f"{prompts}.nudge").template))
    visit = Visit(prompts, None, tools=evidence_tools(index, report), bills=bills)
    async with sitting(ctx, role, visit, resources) as run:
        outcome = await run(opening)
    if isinstance(outcome, Returned) and isinstance(outcome.payload, SolveReview):
        return replace(outcome.payload, missing=missing)
    reason = outcome.summary if isinstance(outcome, Stopped) else f"expected report, got {type(outcome).__name__}"
    return SolveReview(
        index.version,
        ReviewEnd.NO_REPORT,
        missing=(MissingEvidence(EvidenceKind.SOLVE_REVIEW, f"solve-review ended without a report: {reason}"), *missing),
    )


def _fate(workpiece: Workpiece, index: int, finding: ReviewFinding, *, note: bool) -> str:
    response = next((r for r in reversed(workpiece.responses) if (r.review, r.finding) == (index, finding)), None)
    if response is not None:
        sent = _FATES[response.response].format(reason=response.reason) + (_DISCARDED if response.discarded else "")
        return sent.replace("given to the author", "given to the author as an optional note") if note else sent
    if any(isinstance(d, Accept | Confirm) and finding in d.notes for d in workpiece.decisions):
        return "recorded as a note on the acceptance"
    return "not acted on"


def earlier_reports(workpiece: Workpiece) -> str:
    """Format every earlier solve-review of ``workpiece`` and what became of each finding."""
    current = workpiece.submission.digest if workpiece.submission else None
    blocks: list[str] = []
    for index, result in enumerate(workpiece.evidence):
        if (review := result.review) is None:
            continue
        kind = "Solve-review" if result.confirms is None else "Final review"
        subject = "this submission" if result.task_digest == current else "an earlier submission"
        head = f"{kind} of validation record {index} ({subject}, {len(combined_trials(workpiece, result))} trials):"
        if review.end is not ReviewEnd.REPORTED:
            blocks.append(f"{head} no report ({'; '.join(m.detail for m in review.missing)})")
            continue
        lines = [
            f"- [{f.kind}] {f.description} Edit: {f.edit} Outcome: {_fate(workpiece, index, f, note=f in review.notes)}."
            for f in (*review.findings, *review.notes)
        ]
        blocks.append("\n".join((head, *lines)) if lines else f"{head} no findings.")
    return "\n\n".join(blocks) or "No earlier solve-review reports."


def shipped_notes(index: Evidence, findings: Sequence[ReviewFinding]) -> tuple[ReviewFinding, ...]:
    """Keep each unique finding whose citations still check against ``index``."""
    return unique_findings(index.check_findings(findings)[0])
