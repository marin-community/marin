# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Separate-session and validate-tool arms, with pure budgeted transitions."""

from functools import partial
from types import MappingProxyType

from taskforge.config import Transitions, transition
from taskforge.harness.protocol import Returned, Stopped, Submitted
from taskforge.harness.tools.validate import ValidateRequest
from taskforge.model.llm import Message, Role, ToolCall
from taskforge.model.review import Abandon, Accept, BandOutcome, BandRules, Budget, Incomplete, Modify, Reject, Retry
from taskforge.model.stage import Stage
from taskforge.model.workpiece import Conversation, Generated, Repaired, Terminal, Workpiece
from taskforge.policy import Policy
from taskforge.stages.exits import Decided, Validated
from taskforge.stages.rules import assess, latest_complete_validation
from taskforge.stages.summary import validation_path, validation_summary


def submitted(wp: Workpiece, result: Submitted, *, band: BandRules | None = None) -> Workpiece:
    evidence = wp.evidence
    if band is not None:
        cached = latest_complete_validation(
            evidence, result.submission.digest, band, wp.origin, start=wp.reviewed_evidence
        )
        if cached is not None and evidence[-1].task_digest != result.submission.digest:
            evidence = (*evidence, cached[1])
    return wp.with_(submission=result.submission, session=result.session, evidence=evidence)


def returned(wp: Workpiece, result: Returned[ValidateRequest]) -> Workpiece:
    return wp.with_(submission=result.payload.submission, session=result.session)


def pending_validate(session: Conversation) -> ToolCall | None:
    answered = {message.tool_call_id for message in session.messages if message.role == "tool"}
    calls = (call for message in reversed(session.messages) for call in message.tool_calls)
    return next((call for call in calls if call.name == "validate" and call.id not in answered), None)


def validated(wp: Workpiece, result: Validated, *, tool: bool, workdir: str, output_chars: int) -> Workpiece:
    session = wp.session
    tool_validations = wp.tool_validations
    if tool and session is not None and (call := pending_validate(session)) is not None:
        content = validation_summary(result.result, validation_path(workdir, len(wp.evidence)), output_chars)
        message = Message(Role.TOOL, content, tool_call_id=call.id)
        session = Conversation((*session.messages, message), session.tool_schemas)
        tool_validations = (*tool_validations, result.result.task_digest)
    return wp.with_(evidence=(*wp.evidence, result.result), session=session, tool_validations=tool_validations)


def after_submit(wp: Workpiece, *, band: BandRules) -> Stage:
    """Reuse an unreviewed complete validation when the submitted draft digest was already validated in this round."""
    if wp.submission is None or len(wp.evidence) <= wp.reviewed_evidence:
        return Stage.VALIDATE
    latest = wp.evidence[-1]
    if latest.task_digest != wp.submission.digest:
        return Stage.VALIDATE
    if isinstance(assess(latest, band, wp.origin), Incomplete):
        return Stage.VALIDATE
    return Stage.REVIEW


def after_validation(wp: Workpiece) -> Stage:
    return Stage.AUTHOR if wp.session and wp.session.messages[-1].role == "tool" else Stage.REVIEW


def decided(wp: Workpiece, result: Decided, *, budget: Budget, policy: Policy) -> Workpiece:
    decision = result.decision
    if isinstance(decision, Modify) and wp.modify_rounds >= budget.max_modify_rounds:
        decision = Abandon(
            (f"budget.max_modify_rounds exhausted after {wp.modify_rounds} modify rounds", *decision.findings)
        )
    wp = wp.with_(decisions=(*wp.decisions, decision))
    match decision:
        case Accept():
            if decision.revert and wp.too_easy_baseline is None:
                raise ValueError("Cannot revert hardening without the too-easy baseline")
            return wp.with_(
                terminal=Terminal.ACCEPTED,
                submission=wp.too_easy_baseline if decision.revert else wp.submission,
                accepted_with=BandOutcome.TOO_EASY if decision.band is BandOutcome.TOO_EASY else None,
            )
        case Reject():
            return wp.with_(terminal=Terminal.REJECTED)
        case Abandon():
            return wp.with_(terminal=Terminal.ABANDONED)
        case Modify(findings):
            previous = wp.session
            match wp.origin:
                case Generated():
                    if previous is None:
                        raise ValueError("Cannot revise without an author session")
                    key = "author.revision"
                case Repaired():
                    key = "author.repair"
            if previous is None:
                # A task from another source has had no author yet; the author stage opens one from these findings.
                session = None
            else:
                system = tuple(message for message in previous.messages if message.role == "system")
                prompt = policy.prompt(key).render(kind="review", detail="\n".join(findings))
                session = Conversation((*system, Message(Role.USER, prompt)), previous.tool_schemas)
            return wp.with_(
                round=wp.round + 1,
                session=session,
                reviewed_evidence=len(wp.evidence),
                too_easy_baseline=(
                    wp.submission if decision.placement is BandOutcome.TOO_EASY else wp.too_easy_baseline
                ),
            )
        case Retry():
            return wp
        case Incomplete():
            return wp.with_(terminal=Terminal.HELD)


def after_review(wp: Workpiece) -> Stage | None:
    if wp.terminal is not None:
        return None
    return Stage.VALIDATE if isinstance(wp.decisions[-1], Retry) else Stage.AUTHOR


def stopped(wp: Workpiece, result: Stopped) -> Workpiece:
    decision = Abandon((f"author stopped: {result.summary}",))
    return wp.with_(session=result.session, terminal=Terminal.ABANDONED, decisions=(*wp.decisions, decision))


def transitions(arm: str, band: BandRules, budget: Budget, policy: Policy) -> Transitions:
    if arm not in ("S", "T"):
        raise ValueError(f"Unknown arm {arm!r}")
    reuse = arm == "T" and policy.setting("arm_t.reuse_validation", bool)
    edges = dict(
        (
            transition(
                Stage.AUTHOR,
                Submitted,
                partial(after_submit, band=band) if reuse else Stage.VALIDATE,
                partial(submitted, band=band) if reuse else submitted,
            ),
            transition(Stage.AUTHOR, Stopped, None, stopped),
            transition(
                Stage.VALIDATE,
                Validated,
                after_validation if arm == "T" else Stage.REVIEW,
                partial(
                    validated,
                    tool=arm == "T",
                    workdir=policy.setting("author.workdir", str),
                    output_chars=policy.setting("tools.output_chars", int),
                ),
            ),
            transition(Stage.REVIEW, Decided, after_review, partial(decided, budget=budget, policy=policy)),
        )
    )
    if arm == "T":
        key, edge = transition(Stage.AUTHOR, Returned, Stage.VALIDATE, returned)
        edges[key] = edge
    return MappingProxyType(edges)
