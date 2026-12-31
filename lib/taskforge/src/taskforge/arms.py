# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Separate-session and validate-tool arms, with pure budgeted transitions."""

from dataclasses import replace
from functools import partial
from types import MappingProxyType

from taskforge.config import Transitions, transition
from taskforge.harness.protocol import Returned, Stopped, Submitted
from taskforge.harness.tools.validate import ValidateRequest
from taskforge.model.llm import Message, Role, ToolCall
from taskforge.model.quality import QualityProfile
from taskforge.model.review import Abandon, Accept, BandOutcome, Budget, DifficultyUse, Incomplete, Modify, Reject, Retry
from taskforge.model.stage import Stage
from taskforge.model.workpiece import Conversation, Generated, Repaired, Terminal, Workpiece
from taskforge.policy import Policy
from taskforge.stages.exits import Decided, Validated
from taskforge.stages.quality_contract import QUALITY_PROFILE
from taskforge.stages.rules import HARDENING_FINDING
from taskforge.stages.summary import validation_path, validation_summary

HARDENING_BRIEFS = {
    QualityProfile.SHORT_ANSWER: (
        "Ask for one more obscure, uniquely answerable real-world fact. Keep a brief answer. "
        "Avoid tables, code strings, synthetic puzzles and compound questions."
    ),
    QualityProfile.IFBENCH: (
        "Increase the interaction between literal registered constraints. Keep the composition format. "
        "State every value directly and avoid puzzles, derived copy targets or ungraded demands."
    ),
    QualityProfile.MULTICHALLENGE: (
        "Require retention across more natural turns. Keep earlier requirements visible, retain the "
        "revision format, and check each grading criterion against the revised conversation."
    ),
}


def submitted(wp: Workpiece, result: Submitted) -> Workpiece:
    return wp.with_(submission=result.submission, session=result.session)


def returned(wp: Workpiece, result: Returned[ValidateRequest]) -> Workpiece:
    return wp.with_(submission=result.payload.submission, session=result.session)


def pending_validate(session: Conversation) -> ToolCall | None:
    answered = {message.tool_call_id for message in session.messages if message.role == "tool"}
    calls = (call for message in reversed(session.messages) for call in message.tool_calls)
    return next((call for call in calls if call.name == "validate" and call.id not in answered), None)


def validated(wp: Workpiece, result: Validated, *, tool: bool, workdir: str, output_chars: int) -> Workpiece:
    session = wp.session
    if tool and session is not None and (call := pending_validate(session)) is not None:
        content = validation_summary(result.result, validation_path(workdir, len(wp.evidence)), output_chars)
        message = Message(Role.TOOL, content, tool_call_id=call.id)
        session = Conversation((*session.messages, message), session.tool_schemas)
    return wp.with_(evidence=(*wp.evidence, result.result), session=session)


def after_validation(wp: Workpiece) -> Stage:
    return Stage.AUTHOR if wp.session and wp.session.messages[-1].role == "tool" else Stage.REVIEW


def aim_difficulty(wp: Workpiece, result: Decided, rounds: int, profile: QualityProfile) -> Decided:
    """Offer an optional revision after the current submission passes review."""
    decision = result.decision
    if not isinstance(decision, Accept):
        fallback = wp.hardening_fallback(("The harder revision did not pass review.",))
        return Decided(fallback) if fallback is not None else result
    difficulty = wp.difficulty
    if difficulty is None:
        return result
    if difficulty.band is BandOutcome.TOO_EASY and wp.hardening_rounds < rounds:
        observation = f"The counterpart pass rate was {difficulty.counterpart_pass_rate:.0%}."
        brief = HARDENING_BRIEFS.get(profile)
        findings = (observation, HARDENING_FINDING, brief) if brief else (observation, HARDENING_FINDING)
        return Decided(Modify(findings, placement=BandOutcome.TOO_EASY))
    baseline = wp.pre_hardening_difficulty
    if profile in HARDENING_BRIEFS and baseline is not None and difficulty.band is baseline.band:
        fallback = wp.hardening_fallback(("The revision did not improve the measured band.",))
        assert fallback is not None
        return Decided(fallback)
    return replace(result, decision=replace(decision, band=difficulty.band))


def decided(wp: Workpiece, result: Decided, *, budget: Budget, policy: Policy) -> Workpiece:
    target = policy.setting("band.use", str) == DifficultyUse.TARGET
    if target:
        profile = QualityProfile(policy.setting(QUALITY_PROFILE, str))
        result = aim_difficulty(wp, result, policy.setting("band.hardening_rounds", int), profile)
    decision = result.decision
    hardening = target and isinstance(decision, Modify) and decision.placement is BandOutcome.TOO_EASY
    if isinstance(decision, Modify) and not hardening and wp.modify_rounds >= budget.max_modify_rounds:
        decision = Abandon(
            (f"budget.max_modify_rounds exhausted after {wp.modify_rounds} modify rounds", *decision.findings)
        )
    wp = wp.with_(
        decisions=(*wp.decisions, decision),
        too_easy_baseline=None if result.discard_baseline else wp.too_easy_baseline,
    )
    match decision:
        case Accept():
            return wp.with_acceptance(decision)
        case Reject():
            return wp.with_(terminal=Terminal.REJECTED)
        case Abandon():
            return wp.with_(terminal=Terminal.ABANDONED)
        case Modify(findings):
            previous = wp.session
            pre_hardening = wp.pre_hardening_difficulty
            if hardening and pre_hardening is None:
                pre_hardening = wp.difficulty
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
                too_easy_baseline=(
                    wp.submission if decision.placement is BandOutcome.TOO_EASY else wp.too_easy_baseline
                ),
                pre_hardening_difficulty=pre_hardening,
                hardening_baseline_evidence=len(wp.evidence) - 1 if hardening else wp.hardening_baseline_evidence,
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
    reasons = (f"author stopped: {result.summary}",)
    if fallback := wp.hardening_fallback(reasons):
        return wp.with_(session=result.session, decisions=(*wp.decisions, fallback)).with_acceptance(fallback)
    decision = Abandon(reasons)
    return wp.with_(session=result.session, terminal=Terminal.ABANDONED, decisions=(*wp.decisions, decision))


def transitions(arm: str, budget: Budget, policy: Policy) -> Transitions:
    if arm not in ("S", "T"):
        raise ValueError(f"Unknown arm {arm!r}")
    edges = dict(
        (
            transition(Stage.AUTHOR, Submitted, Stage.VALIDATE, submitted),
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
