# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace

from taskcompendium.models import CONVERSATION_ANSWERS

from taskforge.config import TaskforgeConfig
from taskforge.effects.context import Context
from taskforge.model.quality import QualityCheck, QualityStatus
from taskforge.model.review import Accept, Modify
from taskforge.model.workpiece import Workpiece
from taskforge.resources.bundle import Resources
from taskforge.stages.exits import Decided
from taskforge.stages.quality import CANONICAL_REPLY_REQUEST, REQUIRE_CANONICAL_REPLY
from taskforge.stages.quality_contract import GRADED_FAMILY


def needs_canonical_reply(workpiece: Workpiece, decision: Accept | Modify) -> bool:
    """Check the authored oracle and replay for the submission selected by review."""
    submission = workpiece.accepted_submission(decision) if isinstance(decision, Accept) else workpiece.submission
    if submission is None or submission.task.answer_type not in CONVERSATION_ANSWERS:
        return False
    evidence = workpiece.evidence_for(submission)
    if evidence is None or evidence.quality is None:
        return True
    return not any(
        check.check is QualityCheck.ORACLE and check.status is QualityStatus.PASS for check in evidence.quality.checks
    )


async def review(_ctx: Context, workpiece: Workpiece, config: TaskforgeConfig, _resources: Resources) -> Decided:
    if not workpiece.evidence:
        raise ValueError("Review requires validation evidence")
    result = workpiece.evidence[-1]
    if workpiece.submission is None or result.task_digest != workpiece.submission.digest:
        raise ValueError("Validation evidence does not cover the current submission")
    decision = config.review(workpiece, config.band, config.budget)
    discard_baseline = False
    if (
        isinstance(decision, (Accept, Modify))
        and config.policy.setting(REQUIRE_CANONICAL_REPLY, bool)
        and needs_canonical_reply(workpiece, decision)
    ):
        if isinstance(decision, Modify):
            decision = replace(decision, findings=(*decision.findings, CANONICAL_REPLY_REQUEST), placement=None)
        elif decision.revert:
            discard_baseline = True
            decision = Modify((*decision.reasons, CANONICAL_REPLY_REQUEST))
        else:
            decision = Modify((CANONICAL_REPLY_REQUEST,))
    if isinstance(decision, Accept) and config.policy.setting(GRADED_FAMILY, str):
        target = workpiece.accepted_submission(decision)
        selected = workpiece.evidence_for(target) if target is not None else None
        if selected is not None and selected.quality is not None:
            blocking = tuple(
                f"Quality check {check.check}: {finding.rule} at {finding.location}"
                for check in selected.quality.checks
                if check.status is QualityStatus.FAIL
                for finding in check.findings
            )
            if blocking:
                return Decided(Modify(blocking), discard_baseline=decision.revert)
    if isinstance(decision, Modify) and result.quality is not None:
        findings = tuple(
            f"Quality check {check.check}: {finding.rule} at {finding.location}"
            for check in result.quality.checks
            if check.status is QualityStatus.FAIL
            for finding in check.findings
        )
        decision = replace(decision, findings=(*decision.findings, *findings))
    return Decided(decision, discard_baseline=discard_baseline)
