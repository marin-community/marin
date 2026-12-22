# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from finestore.rl.rollouts import GradeStatus, RolloutOutcome
from finestore.rl.task_scan import ScanRollout, ScanVerdict, scan_progress


def test_scan_stage_rules():
    zero = ScanRollout(RolloutOutcome(status=GradeStatus.GRADED, reward=0), "stop")
    passed = ScanRollout(RolloutOutcome(status=GradeStatus.GRADED, reward=1), "stop")
    infra = ScanRollout(RolloutOutcome(status=GradeStatus.INFRA_ERROR, reward=None), "error")
    missing = ScanRollout(RolloutOutcome(status=GradeStatus.SUBMISSION_FAILURE, reward=None), "stop")
    for rollouts, verdict, remaining in (
        ([zero, zero], ScanVerdict.UNFINISHED, 2),
        ([zero, missing] * 2, ScanVerdict.SAME_REWARD, 0),
        ([passed, zero] * 2, ScanVerdict.UNFINISHED, 2),
        ([passed, zero] * 3, ScanVerdict.MIXED, 0),
        ([zero, infra], ScanVerdict.UNFINISHED, 1),
    ):
        assert scan_progress(rollouts, (2, 4, 6)) == (verdict, remaining)
