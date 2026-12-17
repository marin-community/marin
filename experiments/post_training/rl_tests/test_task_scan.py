# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from finestore.rl.rollouts import GradeStatus, RolloutAttempt, RolloutLog, RolloutOutcome, RolloutRecord
from finestore.rl.run_records import run_records_root
from finestore.rl.strata import MembershipState, SelectionDefinition, SelectionManifest, SelectionTaskRow

from experiments.post_training.task_scan import summarize


def test_report_joins_by_task_and_digest(tmp_path):
    root = str(tmp_path)
    log = RolloutLog(run_records_root(root))
    attempt = RolloutAttempt(
        attempt_id="test",
        rollout_id="a",
        phase="eval",
        evaluation="scan",
        group_id="g",
        repetition_index=0,
        retry_index=0,
        finished_at_ms=0,
        task_id="a",
        task_digest="original",
        native_uid="a",
        harness="text",
        sampling_json="{}",
        stop_reason="length",
        outcome=RolloutOutcome(status=GradeStatus.GRADED, reward=0),
    )
    other = attempt.model_copy(update={"rollout_id": "b", "task_id": "b", "task_digest": "old"})
    log.write([RolloutRecord(row, ()) for row in (attempt, other)], {})
    log.close()
    row = SelectionTaskRow(
        task_id="a", task_digest="original", family="one", source="test", agentic=False, state=MembershipState.ACTIVE
    )
    manifest = SelectionManifest(
        SelectionDefinition(name="tasks", version="1", sampling="all"),
        {"a": row, "b": row.model_copy(update={"task_id": "b", "task_digest": "new", "family": "two"})},
    )
    summary, tasks = summarize(root, manifest, (1, 2))
    assert summary["one"]["always_limited"] == 1 and tasks[0]["reward"] == 0
    assert summary["two"]["unscanned"] == summary["two"]["no_valid_rollout"] == 1
