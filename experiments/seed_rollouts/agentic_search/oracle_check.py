# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade a golden or abstaining answer through a rebuilt web-search row's own TaskSpec grader.

Run in an Iris job with the Together judge endpoint in ``EVALUATION_JUDGE_ENDPOINT`` and
``EVALUATION_JUDGE_API_KEY``. The script reads the row's declared TaskSpec from the rebuilt pool, builds the
grading attempt a completed rollout would produce, and prints the grader reward and detail. It never writes
to the pool.
"""

import argparse
import json
import os

from rigging.filesystem.s3_compat import configure_coreweave_s3
from rigging.filesystem.storage_path import StoragePath
from taskcompendium.evaluation.corpus import parquet_rows
from taskcompendium.grading import grade_remote_judge_answer
from taskcompendium.models import (
    ConversationTrace,
    GradingAttempt,
    TaskSpec,
    TextMessage,
    VerifyitGrader,
    verifyit_spec,
)
from verifyit.modes.grade_judge import JudgeConnection
from verifyit.spec import JudgeSpec

from experiments.seed_rollouts.agentic_search.sources import JUDGE_MODEL

PREFIX = "s3://marin-rno2a/marin/users/benfeuer/seedtasks/rollouts-20261222"
DEFAULT_POOL = f"{PREFIX}/agentic_search/seed_tasks.filtered.mode.graded.all.search.parquet"


def load_task(pool: str, task_id: str) -> TaskSpec:
    for row in parquet_rows(StoragePath(pool), columns=("TASK_ID", "task_spec")):
        if row["TASK_ID"] == task_id:
            if not row["task_spec"]:
                raise ValueError(f"{task_id}: row carries no task_spec")
            return TaskSpec.model_validate_json(row["task_spec"])
    raise KeyError(f"{task_id}: not found in {pool}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pool", default=DEFAULT_POOL)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--candidate", help="Exact candidate final message; omit to use the grader reference.")
    parser.add_argument("--judge", action="store_true", help="Use the Together judge connection from the environment.")
    arguments = parser.parse_args()
    configure_coreweave_s3()
    task = load_task(arguments.pool, arguments.task_id)
    grader = task.grader
    if not isinstance(grader, VerifyitGrader):
        raise ValueError(f"{task.id}: grader is {grader.kind}, not verifyit")
    connection = None
    if arguments.judge:
        base_url = os.environ.get("EVALUATION_JUDGE_ENDPOINT") or os.environ.get("VERIFYIT_JUDGE_BASE_URL")
        api_key = os.environ.get("EVALUATION_JUDGE_API_KEY") or os.environ.get("VERIFYIT_JUDGE_API_KEY")
        if not base_url or not api_key:
            raise ValueError("Judge endpoint/key environment is not set")
        connection = JudgeConnection(base_url=base_url, api_key=api_key, default_model=JUDGE_MODEL)
    candidate = arguments.candidate
    if candidate is None:
        spec = verifyit_spec(grader)
        if not isinstance(spec, JudgeSpec) or not spec.references:
            raise ValueError(f"{task.id}: grader has no reference to use as a golden candidate")
        candidate = spec.references[0]
    events = (*task.context.events, TextMessage(role="assistant", content=candidate))
    attempt = GradingAttempt(conversation=ConversationTrace(events=events))
    grade = grade_remote_judge_answer(task, attempt, connection)
    result = {
        "task_id": task.id,
        "task_source": task.source.dataset,
        "grader_mode": grader.mode,
        "candidate_chars": len(candidate),
        "grade_status": grade.status.value,
        "reward": grade.reward,
        "error": grade.error,
        "detail": grade.detail,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
