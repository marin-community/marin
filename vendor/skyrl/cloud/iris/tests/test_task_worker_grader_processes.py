# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The task rollout worker grades in-process verifyit answers in its grader processes."""

import multiprocessing

import pytest
from rigging.task_errors import RetrySettings
from rolloutengine.grader_processes import GraderPool
from rolloutengine.test_support import arithmetic_task
from shellbox.context import ShellboxContext
from taskcompendium.convert.answers import math_type
from taskcompendium.grader import verifyit_package
from taskcompendium.grading_result import Outcome
from taskcompendium.models import ConversationInput, TextMessage
from verifyit.modes.grade_math import MATH_DEADLINE_COMPARISON, MATH_VERIFIER_DEADLINE
from verifyit.spec import MathSpec

from cloud.iris.tests.task_worker_fixtures import WorkerTokenizer, sampled_reply
from skyrl_train.rollouts.task_projections import WholeTaskProjection
from skyrl_train.rollouts.task_worker import TaskRolloutWorker
from skyrl_train.trajectory_runners.types import TaskRequestBatch
from tests.cpu.task_specs import lowered_task, task_input

# A NuminaMath-CoT reference. A reply written differently makes math-verify's numeric comparison evaluate
# 2 ** (2 ** 50), one C-level integer power that holds the GIL until math-verify's comparison deadline ends it.
HUGE_PROMPT = "What is two to the power two to the fifty?"
HUGE_REFERENCE = "2^{2^{50}}"


class ReplyByPrompt:
    """Answer each generation with the reply assigned to its task's question."""

    def __init__(self, replies: dict[str, str]):
        self.replies = replies

    async def generate(self, request):
        messages = request["prompts"][0]
        (reply,) = (self.replies[message["content"]] for message in messages if message["content"] in self.replies)
        return sampled_reply(reply)


@pytest.mark.asyncio
async def test_slow_comparison_scores_zero_while_the_rest_of_the_request_trains(worker_config):
    huge = arithmetic_task(
        id="huge",
        context=ConversationInput(events=(TextMessage(role="user", content=HUGE_PROMPT),)),
        grader=verifyit_package(MathSpec(HUGE_REFERENCE, math_type(HUGE_REFERENCE))).grader,
    )
    normal = arithmetic_task()
    worker = TaskRolloutWorker(
        worker_config,
        WholeTaskProjection(worker_config, WorkerTokenizer()),
        ReplyByPrompt({HUGE_PROMPT: r"\boxed{1024}", "What is six plus six?": r"\boxed{12}"}),
        ShellboxContext(),
        retry=RetrySettings(max_retries=0),
        shutdown_timeout=5,
        graders=GraderPool(2),
    )
    request = TaskRequestBatch(
        rows=tuple(task_input(lowered_task(task, max_turns=1, verifier_timeout=30)) for task in (huge, normal))
    )
    await worker.startup()
    try:
        slow, graded = await worker.generate(request)
        batch = worker.projection.project([slow, graded], request)
    finally:
        await worker.shutdown()

    assert (slow.grade.status, slow.grade.reward) == (Outcome.GRADED, 0.0)
    assert slow.grade.detail["reason"] == MATH_VERIFIER_DEADLINE
    assert slow.grade.detail["phase"] == MATH_DEADLINE_COMPARISON
    assert graded.grade.status is Outcome.GRADED
    assert graded.grade.reward == 1.0
    assert any(batch["loss_masks"][0])
    assert any(batch["loss_masks"][1])
    assert batch["exclude_from_baseline"] == [False, False]
    assert not [child for child in multiprocessing.active_children() if child.name == "grader"]
