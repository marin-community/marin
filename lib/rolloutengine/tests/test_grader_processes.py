# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Grade in-process verifyit answers in grader processes that the verifier deadline can stop."""

import asyncio
import multiprocessing
import os
import signal
import time

import pytest
from shellbox.context import ShellboxContext
from taskcompendium.convert.answers import math_type
from taskcompendium.grader import verifyit_package
from taskcompendium.grading import grade_answer
from taskcompendium.grading_result import GRADING_FAILURE, GradingFailure, Outcome
from taskcompendium.models import ConversationTrace, GradingAttempt, TaskSpec, TextMessage
from verifyit.execution.fork_server import DeadlineExceeded
from verifyit.modes import grade_math
from verifyit.modes.grade_math import MATH_DEADLINE_COMPARISON, MATH_VERIFIER_DEADLINE
from verifyit.spec import MathSpec

from rolloutengine import grader_processes
from rolloutengine.engine import RolloutEngine
from rolloutengine.grader_processes import GraderPool, GraderProcessExited
from rolloutengine.harness.shell import ShellHarness
from rolloutengine.models import GradedRollout, GradedRolloutInterrupted, RolloutOperation, TraceMode
from rolloutengine.test_support import SHELL, ReplayModel, arithmetic_task, rollout_spec

# A NuminaMath-CoT reference. A reply written differently makes math-verify's numeric comparison evaluate
# 2 ** (2 ** 50): one C-level integer power that holds the GIL and that only a signal or a kill ends.
HUGE_REFERENCE = "2^{2^{50}}"
WRONG_REPLY = r"So the answer is \boxed{1024}."

# More than the socket to a grader holds while the grader is not reading.
LARGE_CAPTURE_BYTES = 4 * 1024 * 1024


def huge_task() -> TaskSpec:
    spec = MathSpec(HUGE_REFERENCE, math_type(HUGE_REFERENCE))
    return arithmetic_task(id="huge", grader=verifyit_package(spec).grader)


def attempt(task: TaskSpec, reply: str) -> GradingAttempt:
    events = (*task.context.events, TextMessage(role="assistant", content=reply))
    return GradingAttempt(ConversationTrace(events=events), {}, stop_reason="stop")


async def rollout(engine: RolloutEngine, task: TaskSpec, reply: str, verifier_timeout: float) -> GradedRollout:
    spec = rollout_spec(task, trace=TraceMode.MESSAGES, max_turns=1, verifier_timeout=verifier_timeout)
    return await engine.run_task(spec, ReplayModel([{"role": "assistant", "content": reply}]).complete)


def grading_engine(graders: GraderPool) -> RolloutEngine:
    return RolloutEngine(ShellboxContext(), {SHELL: ShellHarness(command_timeout=None)}, graders=graders)


@pytest.mark.parametrize(
    "task,reply",
    [
        (arithmetic_task(), r"\boxed{12}"),
        (arithmetic_task(), r"\boxed{13}"),
        (arithmetic_task(), "I cannot tell."),
        (huge_task(), rf"\boxed{{{HUGE_REFERENCE}}}"),
    ],
    ids=["right", "wrong", "no_answer", "identical_huge"],
)
async def test_grader_process_grades_as_grade_answer(task, reply):
    with GraderPool(1) as graders:
        assert await graders.grade(task, attempt(task, reply)) == grade_answer(task, attempt(task, reply))


async def test_grader_process_arms_math_verify_deadline():
    with GraderPool(1) as graders:
        graded = await rollout(grading_engine(graders), huge_task(), WRONG_REPLY, verifier_timeout=30)
    assert (graded.grade.status, graded.grade.reward) == (Outcome.GRADED, 0.0)
    assert graded.grade.detail["reason"] == MATH_VERIFIER_DEADLINE
    assert graded.grade.detail["phase"] == MATH_DEADLINE_COMPARISON


async def test_verifier_deadline_kills_frozen_grade_while_other_rollouts_finish():
    with GraderPool(2) as graders:
        engine = grading_engine(graders)
        frozen = asyncio.create_task(rollout(engine, huge_task(), WRONG_REPLY, verifier_timeout=1))
        # Let the frozen rollout reach its grader first, so that the others grade while it holds one.
        await asyncio.sleep(0.2)
        others = await asyncio.gather(*(rollout(engine, arithmetic_task(), r"\boxed{12}", 1) for _ in range(4)))
        others_done = time.monotonic()
        with pytest.raises(GradedRolloutInterrupted) as caught:
            await frozen
        frozen_done = time.monotonic()
        after = await rollout(engine, arithmetic_task(), r"\boxed{12}", 1)
    assert [graded.grade.reward for graded in others] == [1.0] * 4
    assert others_done < frozen_done
    assert caught.value.operation is RolloutOperation.GRADE
    assert caught.value.grade.failure is GradingFailure.VERIFIER_DEADLINE
    assert caught.value.grade.diagnostics[GRADING_FAILURE] == GradingFailure.VERIFIER_DEADLINE
    assert after.grade.reward == 1.0


def kill_at_process_limit(*args, **kwargs):
    raise DeadlineExceeded("forked grading exceeded its deadline")


async def test_math_grade_past_verifyits_process_limit_scores_as_on_a_thread(monkeypatch):
    task = huge_task()
    reply = attempt(task, WRONG_REPLY)
    # What a worker thread's grade returns when verifyit kills the grade's child at its process limit.
    monkeypatch.setattr(grade_math, "call_forked", kill_at_process_limit)
    on_thread = await asyncio.to_thread(grade_answer, task, reply)
    monkeypatch.setattr(grader_processes, "GRADE_PROCESS_TIMEOUT", 1.0)
    arithmetic = arithmetic_task()
    with GraderPool(1) as graders:
        (grader,) = (child for child in multiprocessing.active_children() if child.name == "grader")
        # A stopped grader stands in for one inside a C call that no alarm interrupts.
        os.kill(grader.pid, signal.SIGSTOP)
        started = time.monotonic()
        stuck = asyncio.create_task(graders.grade(task, reply))
        # A right answer queued behind the stuck grade gets the replacement grader.
        queued = asyncio.create_task(graders.grade(arithmetic, attempt(arithmetic, r"\boxed{12}")))
        graded, after = await asyncio.gather(stuck, queued)
        elapsed = time.monotonic() - started
    assert graded == on_thread
    assert graded.status is Outcome.INFRA_ERROR
    assert after.reward == 1.0
    assert 1.0 <= elapsed < 5.0


async def test_grader_process_that_exits_while_grading_fails_its_grade_and_is_replaced():
    with GraderPool(1) as graders:
        task = huge_task()
        grading = asyncio.create_task(graders.grade(task, attempt(task, WRONG_REPLY)))
        # Let the grader take the request, so that it exits in the middle of the grade.
        await asyncio.sleep(0.5)
        (grader,) = (child for child in multiprocessing.active_children() if child.name == "grader")
        grader.kill()
        with pytest.raises(GraderProcessExited):
            await grading
        arithmetic = arithmetic_task()
        graded = await graders.grade(arithmetic, attempt(arithmetic, r"\boxed{12}"))
    assert graded.reward == 1.0


async def test_grader_process_that_exits_while_idle_fails_the_next_grade_and_is_replaced():
    arithmetic = arithmetic_task()
    with GraderPool(1) as graders:
        (grader,) = (child for child in multiprocessing.active_children() if child.name == "grader")
        grader.kill()
        grader.join()
        with pytest.raises(GraderProcessExited):
            await graders.grade(arithmetic, attempt(arithmetic, r"\boxed{12}"))
        graded = await graders.grade(arithmetic, attempt(arithmetic, r"\boxed{12}"))
    assert graded.reward == 1.0


async def test_large_request_to_a_grader_that_is_not_reading_leaves_the_loop_running():
    task = arithmetic_task()
    conversation = attempt(task, r"\boxed{12}").conversation
    large = GradingAttempt(conversation, {"capture": bytes(LARGE_CAPTURE_BYTES)}, stop_reason="stop")
    with GraderPool(1) as graders:
        (grader,) = (child for child in multiprocessing.active_children() if child.name == "grader")
        # A stopped grader reads nothing, as a grader that has just started does until it reaches its first read.
        os.kill(grader.pid, signal.SIGSTOP)
        grading = asyncio.create_task(graders.grade(task, large))
        # One turn of the loop sends as much of the request as the socket holds.
        await asyncio.sleep(0)
        assert not grading.done()
        grading.cancel()
        with pytest.raises(asyncio.CancelledError):
            await grading
        graded = await graders.grade(task, large)
    assert graded.reward == 1.0


async def test_grade_cancelled_after_the_pool_closes_starts_no_grader():
    task = huge_task()
    with GraderPool(1) as graders:
        grading = asyncio.create_task(graders.grade(task, attempt(task, WRONG_REPLY)))
        # One turn of the loop sends the grade to its grader before the pool closes.
        await asyncio.sleep(0)
    grading.cancel()
    with pytest.raises(asyncio.CancelledError):
        await grading
    assert not [child for child in multiprocessing.active_children() if child.name == "grader"]


async def test_grade_running_when_the_pool_closes_fails_as_its_grader_exits():
    task = huge_task()
    with GraderPool(1) as graders:
        grading = asyncio.create_task(graders.grade(task, attempt(task, WRONG_REPLY)))
        # One turn of the loop sends the grade to its grader before the pool closes.
        await asyncio.sleep(0)
    with pytest.raises(GraderProcessExited):
        await asyncio.wait_for(grading, timeout=5)


def test_closed_pool_cannot_be_started_again():
    graders = GraderPool(1)
    with graders:
        pass
    with pytest.raises(RuntimeError, match="only once"):
        graders.start()
