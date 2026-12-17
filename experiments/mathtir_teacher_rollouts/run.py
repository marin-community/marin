# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run one shard of the math_tir teacher rollouts on the shared DeepSeek server.

Every attempt of every task of the shard runs through Marin's RolloutEngine with the math_tir
stateful Python provider. Each try is checkpointed as soon as it finishes, so a restart runs only
what is missing. A wrong answer or a length stop is kept; an infrastructure failure is retried.
"""

import argparse
import asyncio
import logging
import os
import time
import uuid
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import openai
from iris.client.client import iris_ctx
from rolloutengine.chat import ChatModel
from rolloutengine.engine import RolloutEngine
from rolloutengine.harness.shell import ShellHarness
from rolloutengine.models import GradedRollout, GradedRolloutInterrupted
from shellbox.context import ShellboxContext
from shellbox.deployment import ShellboxConfig
from shellbox.machine import Backend
from taskcompendium.grading_result import Outcome

from experiments.mathtir_teacher_rollouts import common, records
from experiments.mathtir_teacher_rollouts.provider import NEMOTRON_PYTHON_ACTION_INTERFACE, NemotronPythonProvider

logger = logging.getLogger(__name__)

REQUEST_TIMEOUT = 7200.0
"""Seconds before one chat request gives up; the model's reply cap, not the clock, ends a reply."""
MAX_TRIES = 3
COMMIT_ENV = "MATHTIR_ROLLOUT_COMMIT"
KEPT_OUTCOMES = frozenset({Outcome.GRADED, Outcome.SUBMISSION_FAILURE})
KEPT_OUTCOME_VALUES = frozenset(outcome.value for outcome in KEPT_OUTCOMES)


def machine_context() -> ShellboxContext:
    """The DATA-account Daytona deployment: declarative builds, no snapshots."""
    config = ShellboxConfig(
        order=(Backend.DAYTONA,),
        options={
            Backend.DAYTONA: {
                "api_key_env": "DAYTONA_DATA_API_KEY",
                "image_build": "declarative",
            }
        },
    )
    return config.context()


def harness() -> ShellHarness:
    """The shell harness with the task's one persistent Python tool and no command deadline."""
    return ShellHarness(
        command_timeout=None,
        tools={NEMOTRON_PYTHON_ACTION_INTERFACE: NemotronPythonProvider()},
    )


def job_id() -> str:
    context = iris_ctx()
    return "" if context is None else str(context.job_id)


def commit() -> str:
    """The submitter's commit, passed in the job environment, or read from a checkout."""
    from_environment = os.environ.get(COMMIT_ENV)
    if from_environment:
        return from_environment
    head = Path(".git/HEAD")
    if not head.exists():
        return ""
    value = head.read_text().strip()
    if not value.startswith("ref: "):
        return value
    reference = Path(".git") / value.removeprefix("ref: ")
    return reference.read_text().strip() if reference.exists() else value


def timed_now() -> str:
    return datetime.now(UTC).isoformat()


async def run_attempt(
    engine: RolloutEngine,
    client: openai.AsyncOpenAI,
    endpoint: common.Endpoint,
    task: common.SourceTask,
    attempt: int,
    spent_tries: int,
    commit_sha: str,
    job: str,
) -> records.RolloutRecord:
    """Run one attempt, retrying infrastructure failures, and checkpoint the try that ends it."""
    spec = common.attempt_spec(task.task)
    source = {"dataset": common.SOURCE_REPO, "revision": common.SOURCE_REVISION}
    server = {
        "base_url": endpoint.base_url,
        "model": endpoint.model,
        "endpoint_name": endpoint.endpoint_name,
        "record": endpoint.record_url,
    }
    record: records.RolloutRecord | None = None
    for try_index in range(spent_tries + 1, spent_tries + MAX_TRIES + 1):
        last_try = try_index == spent_tries + MAX_TRIES
        seed = common.attempt_seed(task.task.id, attempt, try_index)
        model = ChatModel(
            client,
            endpoint.model,
            max_tokens=None,
            extra_body=common.chat_extra_body(seed),
            context_window=common.CONTEXT_WINDOW,
        )
        started_at = timed_now()
        started = time.monotonic()
        notes: list[str] = []
        try:
            result = await engine.run_task(spec, model, rollout_id=uuid.uuid4().hex)
        except GradedRolloutInterrupted as interrupted:
            result = GradedRollout(interrupted.rollout, interrupted.grade, interrupted.grade_source)
            notes.append(f"interrupted during {interrupted.operation}")
        except Exception as error:
            logger.warning("task %s attempt %d try %d failed: %r", task.task.id, attempt, try_index, error)
            record = empty_record(task, attempt, try_index, source, server, started_at, commit_sha, job, repr(error))
            records.write_record(record)
            continue
        duration = time.monotonic() - started
        settled = result.rollout.failure is None and result.grade.status in KEPT_OUTCOMES
        if settled:
            status = records.KEPT_GRADED
        else:
            status = records.KEPT_PARTIAL if last_try else records.RETRIED
        record = records.build_record(
            task_id=task.task.id,
            task_sha256=task.sha256,
            task_index=task.index,
            source=source,
            attempt=attempt,
            try_index=try_index,
            result=result,
            sampling=common.sampling_settings(seed),
            server=server,
            started_at=started_at,
            duration_seconds=duration,
            job_id=job,
            commit=commit_sha,
            status=status,
            notes=notes,
        )
        records.write_record(record)
        logger.info(
            "task %s attempt %d try %d %s reward=%s stop=%s turns=%d tools=%d tokens=%d+%d %.0fs",
            task.task.id,
            attempt,
            try_index,
            record.grade_status,
            record.grade_reward,
            record.stop_reason,
            record.turns,
            record.tool_calls,
            record.prompt_tokens,
            record.completion_tokens,
            duration,
        )
        if record.kept:
            return record
    assert record is not None
    return record


def empty_record(
    task: common.SourceTask,
    attempt: int,
    try_index: int,
    source: dict[str, str],
    server: dict[str, Any],
    started_at: str,
    commit_sha: str,
    job: str,
    error: str,
) -> records.RolloutRecord:
    """A try that failed before the engine recorded anything."""
    return records.RolloutRecord(
        task_id=task.task.id,
        task_sha256=task.sha256,
        task_index=task.index,
        source_dataset=source["dataset"],
        source_revision=source["revision"],
        attempt=attempt,
        try_index=try_index,
        rollout_id="",
        status=records.RETRIED,
        stop_reason=None,
        conversations=[],
        tool_definitions=[],
        turns=0,
        tool_calls=0,
        finish_reasons=[],
        prompt_tokens=0,
        completion_tokens=0,
        grade_status=Outcome.INFRA_ERROR.value,
        grade_reward=None,
        grade_error=error,
        grade_diagnostics={},
        grade_source=None,
        failure=None,
        metrics={},
        sampling={},
        server=server,
        started_at=started_at,
        duration_seconds=0.0,
        job_id=job,
        commit=commit_sha,
        notes=[f"attempt raised: {error}"],
    )


async def served_model(client: openai.AsyncOpenAI, endpoint: common.Endpoint) -> str:
    """The model the endpoint serves, checked against the name in the serving record."""
    served = [model.id for model in (await client.models.list()).data]
    logger.info("served models %s at %s (%s)", served, endpoint.base_url, endpoint.endpoint_name)
    if not served:
        raise RuntimeError(f"{endpoint.base_url} serves no model")
    if endpoint.model in served:
        return endpoint.model
    if len(served) == 1:
        logger.warning("the record names %s; the endpoint serves %s", endpoint.model, served[0])
        return served[0]
    raise RuntimeError(f"{endpoint.base_url} serves {served}, not {endpoint.model}")


def reopen_infrastructure_failures(
    state: dict[records.AttemptKey, records.AttemptState],
) -> dict[records.AttemptKey, records.AttemptState]:
    """Reopen attempts whose kept record is an infrastructure failure, keeping every recorded try."""
    reopened = dict(state)
    for key, attempt in state.items():
        if not attempt.kept or attempt.kept_url is None:
            continue
        record = records.read_record(attempt.kept_url)
        if record.grade_status not in KEPT_OUTCOME_VALUES:
            reopened[key] = records.AttemptState(False, attempt.tries, attempt.kept_url)
    return reopened


async def run_shard(arguments: argparse.Namespace) -> None:
    endpoint = common.read_endpoint(arguments.endpoint_prefix)
    tasks = common.load_source_tasks()
    mine = common.shard(tasks, arguments.shard_index, arguments.shard_count)
    if arguments.limit is not None:
        mine = mine[: arguments.limit]
    records.configure_tries(arguments.tries_root)
    state = records.completed_attempts(arguments.tries_root)
    if arguments.retry_infra:
        state = reopen_infrastructure_failures(state)
    kept = {
        records.AttemptKey(task.task.id, attempt)
        for task in mine
        for attempt in range(common.ATTEMPTS_PER_TASK)
        if state.get(records.AttemptKey(task.task.id, attempt), records.AttemptState(False, 0)).kept
    }
    attempts = [
        (task, attempt, state.get(records.AttemptKey(task.task.id, attempt), records.AttemptState(False, 0)).tries)
        for task in mine
        for attempt in range(common.ATTEMPTS_PER_TASK)
        if records.AttemptKey(task.task.id, attempt) not in kept
    ]
    logger.info(
        "shard %d/%d: %d tasks, %d attempts to run, %d kept, server %s (%s)",
        arguments.shard_index,
        arguments.shard_count,
        len(mine),
        len(attempts),
        len(kept),
        endpoint.base_url,
        endpoint.model,
    )
    if not attempts:
        return
    limits = asyncio.Semaphore(arguments.concurrency)
    done = 0
    finished_tokens = 0
    started = time.monotonic()
    commit_sha, job = commit(), job_id()
    logger.info("commit %s job %s", commit_sha, job)
    async with machine_context() as machines:
        engine = RolloutEngine(machines, {common.HARNESS: harness()})
        async with openai.AsyncOpenAI(
            base_url=endpoint.base_url, api_key="EMPTY", timeout=REQUEST_TIMEOUT, max_retries=0
        ) as client:
            endpoint = replace(endpoint, model=await served_model(client, endpoint))

            async def one(task: common.SourceTask, attempt: int, spent: int) -> None:
                nonlocal done, finished_tokens
                async with limits:
                    record = await run_attempt(engine, client, endpoint, task, attempt, spent, commit_sha, job)
                done += 1
                finished_tokens += record.completion_tokens
                if done % 10 == 0 or done == len(attempts):
                    elapsed = time.monotonic() - started
                    logger.info(
                        "progress %d/%d attempts, %.0fs elapsed, %.2f attempts/min, %d completion tokens, %.0f tokens/s",
                        done,
                        len(attempts),
                        elapsed,
                        done / elapsed * 60,
                        finished_tokens,
                        finished_tokens / elapsed,
                    )

            await asyncio.gather(*(one(task, attempt, spent) for task, attempt, spent in attempts))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[rollouts] %(levelname)s %(message)s")
    for noisy in ("httpx", "httpcore", "daytona"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--tries-root", default=common.TRIES)
    parser.add_argument("--retry-infra", action="store_true")
    parser.add_argument("--endpoint-prefix", default=common.SHARED_SERVING_PREFIX)
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.shard_count:
        raise SystemExit("The shard index must be inside the shard count")
    asyncio.run(run_shard(args))


if __name__ == "__main__":
    main()
