# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
from collections import Counter
from dataclasses import replace
from uuid import uuid4

from finestore.rl.rollouts import GradeStatus, RolloutOutcome
from finestore.rl.run_records import run_records_root
from finestore.rl.task_scan import SCAN_EVALUATION, ScanRollout, read_scan_rollouts, scan_progress

from skyrl_train.evaluate import evaluation_session
from skyrl_train.inference_engines.utils import get_sampling_params_for_backend
from skyrl_train.rollouts.loader import SeededPasses
from skyrl_train.trajectory_runners.trajectory_processing import (
    get_outcome_rewards,
    prepare_trajectory_request,
    validate_trajectory_batch,
)


async def scan(eval_dataloader, trajectory_runner, cfg):
    """Collect staged groups using the archived rollouts from all scan attempts."""
    generator = cfg.generator
    stages = tuple(generator.scan_stages)
    size = generator.eval_n_samples_per_prompt
    history = read_scan_rollouts(run_records_root(str(cfg.trainer.export_path)))
    rows = [row for batch in eval_dataloader for row in batch]
    tasks = []
    for row in rows:
        task = row["input"]
        identity = task.metadata.evaluation_identity
        if identity is None or not identity.task_digest:
            raise ValueError(f"Scan input {task.spec.task.id} has no task digest")
        tasks.append((task.spec.task.id, identity.task_digest))
    order = SeededPasses(len(rows), seed=cfg.trainer.seed, shuffle=cfg.data.shuffle)
    sampling = get_sampling_params_for_backend(generator.backend, generator.eval_sampling_params)
    capacity = cfg.trajectory_runner.max_concurrent_tasks
    machine_limit = max(1, (cfg.trajectory_runner.max_concurrent_training_machine_tasks or capacity) // size)
    counts, failures = Counter(), []

    async def collect(index, pool):
        row = rows[index]
        rollouts = history.get(tasks[index], [])
        invalid = 0
        # Stop this task for the launch once at least stages[0] rollouts fail for infrastructure reasons.
        while invalid < stages[0] and (remaining := scan_progress(rollouts, stages)[1]):
            count = min(size, remaining)
            request, _ = prepare_trajectory_request([row], count, sampling, "eval", None)
            group = uuid4().hex
            request = replace(
                request,
                batch_metadata=replace(request.batch_metadata, evaluation=SCAN_EVALUATION, rollout_group_id=group),
                trajectory_ids=tuple(
                    replace(item, instance_id=group, repetition_id=len(rollouts) + item.repetition_id)
                    for item in (request.trajectory_ids or ())
                ),
            )
            machine = row["input"].spec.task_machine is not None
            try:
                batch = await pool.run(
                    "machine" if machine else "local",
                    lambda: trajectory_runner.run(request),
                    limit=machine_limit if machine else None,
                )
            except Exception as error:
                failures.append((tasks[index][0], error))
                return
            validate_trajectory_batch(count, batch)
            counts["groups"] += 1
            counts["response_tokens"] += sum(map(len, batch["response_ids"]))
            for outcome, reward, stop in zip(
                batch["task_outcomes"], get_outcome_rewards(batch), batch["stop_reasons"], strict=True
            ):
                result = RolloutOutcome(status=GradeStatus(outcome.value), reward=reward)
                rollout = ScanRollout(result, stop)
                rollouts.append(rollout)
                invalid += not rollout.valid
        counts[scan_progress(rollouts, stages)[0].value] += 1

    async with (
        evaluation_session(trajectory_runner, cfg, None, concurrency=max(1, capacity // size)) as pool,
        asyncio.TaskGroup() as group,
    ):
        for _ in rows:
            group.create_task(collect(order.next_index(), pool))
    if failures:
        raise ExceptionGroup("Scan failed for " + ", ".join(dict(failures)), [error for _, error in failures])
    tokens = counts.pop("response_tokens", 0)
    return {"eval/all/response_tokens": tokens, **{f"scan/{key}": value for key, value in counts.items()}}
