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
from skyrl_train.trajectory_runners.trajectory_processing import get_outcome_rewards, prepare_trajectory_request


async def scan(eval_dataloader, trajectory_runner, cfg, **_):
    """Collect staged groups using the archived rollouts from all scan attempts."""
    generator = cfg.generator
    stages = tuple(generator.scan_stages)
    size = generator.eval_n_samples_per_prompt
    if size < 1 or len(stages) < 2 or tuple(sorted(set(stages))) != stages or any(n <= 0 or n % size for n in stages):
        raise ValueError("scan_stages must be increasing positive multiples of the rollout group size")

    history = read_scan_rollouts(run_records_root(str(cfg.trainer.export_path)))
    rows = [row for batch in eval_dataloader for row in batch]
    order = SeededPasses(len(rows), seed=cfg.trainer.seed, shuffle=cfg.data.shuffle)
    sampling = get_sampling_params_for_backend(generator.backend, generator.eval_sampling_params)
    capacity = generator.num_inference_engines * generator.max_num_seqs
    machine_limit = max(1, (cfg.trajectory_runner.max_concurrent_training_machine_tasks or capacity) // size)
    counts = Counter()
    tokens = 0

    async def collect(row, pool):
        nonlocal tokens
        task = row["input"]
        identity = task.metadata.evaluation_identity
        if identity is None or not identity.task_digest:
            raise ValueError(f"Scan input {task.spec.task.id} has no task digest")
        rollouts = history.get((task.spec.task.id, identity.task_digest), [])
        invalid = 0
        while invalid < stages[0] and (remaining := scan_progress(rollouts, stages)[1]):
            count = min(size, remaining, stages[0] - invalid)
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
            machine = task.spec.task_machine is not None
            batch = await pool.run(
                "machine" if machine else "local",
                lambda: trajectory_runner.run(request),
                limit=machine_limit if machine else None,
            )
            counts["groups"] += 1
            tokens += sum(map(len, batch["response_ids"]))
            rewards = get_outcome_rewards(batch)
            available = batch.get("unshaped_reward_available") or [True] * len(rewards)
            for outcome, reward, stop, has_reward in zip(
                batch["task_outcomes"], rewards, batch["stop_reasons"], available, strict=True
            ):
                rollout = ScanRollout(RolloutOutcome(status=GradeStatus(outcome.value), reward=reward if has_reward else None), stop)
                rollouts.append(rollout)
                invalid += not rollout.valid
        counts[scan_progress(rollouts, stages)[0].value] += 1

    async with evaluation_session(trajectory_runner, cfg, None, concurrency=max(1, capacity // size)) as pool, asyncio.TaskGroup() as tasks:
        for _ in rows:
            tasks.create_task(collect(rows[order.next_index()], pool))
    return {"eval/all/response_tokens": tokens, **{f"scan/{key}": value for key, value in counts.items()}}
