# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
from types import SimpleNamespace

import pytest
from skyrl_train.config.utils import get_default_config
from skyrl_train.rollouts.workers import RolloutWorkerPool, RolloutWorkerResources
from skyrl_train.trajectory_runners.types import BatchMetadata, TaskRequestBatch


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.asyncio
async def test_evaluation_blocks_new_training_and_optionally_drains_active_requests(overlap):
    cfg = get_default_config()
    cfg.trainer.overlap_eval_with_rollouts = overlap
    pool = RolloutWorkerPool(SimpleNamespace(config=cfg), RolloutWorkerResources(1, 1, 1, 30, 0))
    started = asyncio.Event()
    finish = asyncio.Event()
    phases = []

    async def run(request, observe):
        phase = request.batch_metadata.training_phase
        phases.append(phase)
        if phase == "train":
            started.set()
            await finish.wait()
            phases.append("finished")
        return {}, None

    async def session(**kwargs):
        pass

    pool._actors = [
        SimpleNamespace(
            run=SimpleNamespace(remote=run),
            start_eval_session=SimpleNamespace(remote=session),
            stop_eval_session=SimpleNamespace(remote=session),
        )
    ]
    train = TaskRequestBatch((), batch_metadata=BatchMetadata(2, "train"))
    evaluation = TaskRequestBatch((), batch_metadata=BatchMetadata(3, "eval"))
    async with asyncio.timeout(5):
        active = asyncio.create_task(pool.run(train))
        await started.wait()
        if not overlap:
            asyncio.get_running_loop().call_soon(finish.set)
        await pool.start_eval_session(run_name="test", eval_step=3)
        queued = asyncio.create_task(pool.run(train))
        await pool.run(evaluation)
        assert phases == (["train", "eval"] if overlap else ["train", "finished", "eval"])
        finish.set()
        await active
        await pool.stop_eval_session()
        await queued
        assert phases[-2:] == ["train", "finished"]
