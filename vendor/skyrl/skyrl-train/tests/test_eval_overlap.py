# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
from types import SimpleNamespace

import pytest
from omegaconf import open_dict
from skyrl_train.config.utils import get_default_config
from skyrl_train.rollouts.buffer import RolloutBuffer
from skyrl_train.rollouts.context import TrainingContext
from skyrl_train.rollouts.workers import RolloutWorkerPool, RolloutWorkerResources
from skyrl_train.trainer import RayPPOTrainer
from skyrl_train.trajectory_runners.types import BatchMetadata, TaskRequestBatch
from tests.cpu.test_prompt_quarantine import Prompts
from tests.test_rollout_buffer import commit_group


@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.asyncio
async def test_evaluation_overlaps_both_active_and_new_requests_or_drains_first(overlap):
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
        # Give the queued request a chance to reach the routing gate in both modes.
        await asyncio.sleep(0)
        await pool.run(evaluation)
        assert phases == (["train", "train", "eval"] if overlap else ["train", "finished", "eval"])
        finish.set()
        await active
        await pool.stop_eval_session()
        await queued
        assert phases[-2:] == (["finished", "finished"] if overlap else ["train", "finished"])


@pytest.mark.asyncio
@pytest.mark.parametrize("overlap,step,refill", [(True, 10, True), (False, 10, False), (True, 20, False)])
async def test_full_rolling_window_refills_after_snapshot_during_evaluation(monkeypatch, overlap, step, refill):
    cfg = get_default_config()
    with open_dict(cfg):
        cfg.trainer.train_batch_size = cfg.trainer.policy_mini_batch_size = 1
        cfg.trainer.placement.colocate_all = False
        cfg.trainer.rollout_buffer.batch_policy = "rolling"
        cfg.trainer.rollout_buffer.max_staleness_steps = 16
        cfg.trainer.rollout_buffer.dispatch_batches = 8
        cfg.trainer.overlap_eval_with_rollouts = overlap
        cfg.trainer.callbacks = [{"type": "checkpoint", "save_steps": 5}, {"type": "evaluation", "eval_steps": 10}]
        cfg.trainer.max_steps = 20
        cfg.generator.n_samples_per_prompt = 2

    class Dataset(Prompts):
        def collate_fn(self, items):
            return [{"uid": str(i), "input": SimpleNamespace(metadata=SimpleNamespace(uid=str(i)))} for i in items]

    def local_buffer(config):
        buffer = RolloutBuffer(config)
        return SimpleNamespace(
            local=buffer,
            publish=SimpleNamespace(remote=buffer.publish),
            acquire_lease=SimpleNamespace(remote=buffer.acquire_lease),
        )

    async def start_session(**kwargs):
        events.append(("session", context.policy_step))

    async def stop_session():
        pass

    started = asyncio.Queue()

    async def run_task(task, writer):
        await commit_group(buffer, task.lease)
        started.put_nowait((task.lease.policy_step, task.lease.batch_id))
        return 1

    monkeypatch.setattr("skyrl_train.rollouts.context.start_rollout_buffer", local_buffer)
    monkeypatch.setattr("skyrl_train.rollouts.context.ray.kill", lambda actor: None)
    workers = SimpleNamespace(run_task=run_task, start_eval_session=start_session, stop_eval_session=stop_session)
    dataset = Dataset(20)
    context = TrainingContext.from_config(cfg, dataset, workers)
    tracker = SimpleNamespace(log=lambda *args, **kwargs: None)
    trainer = RayPPOTrainer(cfg, tracker, None, dataset, None, workers, context)
    trainer.global_step = trainer._inference_policy_step = step
    trainer.eval_dataset = [1]
    events = []

    async def snapshot(state):
        events.append(("snapshot", context.policy_step))

    async def evaluate(*, evaluation_pool):
        events.append(("evaluation", context.policy_step))
        if refill:
            assert await context.wait(started.get()) == (step + 1, step + 8)
        return {}

    trainer._save_intermediate_checkpoint = snapshot
    trainer.eval = evaluate
    buffer = context._buffer.local
    async with asyncio.timeout(5):
        context.start()
        try:
            await trainer._publish(step)
            for _ in range(8):
                await context.wait(started.get())
            assert (await buffer.admit(1)).selection is not None
            await trainer._run_step_end_callbacks(trainer._create_trainer_state(epoch=0))
        finally:
            await context.close()
    assert events == [("snapshot", step), ("session", step), ("evaluation", step + int(refill))]
    assert trainer.all_metrics["rollout/in_flight_groups_at_eval"] == 0
    assert trainer.all_metrics["rollout/groups_dispatched_during_eval"] == int(refill)
