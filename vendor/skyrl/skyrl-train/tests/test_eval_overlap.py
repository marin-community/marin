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
from tests.rollout_support import Prompts, commit_group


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
@pytest.mark.parametrize(
    "overlap,step,refill_at",
    [
        (True, 10, "evaluation"),
        (True, 10, "teardown"),
        (True, 10, "early_stop"),
        (False, 10, None),
        (True, 20, None),
    ],
)
async def test_full_rolling_window_refills_after_snapshot_during_evaluation(monkeypatch, overlap, step, refill_at):
    window = 8
    cfg = get_default_config()
    with open_dict(cfg):
        cfg.trainer.train_batch_size = cfg.trainer.policy_mini_batch_size = 1
        cfg.trainer.placement.colocate_all = False
        cfg.trainer.rollout_buffer.batch_policy = "rolling"
        cfg.trainer.rollout_buffer.max_staleness_steps = 16
        cfg.trainer.rollout_buffer.dispatch_batches = window
        cfg.trainer.overlap_eval_with_rollouts = overlap
        cfg.trainer.callbacks = [
            {"type": "checkpoint", "save_steps": 5},
            {"type": "evaluation", "eval_steps": 10, "stop_when": {"eval/score": {"minimum": 0.5}}},
        ]
        cfg.trainer.max_steps = 20
        cfg.generator.n_samples_per_prompt = 2

    class Dataset(Prompts):
        def collate_fn(self, items):
            return [{"uid": str(i), "input": SimpleNamespace(metadata=SimpleNamespace(uid=str(i)))} for i in items]

    teardown = asyncio.Event()
    refill_failed = asyncio.Event()
    completed_groups = asyncio.Queue()
    committed = []
    snapshots = []
    buffer: RolloutBuffer

    def local_buffer(config):
        nonlocal buffer
        buffer = RolloutBuffer(config)

        async def acquire():
            lease = await buffer.acquire_lease()
            if refill_at == "teardown" and lease.policy_step == step + 1:
                await teardown.wait()
            return lease

        return SimpleNamespace(
            publish=SimpleNamespace(remote=buffer.publish),
            acquire_lease=SimpleNamespace(remote=acquire),
        )

    async def start_session(**kwargs):
        events.append(("session", context.policy_step))

    async def stop_session():
        if refill_at == "teardown":
            teardown.set()
            assert await context.wait(completed_groups.get()) == (step + 1, step + window)

    async def run_task(task, writer):
        if refill_at == "early_stop" and task.lease.policy_step == step + 1:
            refill_failed.set()
            raise RuntimeError("Next-batch rollout failed")
        await commit_group(buffer, task.lease)
        committed.append(task.lease.lease_id)
        completed_groups.put_nowait((task.lease.policy_step, task.lease.batch_id))
        return 1

    monkeypatch.setattr("skyrl_train.rollouts.context.start_rollout_buffer", local_buffer)
    monkeypatch.setattr("skyrl_train.rollouts.context.ray.kill", lambda actor: None)
    workers = SimpleNamespace(run_task=run_task, start_eval_session=start_session, stop_eval_session=stop_session)
    dataset = Dataset(20)
    context = TrainingContext.from_config(cfg, dataset, workers)
    logged = []
    tracker = SimpleNamespace(log=lambda metrics, **kwargs: logged.append(metrics))
    trainer = RayPPOTrainer(cfg, tracker, None, dataset, None, workers, context)
    trainer.eval_dataset = [1]
    events = []

    async def snapshot(state):
        snapshots.append(buffer.snapshot())

    async def evaluate(*, evaluation_pool):
        events.append(("evaluation", context.policy_step))
        if trainer.global_step == 0:
            return {"eval/score": 0.0}
        if refill_at == "evaluation":
            assert await context.wait(completed_groups.get()) == (step + 1, step + window)
        elif refill_at == "early_stop":
            await refill_failed.wait()
        return {"eval/score": 1.0}

    trainer._save_intermediate_checkpoint = snapshot
    trainer.eval = evaluate
    async with asyncio.timeout(5):
        if refill_at == "early_stop":
            trainer._inference_policy_step = 0
            await trainer._run_pretraining_evaluation(trainer._create_trainer_state(epoch=0))
            events.clear()
        trainer.global_step = trainer._inference_policy_step = step
        context.start()
        try:
            await trainer._publish(step)
            for _ in range(window):
                await context.wait(completed_groups.get())
            assert (await buffer.admit(1)).selection is not None
            await trainer._run_step_end_callbacks(trainer._create_trainer_state(epoch=0))
        finally:
            await context.close()
    refill = refill_at is not None
    if refill_at == "early_stop":
        assert logged[-1]["eval/score_improvement"] == 1.0
        assert trainer._control.should_training_stop
    (saved,) = snapshots
    # The first lease was consumed. A refill belongs to the next policy.
    assert [group.payload for group in saved.ready] == committed[1:window]
    assert not saved.leases
    assert events == [("session", step), ("evaluation", step + int(refill))]
    assert trainer.all_metrics["rollout/in_flight_groups_at_eval"] == 0
    assert trainer.all_metrics["rollout/groups_dispatched_during_eval"] == int(refill)
