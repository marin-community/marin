# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise fresh SkyRL training loops without Ray, a model download or GPUs."""

import asyncio
import hashlib
import importlib.util
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

if importlib.util.find_spec("skyrl_train") is not None:
    import torch
    from finestore.rl.run_records import METRIC_ATTEMPT_IDS, read_attempt_metrics
    from marinskyrl.checkpoint_paths import LATEST_CHECKPOINT_FILE, mix_transition_digest
    from omegaconf import open_dict
    from skyrl_train.callbacks.builtin import CheckpointCallback, LoggingCallback
    from skyrl_train.config.utils import get_default_config
    from skyrl_train.dynamic_sampling import GroupSelectionPolicy, GroupSelectionResult
    from skyrl_train.group_admission import AdmissionRejection, GroupAdmissionPolicy, GroupAdvantageInvariant
    from skyrl_train.io import io
    from skyrl_train.rollouts.buffer import (
        BatchPolicy,
        RolloutBuffer,
        RolloutBufferConfig,
        RolloutContentPolicy,
        write_trajectory_batch,
    )
    from skyrl_train.rollouts.context import TrainingContext, prompt_order_from_config
    from skyrl_train.rollouts.loader import PromptLoader
    from skyrl_train.rollouts.payloads import ObjectStorePayloads
    from skyrl_train.telemetry import ConsumedWork
    from skyrl_train.trainer import BatchSummary
    from skyrl_train.trajectory_runners.types import TrajectoryBatch
    from skyrl_train.utils.tracking import Tracking
    from skyrl_train.weight_sync.expert_block.driver import ExpertBlockSync, SyncTimings
    from skyrl_train.workers.worker import PPORayActorGroup
    from tests.cpu.task_specs import lowered_task, task_input, text_task

    from experiments.post_training.mochi_levanter.restart import RestartInjected, RestartTrainer
    from experiments.post_training.mochi_levanter.training_driver import MochiTrainer, _identity
else:
    pytest.skip("Requires the SkyRL CPU environment", allow_module_level=True)


class _Dataset(list):
    prompts_dropped_too_long = 0

    def uid(self, index):
        return self[index]["uid"]

    def collate_fn(self, items):
        return items


class _Policy:
    """One scalar per admitted prompt stands in for a native optimizer update."""

    def __init__(self, cfg):
        self.buffer_identity = _identity(cfg.trainer.rollout_buffer)
        self.data_identity = _identity(cfg.data.train_data)
        self.steps = []
        self.versions = []

    @property
    def step(self):
        return len(self.steps)

    def save(self, path):
        directory = Path(path)
        directory.mkdir(parents=True)
        data = json.dumps(self.steps).encode()
        (directory / "state").write_bytes(data)
        (directory / "buffer").write_text(self.buffer_identity)
        (directory / "data").write_text(self.data_identity)
        (directory / "metadata.json").write_text(
            json.dumps({"step": self.step, "state_sha256": hashlib.sha256(data).hexdigest()})
        )
        return str(directory)

    def restore(self, path, *, buffer_identity, data_identity):
        assert (Path(path) / "buffer").read_text() == buffer_identity
        assert (Path(path) / "data").read_text() == data_identity
        self.steps = json.loads((Path(path) / "state").read_bytes())
        return self.step

    def async_run_ray_method(self, dispatch, method):
        assert method == "barrier_all"
        return []

    async def sync(self, version):
        self.versions.append(self.step)
        return SyncTimings(1, 1, 1, 1, 1)

    async def verify(self, version):
        assert self.versions[-1] == version
        return {"verify_seconds": 0.1}

    async def pause_generation(self):
        pass

    async def resume_generation(self, policy_step):
        assert policy_step == self.versions[-1] + 1


class _CpuSteps:
    async def _init_weight_sync(self):
        # The CPU double owns both the model state and its publication history.
        self._expert_block_sync = cast(ExpertBlockSync, self.policy_model)

    async def _train_step(self, epoch, step_wall):
        admission = await self.context.wait(self.buffer.admit(5))
        await self.context.wait(self.in_flight.wait())
        (group,) = admission.admitted
        (payload,) = await self.context._payloads.fetch(self.buffer.payload_refs(self.global_step, (group.index,)))
        assert payload.uid == group.uid and payload.policy_step == group.policy_step
        assert payload.trajectory_batch["rollout_policy_steps"] == [[group.policy_step], [group.policy_step]]
        assert group.row_facts.stamped_loss_tokens == (1, 1)
        self.policy_model.steps.append(group.uid)
        self._policy_version_step = self.global_step
        self.all_metrics.update(
            {
                "policy/step": self.global_step,
                "policy/trained_tokens": group.response_tokens,
                "rollout/token_age_max": self.global_step - group.policy_step,
            }
        )
        await self._sync_policy_for_rollouts(reason="training_step")
        work = ConsumedWork(group.sample_count, group.response_tokens, group.response_tokens)
        return BatchSummary(work, {}, group.sample_count)


class _CpuTrainer(_CpuSteps, RestartTrainer):
    pass


class _CpuMixTrainer(_CpuSteps, MochiTrainer):
    pass


async def _attempt(
    root: Path,
    attempt: str,
    *,
    completed: int = 1,
    seed: int = 0,
    shuffle: bool = False,
    family: str | None = None,
    source: Path | None = None,
    max_steps: int = 2,
):
    cfg = get_default_config()
    invariant = GroupAdvantageInvariant.minimum_baseline_eligible(physical_group_size=2, minimum_group_size=2)
    with open_dict(cfg):
        cfg.runtime = {"run_id": "rl/mochi-levanter/restart-local", "attempt_id": attempt}
        cfg.trainer.seed = seed
        cfg.data.shuffle = shuffle
        cfg.trainer.strategy = "levanter"
        cfg.trainer.placement.colocate_all = False
        cfg.trainer.training_metrics = False
        cfg.trainer.offload_optimizer_during_rollouts = False
        cfg.trainer.train_batch_size = cfg.trainer.policy_mini_batch_size = 1
        cfg.trainer.max_steps = max_steps
        cfg.trainer.ckpt_interval = 1
        cfg.trainer.max_ckpts_to_keep = 2
        cfg.trainer.resume_mode = "latest"
        cfg.trainer.restore_dataloader_state = True
        cfg.trainer.reset_global_step_on_resume = False
        cfg.trainer.ckpt_path = str(root)
        cfg.trainer.export_path = str(root / "exports")
        cfg.generator.expert_block_sync.verify = True
        cfg.trainer.algorithm.resolved_group_advantage = invariant.to_config()

        if family is not None:
            cfg.data.train_data = [family]
            cfg.runtime.tokenizer_source = "tokenizer"
            cfg.runtime.input_artifacts = {family: [family, "fixture"]}
            cfg.trainer.rollout_buffer.batch_policy = "rolling"
            cfg.trainer.rollout_buffer.groups_per_family = {family: 1}
            cfg.trainer.rollout_buffer.object_store_root = str(root.parent / "payloads")
            cfg.trainer.rollout_buffer.dispatch_batches = 3
            cfg.trainer.rollout_buffer.max_staleness_steps = 3 if source is not None else 2
        if source is not None:
            cfg.trainer.resume_path = str(source / "global_step_1")
        if source is not None and family == "new":
            cfg.trainer.levanter_mix_transition = mix_transition_digest(
                [("old", "fixture")], {"old": 1}, [("new", "fixture")], {"new": 1}
            )

    prefix = family or "task"
    dataset = _Dataset(
        {"uid": f"{prefix}-{i}", "input": task_input(lowered_task(text_task(f"{prefix}-{i}")))} for i in range(8)
    )
    loader = PromptLoader(
        dataset,
        prompt_order_from_config(cfg, dataset),
        batch_size=1,
        minimum_pool_size=3,
        max_stale_retries=1,
        max_unusable_groups=1,
        families={row["uid"]: family for row in dataset} if family else None,
        family_minimums={family: 4} if family else None,
    )
    config = RolloutBufferConfig(
        1,
        1,
        cfg.trainer.rollout_buffer.max_staleness_steps if family else 2,
        BatchPolicy.ROLLING,
        None,
        None,
        samples_per_prompt=2,
        groups_per_family={family: 1} if family else {},
        dispatch_batches=cfg.trainer.rollout_buffer.dispatch_batches,
    )
    buffer = RolloutBuffer(config)
    in_flight = asyncio.Event()
    started = []

    async def snapshot():
        return buffer.snapshot()

    async def run_task(task, writer):
        uid = task.prompt["uid"]
        assert policy.versions and policy.versions[-1] + 1 == task.lease.policy_step
        started.append(uid)
        if len(started) > completed:
            in_flight.set()
            await asyncio.Event().wait()
        batch = TrajectoryBatch(
            prompt_token_ids=[[1], [1]],
            response_ids=[[2], [3]],
            loss_masks=[[1], [1]],
            rewards=[0.0, 1.0],
            rollout_policy_steps=[[task.lease.policy_step], [task.lease.policy_step]],
        )
        return await write_trajectory_batch(task, writer, batch)

    actor = SimpleNamespace(
        commit=SimpleNamespace(remote=buffer.commit),
        publish=SimpleNamespace(remote=buffer.publish),
        acquire_lease=SimpleNamespace(remote=buffer.acquire_lease),
        snapshot=SimpleNamespace(remote=snapshot),
        restore=SimpleNamespace(remote=buffer.restore),
    )
    context = TrainingContext(
        loader,
        config,
        actor,
        RolloutContentPolicy(
            GroupAdmissionPolicy(invariant, rollout_logprobs_required=False), GroupSelectionPolicy(None)
        ),
        SimpleNamespace(run_task=run_task),
        ObjectStorePayloads(str(root.parent / "payloads") if family else str(root / "payloads" / attempt)),
        sampling_params={},
        rollout_spans=False,
    )
    policy = _Policy(cfg)
    with Tracking("mochi", "restart", backends=("records",), config=cfg) as tracker:
        trainer_type = _CpuMixTrainer if source else _CpuTrainer
        trainer = trainer_type(
            cfg=cfg,
            tracker=tracker,
            tokenizer=SimpleNamespace(pad_token_id=0),
            train_dataset=dataset,
            inference_engine_client=policy,
            trajectory_runner=None,
            context=context,
            callbacks=[CheckpointCallback(save_steps=1), LoggingCallback()],
        )
        trainer.policy_model = cast(PPORayActorGroup, policy)
        trainer.buffer = buffer
        trainer.in_flight = in_flight
        async with asyncio.timeout(10):
            await trainer._train_loop()
    return policy, started


def test_expanded_age_window_consumes_the_writers_ready_group_once(tmp_path):
    old, new = tmp_path / "writer", tmp_path / "destination"
    with pytest.raises(RestartInjected):
        asyncio.run(_attempt(old, "first", family="old", completed=2))
    policy, started = asyncio.run(_attempt(new, "second", family="old", source=old, completed=0))
    assert policy.steps == ["old-0", "old-1"]
    assert started == ["old-2"]


def test_mix_transition_discards_writer_work_and_recovers_new_cursor(tmp_path):
    old, new = tmp_path / "writer", tmp_path / "destination"
    with pytest.raises(RestartInjected):
        asyncio.run(_attempt(old, "first", family="old", completed=2))
    policy, started = asyncio.run(_attempt(new, "second", family="new", source=old))
    assert policy.steps == ["old-0", "new-0"]
    assert policy.versions == [1, 2]
    assert started == ["new-0", "new-1"]
    metrics = read_attempt_metrics(str(new / "exports"), "second")[2]
    assert metrics["rollout/transition_discarded_ready"] == 1
    assert metrics["rollout/transition_discarded_retries_and_pending"] == 1

    policy, started = asyncio.run(_attempt(new, "third", family="new", source=old, max_steps=3))
    assert policy.steps == ["old-0", "new-0", "new-1"]
    assert policy.versions == [2, 3]
    assert started == ["new-1", "new-2"]


def test_restart_regenerates_pending_prompt_and_republishes_restored_policy(tmp_path):
    with pytest.raises(RestartInjected):
        asyncio.run(_attempt(tmp_path, "first"))
    first = json.loads((tmp_path / "restart-1.json").read_bytes())
    assert first["rollouts"]["retries"] == 1

    policy, started = asyncio.run(_attempt(tmp_path, "second"))
    assert policy.steps == ["task-0", "task-1"]
    assert started == ["task-1", "task-2"]
    assert policy.versions == [1, 2]
    final = json.loads((tmp_path / "restart-2.json").read_bytes())
    assert final["restored_attempt"] == "first"
    assert final["restored_state_sha256"] == first["state_sha256"]
    assert final["state_sha256"] != first["state_sha256"]
    history = read_attempt_metrics(str(tmp_path / "exports"), "second")
    updates = {
        step: (row["policy/step"], row[METRIC_ATTEMPT_IDS]["policy/step"]) for step, row in history.items() if step
    }
    assert updates == {1: (1, "first"), 2: (2, "second")}


def test_restart_trains_committed_rollout_once_and_keeps_its_policy_stamp(tmp_path):
    with pytest.raises(RestartInjected):
        asyncio.run(_attempt(tmp_path, "first", completed=2))
    first = json.loads((tmp_path / "restart-1.json").read_bytes())
    assert first["rollouts"]["ready_groups"] == first["rollouts"]["retries"] == 1

    policy, started = asyncio.run(_attempt(tmp_path, "second", completed=0))
    assert policy.steps == ["task-0", "task-1"]
    assert started == ["task-2"]
    final = json.loads((tmp_path / "restart-2.json").read_bytes())
    assert final["max_token_age"] == 1
    assert final["rollouts"]["ready_groups"] == 0


@pytest.mark.parametrize("seed,shuffle", [(1, True), (0, False)])
def test_restart_rejects_changed_prompt_order_before_republishing(tmp_path, seed, shuffle):
    with pytest.raises(RestartInjected):
        asyncio.run(_attempt(tmp_path, "first", shuffle=True))
    with pytest.raises(RuntimeError, match="rollout buffer"):
        asyncio.run(_attempt(tmp_path, "second", seed=seed, shuffle=shuffle))
    assert not (tmp_path / "global_step_2").exists()


@pytest.mark.parametrize("change", ["retry", "selection", "rejection"])
def test_restart_rejects_changed_rollout_state_before_republishing(tmp_path, change):
    with pytest.raises(RestartInjected):
        asyncio.run(_attempt(tmp_path, "first", completed=2))
    path = tmp_path / "global_step_1" / "data.pt"
    saved = torch.load(path, weights_only=False)
    (group,) = saved.ready
    if change == "retry":
        saved.loader.retries.clear()
    elif change == "selection":
        group.verdict = replace(group.verdict, selection=GroupSelectionResult.INSUFFICIENT_REWARD_SPREAD)
    else:
        group.verdict = replace(group.verdict, rejections=(AdmissionRejection.FULLY_MASKED,))
    torch.save(saved, path)
    with pytest.raises(RuntimeError, match="rollout buffer"):
        asyncio.run(_attempt(tmp_path, "second"))
    assert not (tmp_path / "global_step_2").exists()


def test_restart_saves_again_after_losing_the_latest_marker_write(tmp_path, monkeypatch):
    with pytest.raises(RestartInjected):
        asyncio.run(_attempt(tmp_path, "first"))
    marker = tmp_path / LATEST_CHECKPOINT_FILE
    write = io.write_bytes_atomic

    def interrupt_marker(path, payload):
        if Path(path) == marker:
            raise RuntimeError("Interrupted before checkpoint commit")
        write(path, payload)

    with monkeypatch.context() as patch:
        patch.setattr(io, "write_bytes_atomic", interrupt_marker)
        with pytest.raises(RuntimeError, match="Interrupted before checkpoint commit"):
            asyncio.run(_attempt(tmp_path, "interrupted"))
    assert marker.read_text() == "1"
    policy_dir = tmp_path / "global_step_2" / "policy"
    (orphan,) = policy_dir.rglob("state")
    orphan.write_bytes(b"uncommitted")

    policy, _ = asyncio.run(_attempt(tmp_path, "retry"))
    assert policy.steps == ["task-0", "task-1"]
    assert marker.read_text() == "2"
    assert orphan.read_bytes() == b"uncommitted"
    (committed,) = set(policy_dir.rglob("state")) - {orphan}
    assert json.loads(committed.read_bytes()) == policy.steps


def test_restart_rejects_substituted_learner_checkpoint(tmp_path):
    with pytest.raises(RestartInjected):
        asyncio.run(_attempt(tmp_path, "first"))
    directory = tmp_path / "global_step_1" / "policy" / "attempt-first" / "step-1"
    data = json.dumps(["other-task"]).encode()
    (directory / "state").write_bytes(data)
    (directory / "metadata.json").write_text(json.dumps({"step": 1, "state_sha256": hashlib.sha256(data).hexdigest()}))
    with pytest.raises(RuntimeError, match="learner"):
        asyncio.run(_attempt(tmp_path, "second"))
    assert not (tmp_path / "global_step_2").exists()
