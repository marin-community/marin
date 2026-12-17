import asyncio
from multiprocessing.context import BaseContext
from pathlib import Path

import pytest
import torch
from finestore.rl.run_records import METRIC_METADATA_KEYS
from rigging.timing import Deadline, ExponentialBackoff
from skyrl_train.callbacks.base import TrainerCallback, TrainerControl, TrainerState

from tests.batch_assertions import WORKER_OMITTED_METRICS, assert_metric_parity
from tests.cpu.tiny_training import experiment
from tests.cpu.tiny_training.experiment import RolloutShape, TrainingMode, read_metrics
from tests.cpu.tiny_training.tiny_model import build_tiny_policy

pytestmark = [pytest.mark.slow, pytest.mark.timeout(900)]


RUN_TIMEOUT_SECONDS = 300
# Archiving one group takes under a second, retries included; a minute stays well inside RUN_TIMEOUT_SECONDS.
READY_GROUP_TIMEOUT_SECONDS = 60


@pytest.fixture(scope="module")
def tiny_policy(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_tiny_policy(tmp_path_factory.mktemp("tiny_policy"))


def _trained_steps(root: Path) -> list[dict]:
    return [
        {key: value for key, value in record.items() if key not in METRIC_METADATA_KEYS}
        for record in read_metrics(root)
        if "policy/raw_grad_norm" in record
    ]


def _worker_batch_config(root: Path, tiny_policy: Path, builder: str):
    cfg = experiment.tiny_training_config(
        root,
        tiny_policy,
        TrainingMode.SYNC,
        RolloutShape.SINGLE_TURN,
        max_steps=2,
        checkpoint_interval=-1,
        dp_size=2,
        micro_batch_size=3,
        dump_data_batch=False,
    )
    cfg.trainer.batch_builder = builder
    # Serial rollout admission gives both builders the same row order.
    cfg.trajectory_runner.rollout_workers.num_workers = 1
    cfg.trainer.rollout_buffer.max_in_flight = 1
    cfg.trainer.train_batch_size = cfg.trainer.policy_mini_batch_size = 3
    cfg.trainer.training_metrics = True
    cfg.trainer.algorithm.advantage_estimator = "grpo"
    cfg.trainer.algorithm.group_advantage_min_size = None
    cfg.generator.trajectory_reward_shaping.enabled = True
    cfg.generator.trajectory_reward_shaping.overlong.penalty_scale = 0.0
    return cfg


def _run_worker_batch_case(runs: BaseContext, cfg, target=experiment.run_tiny_training):
    run = runs.Process(target=target, args=(cfg,))
    run.start()
    run.join(RUN_TIMEOUT_SECONDS)
    if run.exitcode is None:
        run.kill()
        run.join()
        pytest.fail("worker training did not finish")
    assert run.exitcode == 0


def test_worker_batches_match_two_driver_updates(forkserver_context: BaseContext, tmp_path: Path, tiny_policy: Path):
    results = {}
    for builder in ("driver", "worker"):
        root = tmp_path / builder
        root.mkdir()
        _run_worker_batch_case(forkserver_context, _worker_batch_config(root, tiny_policy, builder))
        results[builder] = _trained_steps(root)
    steps, baseline = results["worker"], results["driver"]
    assert [row["trainer/global_step"] for row in steps] == [1, 2]
    assert all(row["policy/raw_grad_norm"] > 0 for row in steps)
    required = {"policy/policy_loss", "policy/raw_grad_norm"}
    for actual, expected in zip(steps, baseline, strict=True):
        assert_metric_parity(actual, expected, required=required, absent=WORKER_OMITTED_METRICS)
    assert all(row["generate/avg_num_tokens"] > 0 for row in steps)


def test_step_wise_update_count_in_worker_checkpoints(forkserver_context, tmp_path, tiny_policy):
    cfg = experiment.tiny_training_config(
        tmp_path,
        tiny_policy,
        TrainingMode.SYNC,
        RolloutShape.STEP_WISE,
        max_steps=1,
        checkpoint_interval=1,
        dp_size=2,
        micro_batch_size=2,
    )
    cfg.trainer.train_batch_size = 4
    cfg.trainer.policy_mini_batch_size = 2
    cfg.generator.n_samples_per_prompt = 3
    cfg.trainer.update_epochs_per_batch = 2
    _run_worker_batch_case(forkserver_context, cfg)

    # Two prompts times three samples give a target of six turns before padding.
    [step] = _trained_steps(tmp_path)
    expected = 2 * (int(step["consumed/sequences"]) // 6)
    assert step["policy/policy_update_steps"] == expected
    for rank in range(2):
        checkpoint = torch.load(tmp_path / f"ckpts/global_step_1/policy/rank_{rank}.pt", weights_only=False)
        assert {state["step"].item() for state in checkpoint["optimizer"]["state"].values()} == {expected}
        assert checkpoint["scheduler"]["last_epoch"] == expected


class ReadyGroupBeforeFinalCheckpoint(TrainerCallback):
    """Hold the final checkpoint until the rollout state it saves holds a trainable group.

    Rollout workers archive each finished group before the buffer admits it, so without the wait the groups
    generated for the next step reach the buffer only if archiving finishes within the last training step.
    """

    async def on_step_end_async(self, state: TrainerState, control: TrainerControl, *, trainer, **kwargs) -> None:
        if not (state.is_last_step and control.should_save):
            return
        deadline = Deadline.from_seconds(READY_GROUP_TIMEOUT_SECONDS)
        backoff = ExponentialBackoff()
        while not deadline.expired():
            rollout_state = await trainer.context.state_dict()
            if any(group.verdict.trainable for group in rollout_state.ready):
                return
            await asyncio.sleep(backoff.next_interval())


class ReadyCheckpointExp(experiment.TinyTrainingExp):
    def get_trainer(self, *args, **kwargs):
        trainer = super().get_trainer(*args, **kwargs)
        trainer.callback_handler.add_callback(ReadyGroupBeforeFinalCheckpoint())
        return trainer


def run_with_ready_checkpoint(cfg):
    experiment.run_with_exp(cfg, ReadyCheckpointExp)


def test_worker_reads_shared_object_payloads_and_trains_after_resume(forkserver_context, tmp_path, tiny_policy):
    cfg = experiment.tiny_training_config(
        tmp_path,
        tiny_policy,
        TrainingMode.ASYNC,
        RolloutShape.SINGLE_TURN,
        max_steps=2,
        checkpoint_interval=1,
        dp_size=2,
        micro_batch_size=4,
        dump_data_batch=False,
    )
    cfg.trainer.batch_builder = "worker"
    _run_worker_batch_case(forkserver_context, cfg, target=run_with_ready_checkpoint)
    assert [row["trainer/global_step"] for row in _trained_steps(tmp_path)] == [1, 2]
    assert list((tmp_path / "rollouts").rglob("*.pkl"))
    state = torch.load(tmp_path / "ckpts/global_step_2/data.pt", weights_only=False)
    assert any(group.verdict.trainable for group in state.ready)
    assert all(group.verdict.row_facts is None for group in state.ready)
    cfg.trainer.max_steps = 3
    _run_worker_batch_case(forkserver_context, cfg)
    steps = _trained_steps(tmp_path)
    assert [row["trainer/global_step"] for row in steps] == [1, 2, 3]
