import asyncio
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import ray
import torch
from omegaconf import OmegaConf
from marinskyrl.checkpoint_paths import BEST_CHECKPOINT_FILENAME, LATEST_CHECKPOINT_FILE

from skyrl_train.callbacks.base import CallbackHandler, TrainerControl, TrainerState
from skyrl_train.checkpoint_listing import ROLLOUT_STATE_FILENAME
from skyrl_train.hf_export_schema import TRAINER_STATE_FILENAME
from skyrl_train.utils.trainer_utils import ResumeMode
from skyrl_train.callbacks.builtin import create_callbacks_from_config
from skyrl_train.config.utils import get_default_config
from skyrl_train.dynamic_sampling import GroupSelectionResult
from skyrl_train.rollouts.buffer import (
    BatchPolicy,
    GroupRewards,
    PayloadReference,
    RolloutBuffer,
    RolloutBufferConfig,
    RolloutVerdict,
)
from skyrl_train.rollouts.context import TrainingContextState
from skyrl_train.rollouts.loader import PromptLoaderState
from skyrl_train.telemetry import GeneratedWork
from skyrl_train.timing_observability import StepWallTime
from skyrl_train.trainer import RayPPOTrainer


class CheckpointPolicy:
    """Local policy RPC boundary that rejects overwriting an existing shard."""

    def async_run_ray_method(self, _dispatch, _method, *, ckpt_dir, tokenizer):
        directory = Path(ckpt_dir)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "weights.pt").open("xb") as shard:
            shard.write(b"policy weights")
        return []


@pytest.fixture
def checkpoint_trainer(tmp_path, monkeypatch):
    # Keep only accelerator RPCs local; snapshot serialization, asynchronous
    # marker publication, and best-checkpoint selection use production code.
    monkeypatch.setattr(ray, "get", lambda result: result)
    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer.cfg = get_default_config()
    trainer.cfg.trainer.ckpt_path = str(tmp_path)
    trainer.cfg.trainer.max_ckpts_to_keep = -1
    trainer.global_step = 2
    trainer._last_saved_step = None
    trainer._pending_checkpoint_upload = None
    trainer._pending_checkpoint_save = None
    trainer.colocate_all = False
    trainer.policy_model = CheckpointPolicy()
    trainer.tokenizer = None
    trainer.distillation_scored_tokens_total = 0
    trainer._ftpo_stopped = False
    trainer._domain_balancer = None
    trainer.all_timings = {}
    trainer.callback_handler = CallbackHandler()
    trainer._control = TrainerControl()

    async def rollout_state():
        return TrainingContextState(PromptLoaderState({"epoch": 0, "position": 2}, []), [], None)

    trainer.context = SimpleNamespace(state_dict=rollout_state)
    trainer.all_metrics = {}
    trainer._checkpoint_save_failures = 0.0
    return trainer


@pytest.mark.asyncio
@pytest.mark.parametrize("cadence_save", ["absent", "pending", "committed"])
async def test_best_selection_reuses_cadence_checkpoint_without_overwriting_shards(tmp_path, checkpoint_trainer, cadence_save):
    trainer = checkpoint_trainer
    state = TrainerState(2, 0, 20, 20)
    if cadence_save != "absent":
        await trainer._save_intermediate_checkpoint(state)
        if cadence_save == "committed":
            await trainer._drain_checkpoint_upload()

    callback = create_callbacks_from_config(
        OmegaConf.create({"trainer": {"callbacks": [{
            "type": "best_checkpoint", "initial_model_uri": "base-model",
            "expected_tasks": 40, "minimum_scored_tasks": 40,
        }]}})
    )[0]
    await callback.on_evaluate_async(
        state, TrainerControl(), trainer=trainer,
        metrics={"eval/all/num_attempted": 40, "eval/all/num_scored": 40, "eval/all/avg_verifier_score": 0.5},
    )

    checkpoint = tmp_path / "global_step_2"
    selected = json.loads((tmp_path / "best_checkpoint.json").read_text())
    assert selected["model_uri"] == str(checkpoint / "policy")
    assert selected["model_format"] == "native"
    assert (checkpoint / "trainer_state.pt").is_file()
    assert (checkpoint / "data.pt").is_file()
    assert (checkpoint / "policy/weights.pt").read_bytes() == b"policy weights"

    # A later optimizer step must still save its own weights.
    trainer.global_step = 3
    await trainer.save_checkpoints()
    assert (tmp_path / "global_step_3/policy/weights.pt").read_bytes() == b"policy weights"


def test_rolling_cleanup_keeps_best_periodic_and_recent_checkpoints(tmp_path, monkeypatch):
    for step in range(1, 7):
        checkpoint = tmp_path / f"global_step_{step}"
        checkpoint.mkdir()
        (checkpoint / TRAINER_STATE_FILENAME).touch()
        (checkpoint / ROLLOUT_STATE_FILENAME).touch()
    (tmp_path / BEST_CHECKPOINT_FILENAME).write_text(json.dumps({"step": 1, "model_format": "native"}))
    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer.cfg = OmegaConf.create(
        {"trainer": {"ckpt_path": str(tmp_path), "max_ckpts_to_keep": 2, "checkpoint_keep_every": 2}}
    )
    trainer._node_ids = ["worker"]
    monkeypatch.setattr("skyrl_train.trainer.run_on_each_node", lambda *_args: None)

    trainer._cleanup_old_checkpoints(6)

    assert {path.name for path in tmp_path.glob("global_step_*")} == {
        "global_step_1",
        "global_step_2",
        "global_step_4",
        "global_step_5",
        "global_step_6",
    }


def test_rolling_cleanup_keeps_comparison_after_best_moves(tmp_path, monkeypatch):
    for step in (25, 50, 75, 100, 105, 110):
        checkpoint = tmp_path / f"global_step_{step}"
        checkpoint.mkdir()
        (checkpoint / TRAINER_STATE_FILENAME).touch()
        (checkpoint / ROLLOUT_STATE_FILENAME).touch()
    (tmp_path / BEST_CHECKPOINT_FILENAME).write_text(json.dumps({"step": 75, "model_format": "native"}))
    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer.cfg = OmegaConf.create({"trainer": {
        "ckpt_path": str(tmp_path), "max_ckpts_to_keep": 1, "checkpoint_keep_steps": [50],
    }})
    trainer._node_ids = ["worker"]
    monkeypatch.setattr("skyrl_train.trainer.run_on_each_node", lambda *_args: None)

    trainer._cleanup_old_checkpoints(110)

    assert {path.name for path in tmp_path.glob("global_step_*")} == {
        "global_step_50", "global_step_75", "global_step_110",
    }


@pytest.mark.asyncio
async def test_preservation_gates_reject_ineligible_step_zero_evaluation(tmp_path):
    config = OmegaConf.create(
        {
            "trainer": {
                "callbacks": [
                    {
                        "type": "best_checkpoint",
                        "initial_model_uri": "base-model",
                        "expected_tasks": 40,
                        "minimum_scored_tasks": 40,
                        "selection_metric": "identity",
                        "preservation_max_drop": {"preservation": 0.0},
                    }
                ]
            }
        }
    )
    callback = create_callbacks_from_config(config)[0]
    trainer = SimpleNamespace(
        cfg=SimpleNamespace(trainer=SimpleNamespace(ckpt_path=str(tmp_path), export_path=str(tmp_path / "exports")))
    )

    with pytest.raises(ValueError, match="eligible step-zero evaluation"):
        await callback.on_evaluate_async(
            TrainerState(0, 0, 20, 20),
            TrainerControl(),
            trainer=trainer,
            metrics={
                "eval/all/num_attempted": 40,
                "eval/all/num_scored": 39,
                "identity": 0.1,
                "preservation": 0.9,
            },
        )


@pytest.mark.asyncio
async def test_delayed_best_selection_preserves_baseline_gates_after_resume(tmp_path):
    saved_steps = []
    current_step = 0

    async def save_checkpoints(*, step):
        saved_steps.append(current_step)
        (tmp_path / f"weights-{current_step}").write_text("checkpoint")
        checkpoint = tmp_path / f"global_step_{current_step}"
        checkpoint.mkdir()
        (checkpoint / "trainer_state.pt").write_bytes(b"committed")

    trainer = SimpleNamespace(
        cfg=SimpleNamespace(trainer=SimpleNamespace(ckpt_path=str(tmp_path), export_path=str(tmp_path / "exports"))),
        save_checkpoints=save_checkpoints,
    )
    parameters = dict(
        initial_model_uri="base-model",
        expected_tasks=40,
        minimum_scored_tasks=40,
        selection_metric="identity",
        save_after_fraction=0.5,
        preservation_max_drop={"preservation": 0.0},
    )
    config = OmegaConf.create({"trainer": {"callbacks": [{"type": "best_checkpoint", **parameters}]}})
    callback = create_callbacks_from_config(config)[0]

    async def evaluate(step, identity, preservation, *, attempted=40):
        nonlocal current_step
        current_step = step
        return await callback.on_evaluate_async(
            TrainerState(step, 0, 20, 20),
            TrainerControl(),
            trainer=trainer,
            metrics={
                "eval/all/num_attempted": attempted,
                "eval/all/num_scored": 40,
                "identity": identity,
                "preservation": preservation,
            },
        )

    await evaluate(0, 0.1, 0.9)
    await evaluate(5, 1.0, 0.9)
    assert saved_steps == []
    await evaluate(10, 0.5, 0.9)
    assert saved_steps == [10]
    await evaluate(12, 0.99, 0.9, attempted=41)
    assert saved_steps == [10]
    callback = create_callbacks_from_config(config)[0]
    await evaluate(15, 0.8, 0.85)
    assert saved_steps == [10]
    await evaluate(20, 0.7, 0.9)
    assert saved_steps == [10, 20]
    await evaluate(20, 0.7, 0.9)
    assert saved_steps == [10, 20]
    selected = json.loads((tmp_path / "best_checkpoint.json").read_text())
    assert selected["step"] == 20
    assert selected["accuracy"] == 0.7
    assert selected["preservation_baseline"] == {"preservation": 0.9}
    assert selected["model_format"] == "native"
    (tmp_path / "best_checkpoint.json").unlink()
    assert json.loads((tmp_path / "exports/best_checkpoint.json").read_text()) == selected


class EvaluationRunner:
    def set_trajectory_sink(self, sink):
        pass

    async def start_eval_session(self, **kwargs):
        pass

    async def stop_eval_session(self):
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize("evaluation_result", ["success", "failure", "cancel"])
async def test_evaluation_overlaps_save_but_step_exit_and_best_pointer_wait_for_checkpoint(
    tmp_path, checkpoint_trainer, monkeypatch, evaluation_result,
):
    trainer = checkpoint_trainer
    checkpoint_started = asyncio.Event()
    evaluation_finished = asyncio.Event()
    evaluation_cancelled = asyncio.Event()
    release_save = threading.Event()
    loop = asyncio.get_running_loop()

    class SavingPolicy:
        def async_run_ray_method(self, *args, **kwargs):
            loop.call_soon_threadsafe(checkpoint_started.set)
            assert release_save.wait(timeout=10), "test did not release checkpoint storage"
            return CheckpointPolicy().async_run_ray_method(*args, **kwargs)

    # Only storage RPC and evaluation provider boundaries are local; the trainer's
    # phase scheduling, session, save, publication and best-selection are real.
    async def evaluate(**kwargs):
        await checkpoint_started.wait()
        evaluation_finished.set()
        if evaluation_result == "failure":
            raise RuntimeError("evaluation provider failed")
        if evaluation_result == "cancel":
            try:
                await asyncio.Future()
            finally:
                evaluation_cancelled.set()
        return {"eval/all/num_attempted": 40, "eval/all/num_scored": 40, "eval/all/avg_verifier_score": 0.5}

    monkeypatch.setattr("skyrl_train.trainer.evaluate", evaluate)
    trainer.policy_model = SavingPolicy()
    trainer.cfg.trajectory_runner.max_concurrent_tasks = 1
    trainer.eval_dataset = ["held-out task"]
    trainer.eval_dataloader = None
    trainer.eval_trajectory_runner = EvaluationRunner()
    trainer.eval_trajectory_sink = None
    trainer.inference_engine_client = None
    trainer._inference_policy_step = trainer.global_step
    trainer._policy_version_step = trainer.global_step
    trainer.tracker = SimpleNamespace(log=lambda *args, **kwargs: None)

    async def drain():
        pass

    trainer.context.pause_and_drain = drain
    trainer.context.resume = drain
    trainer.callback_handler = CallbackHandler(create_callbacks_from_config(OmegaConf.create({
        "trainer": {"callbacks": [
            {"type": "checkpoint", "save_steps": 2},
            {"type": "evaluation", "eval_steps": 2},
            {"type": "best_checkpoint", "initial_model_uri": "base-model", "expected_tasks": 40, "minimum_scored_tasks": 40},
        ]},
    })))
    step = asyncio.create_task(trainer._run_step_end_callbacks(TrainerState(2, 0, 20, 20)))
    try:
        await asyncio.wait_for(evaluation_finished.wait(), timeout=5)
        if evaluation_result == "cancel":
            step.cancel()
            await asyncio.wait_for(evaluation_cancelled.wait(), timeout=5)
        assert not (tmp_path / "best_checkpoint.json").exists()
        assert not step.done()
    finally:
        release_save.set()
    if evaluation_result == "failure":
        with pytest.raises(ExceptionGroup, match="TaskGroup"):
            await step
    elif evaluation_result == "cancel":
        # Trainer cancellation must join the frozen save before step exit.
        with pytest.raises(asyncio.CancelledError):
            await step
    else:
        await step
        selected = json.loads((tmp_path / "best_checkpoint.json").read_text())
        assert selected["model_uri"] == str(tmp_path / "global_step_2/policy")
    await trainer._drain_checkpoint_upload()
    assert (tmp_path / "global_step_2/policy/weights.pt").read_bytes() == b"policy weights"
    assert (tmp_path / "global_step_2/trainer_state.pt").is_file()
    assert (tmp_path / LATEST_CHECKPOINT_FILE).read_text() == "2"


@pytest.mark.asyncio
async def test_failed_cadence_save_preserves_marker_until_retry_commits(tmp_path, checkpoint_trainer):
    trainer = checkpoint_trainer

    class FailingPolicy:
        def async_run_ray_method(self, *args, **kwargs):
            raise OSError("object store unavailable")

    trainer.policy_model = FailingPolicy()
    await trainer._save_intermediate_checkpoint(TrainerState(2, 0, 20, 20))
    assert trainer.all_metrics["trainer/checkpoint_save_failures"] == 1
    assert not (tmp_path / LATEST_CHECKPOINT_FILE).exists()
    assert not (tmp_path / "best_checkpoint.json").exists()
    trainer.policy_model = CheckpointPolicy()
    await trainer.save_checkpoints()
    assert (tmp_path / "global_step_2/policy/weights.pt").is_file()
    assert (tmp_path / LATEST_CHECKPOINT_FILE).read_text() == "2"


@pytest.mark.asyncio
@pytest.mark.parametrize("resume", ["same-trainer", "after-restart", "imported"])
async def test_periodic_checkpoint_can_be_selected_on_write_once_storage(tmp_path, monkeypatch, resume):
    class PolicyStorage:
        def async_run_ray_method(self, _dispatch, method, **kwargs):
            if method == "save_checkpoint":
                path = Path(kwargs["ckpt_dir"]) / "rank_0.pt"
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open("xb") as shard:
                    shard.write(b"policy")
            return []

    async def rollout_state():
        return TrainingContextState(PromptLoaderState({}, []), [], None)

    config = OmegaConf.create(
        {
            "trainer": {
                "ckpt_path": str(tmp_path),
                "export_path": str(tmp_path / "exports"),
                "ckpt_interval": 1,
                "max_ckpts_to_keep": -1,
                "offload_optimizer_during_rollouts": False,
                "restore_dataloader_state": False,
                "report_prompt_exposure": False,
                "callbacks": [
                    {
                        "type": "best_checkpoint",
                        "initial_model_uri": "base-model",
                        "expected_tasks": 1,
                        "minimum_scored_tasks": 1,
                        "selection_metric": "score",
                    }
                ],
            }
        }
    )
    monkeypatch.setattr("skyrl_train.trainer.ray.get", lambda refs: refs)

    def make_trainer():
        trainer = RayPPOTrainer.__new__(RayPPOTrainer)
        trainer.cfg = config
        trainer.policy_model = PolicyStorage()
        trainer.critic_model = None
        trainer.context = SimpleNamespace(state_dict=rollout_state)
        trainer.tokenizer = None
        trainer.all_timings = {}
        trainer._last_saved_step = None
        trainer._ftpo_stopped = False
        trainer._domain_balancer = None
        trainer.distillation_scored_tokens_total = 0
        trainer.colocate_all = False
        trainer.resume_mode = ResumeMode.LATEST
        trainer.callback_handler = CallbackHandler(create_callbacks_from_config(config))
        trainer._control = TrainerControl()
        return trainer

    trainer = make_trainer()
    coverage = {"eval/all/num_attempted": 1, "eval/all/num_scored": 1}
    trainer.global_step = 1
    await trainer._save_intermediate_checkpoint(TrainerState(1, 0, 1, 1))
    output = tmp_path
    if resume != "same-trainer":
        await trainer._drain_checkpoint_upload()
        if resume == "imported":
            output = tmp_path / "resumed"
            config.trainer.ckpt_path = str(output)
            config.trainer.export_path = str(output / "exports")
            config.trainer.resume_path = str(tmp_path / "global_step_1")
        trainer = make_trainer()
        trainer.global_step, _ = trainer.load_checkpoints()
    callback = trainer.callback_handler.callbacks[0]
    await callback.on_evaluate_async(
        TrainerState(trainer.global_step, 0, 1, 1),
        TrainerControl(),
        trainer=trainer,
        metrics={**coverage, "score": 1.0},
    )

    selected = json.loads((output / "best_checkpoint.json").read_text())
    assert (selected["step"], selected["accuracy"]) == (1, 1.0)
    model = Path(selected["model_uri"])
    assert model.is_relative_to(output)
    assert (model / "rank_0.pt").read_bytes() == b"policy"
    assert json.loads((output / "exports/best_checkpoint.json").read_text()) == selected


@pytest.mark.asyncio
@pytest.mark.parametrize("fail", [False, True])
async def test_next_admission_and_sync_wait_for_evaluation_publish_and_select_its_checkpoint(
    checkpoint_trainer,
    tmp_path,
    fail,
):
    trainer = checkpoint_trainer
    trainer.cfg.trainer.rollout_buffer.eval_drain = "priority"
    trainer._training_metrics_enabled = False
    trainer._policy_version_step = trainer._inference_policy_step = 2
    trainer._speculator_capture_active = False
    trainer._sealed_speculator_capture_uri = None
    trainer.eval_dataset = object()
    trainer.eval_trajectory_sink = None
    trainer.tracker = SimpleNamespace(log=lambda *args, **kwargs: None)
    started = asyncio.Event()
    release = asyncio.Event()
    events = []
    buffer = RolloutBuffer(RolloutBufferConfig(1, 2, 1, BatchPolicy.FULL_BATCH, None, None))
    await buffer.publish(2)
    leases = [await buffer.acquire_lease() for _ in range(2)]
    for lease in leases:
        await buffer.commit(
            lease.lease_id,
            {},
            RolloutVerdict(
                lease.lease_id, (), GroupSelectionResult.KEEP,
                GroupRewards((0.0, 1.0), (0.0, 1.0), True), GeneratedWork(2, 2, 20),
            ),
            PayloadReference(lease.lease_id),
        )
    consumed = await buffer.admit(1)
    assert buffer.payload_refs(2, [group.index for group in consumed.admitted]) == [leases[0].lease_id]

    async def noop(*args, **kwargs):
        pass

    async def stop():
        events.append("session-stopped")

    async def evaluate(**kwargs):
        assert kwargs["global_step"] == 2
        started.set()
        await release.wait()
        if fail:
            raise RuntimeError("evaluation failed")
        return {"eval/all/num_attempted": 40, "eval/all/num_scored": 40, "eval/all/avg_verifier_score": 0.5}

    async def publish(step):
        await buffer.publish(step)
        events.append(("publish", step))

    async def pause():
        events.append("pause-generation")

    async def sync():
        events.append("sync-weights")

    async def resume(**kwargs):
        events.append(("resume-generation", kwargs["policy_step"]))

    trainer.context.pause_and_drain = noop
    trainer.context.publish = publish
    trainer.context.config = buffer.config
    trainer._begin_speculator_capture = noop
    trainer.eval_trajectory_runner = SimpleNamespace(
        set_trajectory_sink=lambda sink: None,
        start_eval_session=noop,
        stop_eval_session=stop,
    )
    trainer.eval = evaluate
    trainer.inference_engine_client = SimpleNamespace(pause_generation=pause, resume_generation=resume)
    trainer.sync_policy_weights_to_inference_engines = sync
    trainer.callback_handler = CallbackHandler(
        create_callbacks_from_config(
            OmegaConf.create(
                {
                    "trainer": {
                        "callbacks": [
                            {"type": "checkpoint", "save_steps": 2},
                            {"type": "evaluation", "eval_steps": 2},
                            {
                                "type": "best_checkpoint",
                                "initial_model_uri": "base",
                                "expected_tasks": 40,
                                "minimum_scored_tasks": 40,
                            },
                        ]
                    },
                }
            )
        )
    )
    await trainer._run_step_end_callbacks(TrainerState(2, 0, 20, 20))
    await started.wait()
    # The real buffer has consumed step 2; admission must wait for eval's deferred publish.
    trainer.global_step = trainer._policy_version_step = 3
    await trainer._publish(3)

    async def admit_next_batch():
        async with trainer._admission_window(StepWallTime(trainer.cfg.trainer.step_phase_budgets)):
            admission = await buffer.admit(1)
            events.append(("admit", 3))
            return buffer.payload_refs(3, [group.index for group in admission.admitted])

    admitting = asyncio.create_task(admit_next_batch())
    syncing = asyncio.create_task(trainer._sync_policy_for_rollouts(reason="training_step"))
    try:
        await asyncio.sleep(0)  # Let both tasks reach the evaluation fence without a wall-clock delay.
        assert events == []
        assert not admitting.done()
        assert not syncing.done()
    finally:
        release.set()
        results = await asyncio.gather(admitting, syncing, return_exceptions=True)
    if fail:
        assert all(isinstance(result, ExceptionGroup) for result in results)
        assert events == ["session-stopped"]
        return
    assert results == [[leases[1].lease_id], None]
    assert events.index(("publish", 3)) < events.index(("admit", 3))
    assert [event for event in events if event != ("admit", 3)] == [
        "session-stopped", ("publish", 3), "pause-generation", "sync-weights", ("resume-generation", 4),
    ]
    selected = json.loads((tmp_path / "best_checkpoint.json").read_text())
    assert selected["step"] == trainer._last_evaluated_step == 2
    assert not (tmp_path / "global_step_3").exists()


@pytest.mark.asyncio
async def test_checkpoint_persists_first_optimizer_exposure(checkpoint_trainer, tmp_path):
    trainer = checkpoint_trainer
    trainer.cfg.trainer.report_prompt_exposure = True
    trainer._trained_prompt_steps = {json.dumps(["fixture", "already-trained"]): 1}
    await trainer.save_checkpoints()
    await trainer._drain_checkpoint_upload()
    state = torch.load(tmp_path / "global_step_2" / TRAINER_STATE_FILENAME, weights_only=False)
    assert state["global_step"] == 2
    assert state["trained_prompt_steps"] == trainer._trained_prompt_steps
