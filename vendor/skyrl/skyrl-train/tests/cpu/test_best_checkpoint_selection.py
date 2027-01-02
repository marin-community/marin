import asyncio
import json
from contextlib import nullcontext
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf
from marinskyrl.checkpoint_paths import BEST_CHECKPOINT_FILENAME, LATEST_CHECKPOINT_FILE

from skyrl_train.callbacks.base import CallbackHandler, TrainerCallback, TrainerControl, TrainerState
from skyrl_train.callbacks.builtin import create_callbacks_from_config
from skyrl_train.callbacks.types import CallbackErrorBehavior
from skyrl_train.checkpoint_listing import ROLLOUT_STATE_FILENAME
from skyrl_train.hf_export_schema import TRAINER_STATE_FILENAME
from skyrl_train.rollouts.context import TrainingContextState
from skyrl_train.rollouts.loader import PromptLoaderState
from skyrl_train.trainer import RayPPOTrainer
from skyrl_train.utils.trainer_utils import ResumeMode


def test_shared_s3_retention_only_runs_on_driver(monkeypatch):
    checkpoint_root = "s3://test-bucket/checkpoints"
    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer.cfg = OmegaConf.create({"trainer": {"ckpt_path": checkpoint_root, "max_ckpts_to_keep": 2}})
    monkeypatch.setattr("skyrl_train.trainer.protected_hf_export_steps", lambda _: {1})
    monkeypatch.setattr("skyrl_train.trainer.best_checkpoint_step", lambda _: None)

    def unexpected_worker_cleanup(*args, **kwargs):
        pytest.fail("Shared checkpoint retention started a policy-node worker")

    calls = []

    def cleanup(root, count, protected, *, latest_step):
        calls.append((root, count, protected, latest_step))

    monkeypatch.setattr("skyrl_train.trainer.run_on_each_node", unexpected_worker_cleanup)
    monkeypatch.setattr("skyrl_train.trainer.cleanup_old_checkpoints", cleanup)
    trainer._node_ids = ["policy-node"]
    trainer._cleanup_old_checkpoints(3)

    assert calls == [(checkpoint_root, 2, {1}, 3)]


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
    monkeypatch.setattr("skyrl_train.trainer.run_on_each_node", lambda *_args, **_kwargs: None)

    trainer._cleanup_old_checkpoints(6)

    assert {path.name for path in tmp_path.glob("global_step_*")} == {
        "global_step_1",
        "global_step_2",
        "global_step_4",
        "global_step_5",
        "global_step_6",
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

    async def save_checkpoints():
        saved_steps.append(current_step)
        (tmp_path / f"weights-{current_step}").write_text("checkpoint")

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
    monkeypatch.setattr("skyrl_train.trainer.ray.wait", lambda refs, **_: (refs, []))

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
@pytest.mark.parametrize("failure", [None, "shard_write", "inference_restore", "on_save"])
async def test_checkpoint_publication_waits_for_policy_write(tmp_path, monkeypatch, failure):
    marker = tmp_path / LATEST_CHECKPOINT_FILE
    marker.write_text("1")
    (tmp_path / "global_step_1").mkdir()
    unfinished = tmp_path / "global_step_3"
    unfinished.mkdir()
    loop = asyncio.get_running_loop()
    polled_pending_write = asyncio.Event()
    write_done = Event()
    saved_steps = []

    class PolicyStorage:
        def backload_to_gpu(self, **_kwargs):
            pass

        def async_run_ray_method(self, _dispatch, method, **kwargs):
            if method == "save_checkpoint":
                self.path = Path(kwargs["ckpt_dir"]) / "rank_0.pt"
                return [None]
            if method == "checkpoint_write_done":
                done = write_done.is_set()
                if not done:
                    loop.call_soon_threadsafe(polled_pending_write.set)
                return [done]
            assert method == "finish_checkpoint"
            assert write_done.is_set()
            if failure == "shard_write":
                raise OSError("checkpoint upload failed")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_bytes(b"policy")
            return [None]

    class RecordSave(TrainerCallback):
        error_behavior = CallbackErrorBehavior.RAISE

        def on_save(self, state, control, **kwargs):
            saved_steps.append((state.global_step, marker.read_text()))
            if failure == "on_save":
                raise OSError("callback failed")

    async def rollout_state():
        return TrainingContextState(PromptLoaderState({}, []), [], None)

    async def sleep():
        pass

    async def restore_inference(*, reason):
        raise OSError("inference restore failed")

    monkeypatch.setattr("skyrl_train.trainer.ray.get", lambda refs: refs)
    monkeypatch.setattr("skyrl_train.trainer.ray.wait", lambda refs, **_: (refs, []))
    monkeypatch.setattr("skyrl_train.trainer.run_on_each_node", lambda *_args, **_kwargs: None)
    trainer = RayPPOTrainer.__new__(RayPPOTrainer)
    trainer._node_ids = ["worker"]
    trainer.cfg = OmegaConf.create({"trainer": {"ckpt_path": str(tmp_path), "max_ckpts_to_keep": 1}})
    trainer.global_step = 2
    trainer.policy_model = PolicyStorage()
    trainer.context = SimpleNamespace(state_dict=rollout_state)
    trainer.tokenizer = None
    trainer.all_metrics = {}
    trainer.all_timings = {}
    trainer._last_saved_step = 1
    trainer._checkpoint_save_failures = 0.0
    trainer._ftpo_stopped = False
    trainer._domain_balancer = None
    trainer.distillation_scored_tokens_total = 0
    trainer.colocate_all = failure == "inference_restore"
    if trainer.colocate_all:
        trainer.inference_engine_client = SimpleNamespace(sleep=sleep)
        monkeypatch.setattr(trainer, "_sync_policy_for_rollouts", restore_inference)
    trainer.callback_handler = CallbackHandler([RecordSave()])
    trainer._control = TrainerControl()

    state = TrainerState(2, 0, 2, 2)
    try:
        if trainer.colocate_all:
            with pytest.raises(OSError):
                await trainer._save_intermediate_checkpoint(state)
        else:
            await trainer._save_intermediate_checkpoint(state)
        await asyncio.wait_for(polled_pending_write.wait(), timeout=10)
        assert marker.read_text() == "1"
        assert saved_steps == []
    finally:
        write_done.set()
        expected_error = pytest.raises(OSError) if failure == "on_save" else nullcontext()
        with expected_error:
            published = await trainer._drain_checkpoint_upload()

    checkpoint = tmp_path / "global_step_2"
    if failure == "shard_write":
        assert published is False
        assert marker.read_text() == "1"
        assert saved_steps == []
        assert not (checkpoint / TRAINER_STATE_FILENAME).exists()
        assert trainer.all_metrics["trainer/checkpoint_save_failures"] == 1.0
    else:
        if failure != "on_save":
            assert published is True
        assert "trainer/checkpoint_save_failures" not in trainer.all_metrics
        assert marker.read_text() == "2"
        assert saved_steps == [(2, "2")]
        assert (checkpoint / TRAINER_STATE_FILENAME).is_file()
        assert (checkpoint / ROLLOUT_STATE_FILENAME).is_file()
        assert not (tmp_path / "global_step_1").exists()
        assert unfinished.is_dir()
