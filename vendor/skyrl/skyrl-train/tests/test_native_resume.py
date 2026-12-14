"""Recovery through the trainer loader and the existing CPU checkpoint strategy."""

import pickle
from pathlib import Path

import loguru
import pytest
import ray
import torch
import torch.distributed as dist

from marinskyrl.checkpoint_paths import GLOBAL_STEP_PREFIX, LATEST_CHECKPOINT_FILE
from skyrl_train.callbacks.builtin import DefaultCallbackHandler
from skyrl_train.config.utils import get_default_config
from skyrl_train.hf_export_schema import TRAINER_STATE_FILENAME
from skyrl_train.rollouts.context import TrainingContextState
from skyrl_train.rollouts.loader import PromptLoaderState, SeededPasses
from skyrl_train.trainer import RayPPOTrainer
from skyrl_train.utils.trainer_utils import ResumeMode
from tests.cpu.tiny_training.cpu_backend import CPUStrategy


class LocalPolicyGroup:
    """In-process policy RPC boundary backed by the real CPU save/load strategy."""

    def __init__(self, config):
        self.config = config
        self.strategy = CPUStrategy(max_grad_norm=1.0)
        self.model = torch.nn.Linear(1, 1, bias=False)
        self.model.weight.data.fill_(1.0)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1, momentum=0.9)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=1, gamma=0.9)

    def async_run_ray_method(self, _dispatch, _method, *, ckpt_dir, load_training_state):
        return self.strategy.load_checkpoint(
            self.model, ckpt_dir, self.optimizer, self.scheduler, load_training_state=load_training_state
        )

    def update(self):
        loss = self.model(torch.ones(1, 1)).square().sum()
        self.strategy.backward(loss, self.model, self.optimizer)
        self.strategy.optimizer_step(self.optimizer, self.model, self.scheduler)

    def save(self, root: Path, step: int, *, data_position: int = 1) -> Path:
        checkpoint = root / f"global_step_{step}"
        self.strategy.save_checkpoint(self.model, str(checkpoint / "policy"), 0, self.optimizer, self.scheduler)
        torch.save(
            {"config": self.config, "global_step": step, "distillation_scored_tokens_total": step * 17},
            checkpoint / TRAINER_STATE_FILENAME,
        )
        torch.save(
            TrainingContextState(PromptLoaderState({"epoch": 0, "position": data_position}, []), [], None),
            checkpoint / "data.pt",
        )
        (root / LATEST_CHECKPOINT_FILE).write_text(str(step))
        return checkpoint


@pytest.fixture
def trainer_factory(tmp_path, monkeypatch):
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'gloo'}", rank=0, world_size=1)
    # Keep the RPC boundary local; checkpoint serialization and restoration are real.
    monkeypatch.setattr(ray, "get", lambda result: result)

    def make(output: Path, seed: Path | None = None, mode: str = "latest", *, reset: bool = False, callbacks=None):
        trainer = RayPPOTrainer.__new__(RayPPOTrainer)
        trainer.cfg = get_default_config()
        trainer.cfg.trainer.ckpt_path = str(output)
        trainer.cfg.trainer.resume_path = str(seed) if seed else None
        trainer.cfg.trainer.ckpt_interval = 1 if callbacks is None else 0
        trainer.cfg.trainer.callbacks = callbacks
        trainer.callback_handler = DefaultCallbackHandler(trainer.cfg)
        trainer.total_training_steps = 100
        trainer.cfg.trainer.reset_global_step_on_resume = reset
        trainer.cfg.trainer.reset_distillation_token_count_on_resume = reset
        trainer.resume_mode = ResumeMode(mode)
        trainer.colocate_all = True
        trainer.policy_model = LocalPolicyGroup(trainer.cfg)
        trainer._domain_balancer = None
        trainer._restored_rollout_state = None
        trainer.distillation_scored_tokens_total = 0
        return trainer

    yield make
    dist.destroy_process_group()


def next_prompt_index(trainer) -> int:
    order = SeededPasses(2, seed=0, shuffle=False)
    if trainer._restored_rollout_state is not None:
        order.load_state_dict(trainer._restored_rollout_state.loader.order)
    return order.next_index()


@pytest.mark.parametrize("reset", [False, True])
def test_continuation_recovers_own_progress_and_next_update(tmp_path, trainer_factory, reset):
    original = trainer_factory(tmp_path / "seed")
    assert original.load_checkpoints() == (0, None)
    for _ in range(2):
        original.policy_model.update()
    # The starting run's cursor lies beyond the continuation's smaller dataset.
    seed = original.policy_model.save(tmp_path / "seed", 2, data_position=3)
    output = tmp_path / "continuation"

    continuation = trainer_factory(output, seed, reset=reset)
    assert continuation.load_checkpoints() == (0 if reset else 2, str(seed))
    assert continuation.distillation_scored_tokens_total == (0 if reset else 34)
    assert next_prompt_index(continuation) == 0
    for _ in range(3):
        original.policy_model.update()
        continuation.policy_model.update()
    own_step = 3 if reset else 5
    own = continuation.policy_model.save(output, own_step)

    recovered = trainer_factory(output, seed, reset=reset)
    assert recovered.load_checkpoints() == (own_step, str(own))
    assert recovered.distillation_scored_tokens_total == own_step * 17
    assert next_prompt_index(recovered) == 1
    original.policy_model.update()
    for policy in (continuation.policy_model, recovered.policy_model):
        policy.update()
        torch.testing.assert_close(policy.model.state_dict(), original.policy_model.model.state_dict(), rtol=0, atol=0)
        torch.testing.assert_close(
            policy.optimizer.state_dict(), original.policy_model.optimizer.state_dict(), rtol=0, atol=0
        )
        assert policy.scheduler.state_dict() == original.policy_model.scheduler.state_dict()


@pytest.mark.parametrize(
    ("mode", "seed_exists", "expected_step", "expected_path"),
    [
        ("latest", False, 5, "continuation/global_step_5"),
        ("from_path", True, 2, "seed/global_step_2"),
        ("none", True, 0, None),
    ],
)
def test_resume_modes_preserve_selection(tmp_path, trainer_factory, mode, seed_exists, expected_step, expected_path):
    output = tmp_path / "continuation"
    seed = tmp_path / "seed/global_step_2"
    writer = trainer_factory(tmp_path / "writer")
    if seed_exists:
        writer.policy_model.save(seed.parent, 2)
    writer.policy_model.save(output, 5)
    selected = trainer_factory(output, seed, mode)
    assert selected.load_checkpoints() == (expected_step, str(tmp_path / expected_path) if expected_path else None)


@pytest.mark.parametrize(
    ("path", "contents", "error"),
    [
        (LATEST_CHECKPOINT_FILE, b"not-a-step", ValueError),
        (LATEST_CHECKPOINT_FILE, b"99", FileNotFoundError),
        (LATEST_CHECKPOINT_FILE, b"1", ValueError),
        ("global_step_5/policy/rank_0.pt", b"corrupt", pickle.UnpicklingError),
    ],
)
def test_bad_own_checkpoint_never_falls_back_to_seed(tmp_path, trainer_factory, path, contents, error):
    writer = trainer_factory(tmp_path / "writer")
    seed = writer.policy_model.save(tmp_path / "seed", 2)
    output = tmp_path / "continuation"
    writer.policy_model.save(output, 5)
    (output / path).write_bytes(contents)

    with pytest.raises(error):
        trainer_factory(output, seed).load_checkpoints()


def _delayed_checkpoints():
    return [
        {"type": "checkpoint", "save_steps": 10},
        {"type": "checkpoint", "save_steps": 5, "save_after_fraction": 0.8},
    ]


def _best_checkpoints(eval_steps: int):
    return [
        {"type": "evaluation", "eval_steps": eval_steps},
        {"type": "best_checkpoint", "initial_model_uri": "base-model", "expected_tasks": 1, "minimum_scored_tasks": 1},
    ]


@pytest.mark.parametrize(
    ("callbacks", "step", "unmarked_steps"),
    [
        ([{"type": "checkpoint", "save_steps": 5}], 5, (10,)),
        ([{"type": "checkpoint"}], 10, (20,)),
        (_delayed_checkpoints(), 10, (20,)),
        (_delayed_checkpoints(), 80, (85,)),
        (_best_checkpoints(5), 5, (10,)),
        (_best_checkpoints(5), 5, (20,)),
        ([{"type": "checkpoint", "save_steps": 10}, *_best_checkpoints(1)], 5, (10, 11)),
    ],
    ids=["preset", "default", "before-save-gate", "after-save-gate", "best", "best-after-plateau", "failed-then-best"],
)
def test_latest_resumes_committed_step_after_unfinished_saves(tmp_path, trainer_factory, callbacks, step, unmarked_steps):
    writer = trainer_factory(tmp_path, callbacks=callbacks)
    writer.policy_model.update()
    committed = writer.policy_model.save(tmp_path, step)
    for unfinished in unmarked_steps:
        policy = tmp_path / f"{GLOBAL_STEP_PREFIX}{unfinished}/policy"
        policy.mkdir(parents=True)
        (policy / "shard.distcp").write_bytes(b"partial")

    retry = trainer_factory(tmp_path, callbacks=callbacks)
    assert retry.load_checkpoints() == (step, str(committed))
    assert next_prompt_index(retry) == 1
    torch.testing.assert_close(retry.policy_model.model.weight, writer.policy_model.model.weight)


def test_latest_rejects_a_save_beyond_the_active_period(tmp_path, trainer_factory):
    writer = trainer_factory(tmp_path, callbacks=_delayed_checkpoints())
    writer.policy_model.save(tmp_path, 80)
    (tmp_path / f"{GLOBAL_STEP_PREFIX}90/policy").mkdir(parents=True)
    with pytest.raises(ValueError):
        trainer_factory(tmp_path, callbacks=_delayed_checkpoints()).load_checkpoints()


def test_latest_reports_lost_progress_after_interrupted_first_save(tmp_path, trainer_factory):
    policy = tmp_path / f"{GLOBAL_STEP_PREFIX}5/policy"
    policy.mkdir(parents=True)
    (policy / "shard.distcp").write_bytes(b"partial")
    errors = []
    sink = loguru.logger.add(lambda message: errors.append(message.record["extra"]), level="ERROR")
    try:
        assert trainer_factory(tmp_path).load_checkpoints() == (0, None)
    finally:
        loguru.logger.remove(sink)
    assert any(
        error.get("checkpoint_dir") == policy.parent.name and error.get("marker") == str(tmp_path / LATEST_CHECKPOINT_FILE)
        for error in errors
    )


def test_missing_starting_checkpoint_is_an_error(tmp_path, trainer_factory):
    with pytest.raises(FileNotFoundError):
        trainer_factory(tmp_path / "continuation", tmp_path / "seed/global_step_2").load_checkpoints()
