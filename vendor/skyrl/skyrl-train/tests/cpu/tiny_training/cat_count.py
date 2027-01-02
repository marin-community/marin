"""CatCount configuration for the production trainer's CPU harness."""

import json
import os
from functools import partial
from pathlib import Path

from examples.cat_count.cpu_canary import HELD_OUT_N, PROMPT, TRAIN_N
from omegaconf import DictConfig, OmegaConf
from rolloutengine.harness.core import HarnessContext
from rolloutengine.models import ModelTurn, Transition
from taskcompendium.grading_result import GradeResult, Outcome
from taskcompendium.models import TaskSpec
from skyrl_gym.task_records import StepReward
from skyrl_train.config.utils import get_default_config
from skyrl_train.utils.algorithm_registry import AdvantageEstimatorRegistry

from skyrl_train.config.rollout_validation import EntrypointOperation
from tests.cpu.tiny_training.experiment import TinyGenerateExp, run_tiny_training, run_with_exp
from tests.cpu.tiny_training.rows import exact_task, write_rows as write_rows_file

FAST_STEPS = 10
LEARNING_STEPS = 40
"""Steps the learning canary runs. Counting is graded 0/1, so the pass rate needs more
samples than the mechanics tests before a group mixes successes and failures."""
LEARNING_MARGIN = 0.15
"""Required rise in the mean eval score (train and held-out), in units of pass rate."""
RUN_TIMEOUT_SECONDS = 600


def flipped_grpo(**kwargs):
    advantages, returns = AdvantageEstimatorRegistry.get("grpo")(**kwargs)
    return -advantages, -returns


def write_rows(path: Path, ns: list[int], source: str, repeats: int = 1) -> Path:
    rows = []
    for index in range(repeats):
        for n in ns:
            rows.append(exact_task(PROMPT.format(N=n), " ".join(["cat"] * n), row_id=f"{source}-{index}-{n}", source=source))
    return write_rows_file(path, rows)


def cat_count_config(
    root: Path,
    model: Path,
    *,
    steps: int = FAST_STEPS,
    staleness: int = 0,
    resume: bool = False,
    eval_interval: int | None = None,
    seed: int = 0,
    learning: bool = False,
) -> DictConfig:
    """Run counting with the real rollout pool, objective, evaluation and checkpoint callbacks."""
    return OmegaConf.merge(
        get_default_config(),
        {
            "data": {
                "train_data": [str(write_rows(root / "data/train.jsonl", TRAIN_N, "train", 50))],
                "val_data": [
                    str(write_rows(root / "data/eval_train.jsonl", TRAIN_N, "train")),
                    str(write_rows(root / "data/eval_heldout.jsonl", HELD_OUT_N, "heldout")),
                ],
            },
            "trainer": {
                "seed": seed,
                "debug_mode": "off",
                "placement": {"colocate_all": False, "policy_num_gpus_per_node": 1},
                "policy": {"model": {"path": str(model)}, "optimizer_config": {"lr": 1e-4, "weight_decay": 0.0}},
                "algorithm": {
                    "use_kl_loss": False,
                    "policy_loss_type": "behavior_clip" if staleness else "regular",
                    "off_policy_correction": "none" if staleness else "tis",
                    "group_admission": {"stall_timeout": 120},
                },
                "rollout_buffer": {"max_staleness_steps": staleness, "max_in_flight": 8, "object_store_root": None},
                "train_batch_size": 8,
                "policy_mini_batch_size": 8,
                "update_epochs_per_batch": 2,
                "micro_train_batch_size_per_gpu": 8,
                "micro_forward_batch_size_per_gpu": 8,
                "use_sample_packing": False,
                "max_prompt_length": 64,
                "max_steps": steps,
                "eval_before_train": True,
                "eval_interval": min(steps, 10) if eval_interval is None else eval_interval,
                "ckpt_interval": steps,
                "hf_save_interval": -1,
                "resume_mode": "latest" if resume else "none",
                "ckpt_path": str(root / "ckpts"),
                "export_path": str(root / "exports"),
                "logger": "records",
                "training_metrics": True,
                "policy_train_spans": True,
                "rollout_spans": True,
            },
            "generator": {
                "num_inference_engines": 1,
                "inference_engine_tensor_parallel_size": 1,
                "n_samples_per_prompt": 4,
                "max_turns": 1,
                "inference_stats_interval": 0,
                "enable_http_endpoint": False,
                "sampling_params": {"max_generate_length": 64, "logprobs": 0},
                "eval_sampling_params": {"temperature": 0.0, "max_generate_length": 64},
                **({"eval_n_samples_per_prompt": 4} if learning else {}),
            },
            "trajectory_runner": {
                "rollout_workers": {"num_workers": 2, "cpus_per_worker": 1, "start_interval_seconds": 0}
            },
        },
    )


def run_cat_count(cfg: DictConfig, worker_env: dict[str, str]) -> None:
    """Run one counting experiment in a process with its telemetry environment."""
    os.environ.update(worker_env)
    AdvantageEstimatorRegistry.register(
        "cat_count_flipped_grpo", flipped_grpo, group_contract=AdvantageEstimatorRegistry.group_contract("grpo")
    )
    run_tiny_training(cfg)


class BoundedGradeEpisode:
    """Report a verifier score outside the unit interval with its declared bounds."""

    def __init__(self, task: TaskSpec):
        self.task = task

    async def prepare(self):
        from taskcompendium.submission import conversation_messages
        from rolloutengine.models import Prompt

        return Prompt(tuple(conversation_messages(self.task.context.events)), {})

    async def advance(self, _turn: ModelTurn) -> Transition:
        grade = GradeResult(Outcome.GRADED, 3.0, passed=False, score_min=1.0, score_max=5.0)
        return Transition(done=True, data=StepReward(grade=grade))

    async def close(self) -> None:
        pass


def bounded_episode(context: HarnessContext) -> BoundedGradeEpisode:
    return BoundedGradeEpisode(context.task)


def run_cat_count_generate(cfg: DictConfig, worker_env: dict[str, str]) -> None:
    os.environ.update(worker_env)
    run_with_exp(
        cfg,
        partial(TinyGenerateExp, sessions={"cat_count": bounded_episode}),
        operation=EntrypointOperation.GENERATE,
    )
