# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import asyncio
from contextlib import asynccontextmanager
from skyrlrecipe.sampling import EvalSamplingParams

from experiments.post_training.structure_closure.learning_curve import learning_curve_callback
from skyrl_train.callbacks.base import CallbackHandler, TrainerControl, TrainerState
from skyrl_train.callbacks.builtin import EvaluationCallback
from skyrl_train.callbacks.builtin import create_callbacks_from_config
from skyrl_train.config.utils import get_default_config
from skyrl_train.evaluation_profiles import resolve_evaluation_profiles
from skyrl_train.trainer import RayPPOTrainer
from skyrl_train.utils import Timer


class RecordingTracker:
    def log(self, metrics, *, step, commit):
        pass


class RecordingTrainer(RayPPOTrainer):
    def __init__(self, callback):
        self.callback_handler = CallbackHandler([callback])
        self._control = TrainerControl()
        self.global_step = 0
        self.evaluation_wall_time = 0.0
        self.tracker = RecordingTracker()
        self.calls = []

    @asynccontextmanager
    async def _evaluation_session(self):
        yield object()

    async def eval(self, *, val_set_name=None, profile=None, evaluation_pool=None):
        self.calls.append((self.global_step, val_set_name, profile))
        return {"eval/all/avg_score": 0.5}

    def _log_metrics_stdout(self, metrics, *, step, kind):
        pass


def _state(step):
    return TrainerState(global_step=step, epoch=0, total_steps=100, num_steps_per_epoch=100, is_last_step=step == 100)


async def _run_steps(trainer, callback):
    for step in range(1, 101):
        trainer.global_step = step
        state = _state(step)
        control = callback.on_step_end(state, TrainerControl())
        if control.should_evaluate:
            await trainer._evaluate_and_log(state, Timer("evaluation"), commit=False)


def test_nonuniform_monitor_and_full_panels_run_without_duplicate_primary_generation():
    declared = learning_curve_callback(
        ("monitor.parquet",), ("full.parquet",), sampling=EvalSamplingParams(seed=42, max_generate_length=1024)
    )
    config = get_default_config()
    config.trainer.callbacks = [declared.to_skyrl()]
    [callback] = create_callbacks_from_config(config, evaluation_profiles=resolve_evaluation_profiles(config))
    trainer = RecordingTrainer(callback)
    asyncio.run(_run_steps(trainer, callback))
    assert {step for step, _, _ in trainer.calls} == {20, 40, 50, 60, 80, 100}
    for step in (20, 40, 60, 80):
        assert {name for actual_step, name, _ in trainer.calls if actual_step == step} == {
            None, "monitor_seed43", "monitor_seed44"
        }
    for step in (50, 100):
        assert {name for actual_step, name, _ in trainer.calls if actual_step == step} == {
            "full_seed42", "full_seed43", "full_seed44"
        }
    assert len(trainer.calls) == 18
    assert callback.on_train_end(_state(100), TrainerControl()).should_evaluate


def test_periodic_evaluation_keeps_its_primary_dataset():
    callback = EvaluationCallback(eval_steps=20)
    trainer = RecordingTrainer(callback)
    asyncio.run(_run_steps(trainer, callback))
    assert [(step, name) for step, name, _ in trainer.calls] == [(step, None) for step in (20, 40, 60, 80, 100)]
