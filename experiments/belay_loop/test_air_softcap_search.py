# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""WN-only checks for joint AIR angular-step and Adam-LR search."""

import dataclasses

import jax
import numpy as np
import pytest

from experiments.belay_loop import air_paths
from experiments.belay_loop import speedrun_arm as sa
from experiments.grug.fast_track.test_radial_muonh import _optimizer

pytestmark = pytest.mark.timeout(1800)


@pytest.mark.parametrize("steps", [3030, 10767])
def test_tuned_paths_and_realized_head(steps):
    control = sa.elr_knob_paths({}, steps)
    ctrl = np.asarray(control["angle"])
    warm = control["warmup_steps"]
    for divisor in [4.0, 8.0, 16.0]:
        for cumulative in [0.75, 1.0, 1.25]:
            table = sa.air_table("air", steps, divisor, cumulative)
            path = np.asarray(table["entry"]["matrix"])
            np.testing.assert_array_equal(path[:warm], ctrl[:warm])
            assert path[-1] == ctrl[-1]
            assert abs(path.sum() / ctrl.sum() - cumulative) < 1e-12
            big_k = steps - warm - 1
            k = np.arange(big_k + 1)
            q = 1 / np.sqrt(1 + k / (big_k / divisor))
            f = (q - q[-1]) / (1 - q[-1])
            expected = ctrl[-1] + (path[warm] - ctrl[-1]) * f
            np.testing.assert_allclose(path[warm:], expected, atol=1e-12, rtol=0)
            settings = dict(
                radial_muonh="softcap", radial_muonh_cap=2.0, radial_r0_mult=2.8284271247461903,
                warmup=sa.RECIPE_WARMUP, min_lr_ratio=sa.RECIPE_FLOOR,
                muonh_decay_power=sa.RECIPE_DECAY_POWER, head_anneal_power=2.0,
                matrix_anneal_power=2.0, matrix_anneal_continuous=True,
                matrix_anneal_start=sa.tld_start(steps),
            )
            base = _optimizer(**settings)
            tuned = dataclasses.replace(base, elr_table=table["path"], elr_table_seq=table["seq"])
            times = np.arange(steps)
            base_sched, tuned_sched = base.annealed_schedules(steps), tuned.annealed_schedules(steps)
            evaluate = lambda fn: np.asarray(jax.jit(fn)(times))
            np.testing.assert_array_equal(evaluate(base_sched["head_lr"]), evaluate(tuned_sched["head_lr"]))
            np.testing.assert_array_equal(evaluate(base.muonh_schedule(steps)), evaluate(tuned.muonh_schedule(steps)))
            actual = evaluate(tuned_sched["angle_lr"])
            original = evaluate(base_sched["angle_lr"])
            np.testing.assert_array_equal(actual[:warm], original[:warm])
            assert actual[-1] == original[-1]
            assert abs(float(actual.sum() / original.sum()) - cumulative) < 1e-6


@pytest.mark.parametrize("setting,steps", [("d512", 10767), ("speedrun", 3030)])
def test_carrier_and_adam_only_schedule(setting, steps):
    variant = f"softcap-tld-hlw-{setting}"
    _, extra = sa.ladder_label(variant, 1, 0.2, 0.05, steps, r0_mult=2.8284271247461903)
    base, _ = sa.build_config(variant, 440, steps, "source-check", "/tmp/air-softcap-check", "d512", extra)
    assert base.optimizer.radial_muonh == "softcap"
    assert base.optimizer.radial_muonh_cap == 2.0
    assert base.optimizer.radial_r0_mult == 2.8284271247461903
    assert base.model.logit_mult == sa._hlw_law.training_c(setting)
    assert base.trainer.trainer.num_train_steps == steps
    assert base.trainer.trainer.train_batch_size == 128
    times = np.arange(steps)
    for mult in [0.5, 1.0, 2.0]:
        changed, _ = sa.adam_lr_mult_extras(extra, mult)
        candidate, _ = sa.build_config(variant, 440, steps, "source-check", "/tmp/air-softcap-check", "d512", changed)
        assert dataclasses.replace(candidate.optimizer, adam_lr_mult=base.optimizer.adam_lr_mult) == base.optimizer
        for key in ["angle_lr", "head_lr"]:
            np.testing.assert_array_equal(
                np.asarray(jax.jit(candidate.optimizer.annealed_schedules(steps)[key])(times)),
                np.asarray(jax.jit(base.optimizer.annealed_schedules(steps)[key])(times)),
            )


def test_paper_center_unchanged():
    control = sa.elr_knob_paths({}, 10767)
    original, info = air_paths.air_path(control["angle"], control["warmup_steps"])
    explicit, _ = air_paths.air_path(control["angle"], control["warmup_steps"], 8.0, 1.0)
    np.testing.assert_array_equal(original, explicit)
    assert 1.5 < info["air_p_over_peak"] < 1.8
