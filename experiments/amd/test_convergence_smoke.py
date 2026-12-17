# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import math

import pytest

from experiments.amd.convergence_smoke import (
    ConvergenceFailure,
    ConvergenceGate,
    MetricRecorder,
    RecordingTracker,
    assert_convergence,
)


def test_convergence_gate_passes_healthy_training_curve():
    losses = [(step, 11.8 - 0.06 * step) for step in range(110)]
    z_losses = [(step, 30.0 + 0.5 * step) for step in range(110)]
    gate = ConvergenceGate(min_steps=110, max_min_loss=6.5, max_final_loss=6.5, max_router_z_loss=500.0)

    summary = assert_convergence(losses, z_losses, gate)

    assert summary.steps_logged == 110
    assert summary.min_loss_step == 109
    assert summary.min_loss == pytest.approx(11.8 - 0.06 * 109)
    assert summary.max_router_z_loss == pytest.approx(30.0 + 0.5 * 109)


def test_convergence_gate_rejects_stalled_plateau_and_zloss_runaway():
    # Reject a run whose loss stalls on a high plateau while router z-loss grows past the ceiling.
    losses = [(step, 11.8 if step < 10 else 8.2) for step in range(110)]
    z_losses = [(step, 30.0 if step < 40 else 2500.0) for step in range(110)]
    gate = ConvergenceGate(min_steps=110, max_min_loss=6.5, max_router_z_loss=500.0)

    with pytest.raises(ConvergenceFailure) as exc_info:
        assert_convergence(losses, z_losses, gate)

    message = str(exc_info.value)
    assert "max_min_loss" in message
    assert "max_router_z_loss" in message


def test_convergence_gate_rejects_non_finite_and_rebounding_loss():
    rebound_losses = [(step, 5.5 if step < 60 else 8.4) for step in range(100)]
    gate = ConvergenceGate(min_steps=100, max_min_loss=6.5, max_final_loss=6.5, final_window=10)
    with pytest.raises(ConvergenceFailure, match="max_final_loss"):
        assert_convergence(rebound_losses, [], gate)

    nan_losses = [(0, 11.0), (1, math.nan), (2, 5.0)]
    with pytest.raises(ConvergenceFailure, match="non-finite"):
        assert_convergence(nan_losses, [], ConvergenceGate(min_steps=2, max_min_loss=6.5))


def test_convergence_gate_rejects_truncated_run():
    losses = [(step, 4.0) for step in range(5)]
    with pytest.raises(ConvergenceFailure, match="logged only 5"):
        assert_convergence(losses, [], ConvergenceGate(min_steps=10, max_min_loss=6.5))


def test_recording_tracker_feeds_convergence_gate():
    recorder = MetricRecorder()
    tracker = RecordingTracker(recorder)
    tracker.log({"train/loss": 10.0, "train/router/router_z_loss": 31.0}, step=0)
    tracker.log({"train/loss": 5.8, "train/router/router_z_loss": 42.0}, step=1)
    tracker.log({"train/loss": 99.0}, step=None)

    summary = assert_convergence(
        recorder.losses,
        recorder.router_z_losses,
        ConvergenceGate(min_steps=2, max_min_loss=6.5, max_router_z_loss=100.0),
    )
    assert summary.steps_logged == 2
    assert summary.min_loss == pytest.approx(5.8)
    assert summary.max_router_z_loss == pytest.approx(42.0)


def test_convergence_gate_counts_each_step_once():
    # The trainer's forced final callback logs the last step twice; that must not cover for a missing step.
    losses = [(step, 5.0) for step in range(109)] + [(108, 6.0)]
    with pytest.raises(ConvergenceFailure, match="logged only 109"):
        assert_convergence(losses, [], ConvergenceGate(min_steps=110, max_min_loss=6.5))

    summary = assert_convergence(losses, [], ConvergenceGate(min_steps=109, max_min_loss=6.5, final_window=2))
    assert summary.final_window_loss == pytest.approx(5.5)


def test_convergence_gate_rejects_missing_router_z_loss():
    losses = [(step, 5.0) for step in range(10)]
    with pytest.raises(ConvergenceFailure, match="no train/router/router_z_loss"):
        assert_convergence(losses, [], ConvergenceGate(min_steps=10, max_min_loss=6.5, max_router_z_loss=500.0))
