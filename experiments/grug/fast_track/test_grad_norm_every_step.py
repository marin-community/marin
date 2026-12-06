"""LOOP_GRAD_NORM_EVERY_STEP: the global grad norm is logged on every step, the full watch only on watch steps.

No training: only the pure selection helper is exercised.
"""

from experiments.grug.fast_track.train import (
    GRAD_NORM_TOTAL_KEY,
    grad_norm_every_step_enabled,
    logged_watch_stats,
)

STATS = {GRAD_NORM_TOTAL_KEY: 0.25, "grad/norm/token_embed": 0.1, "params/norm/total": 900.0}


def test_watch_step_logs_everything():
    assert logged_watch_stats(STATS, True, False) is STATS
    assert logged_watch_stats(STATS, True, True) is STATS


def test_off_step_without_flag_logs_nothing():
    assert logged_watch_stats(STATS, False, False) is None


def test_off_step_with_flag_logs_only_grad_norm_total():
    assert logged_watch_stats(STATS, False, True) == {GRAD_NORM_TOTAL_KEY: 0.25}


def test_no_inline_watch_or_no_grad_target():
    assert logged_watch_stats(None, True, True) is None
    assert logged_watch_stats({"params/norm/total": 1.0}, False, True) is None


def test_env_flag(monkeypatch):
    monkeypatch.delenv("LOOP_GRAD_NORM_EVERY_STEP", raising=False)
    assert not grad_norm_every_step_enabled()
    monkeypatch.setenv("LOOP_GRAD_NORM_EVERY_STEP", "1")
    assert grad_norm_every_step_enabled()
    monkeypatch.setenv("LOOP_GRAD_NORM_EVERY_STEP", "0")
    assert not grad_norm_every_step_enabled()
