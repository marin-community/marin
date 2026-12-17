"""The rollout phase tree must attribute judge time without double-counting it."""

from typing import Any

import pytest

import skyrl_train.timing_observability as timing_observability
from skyrl_train.rollout_observability import observe_rollout_call, rollout_phase


class FakeClock:
    """Advances one second per call so span arithmetic is exact."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        self.now += 1.0
        return self.now


@pytest.fixture
def phase_rows(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, float, str | None]]:
    rows: list[tuple[str, float, str | None]] = []

    def record(duration: float, attributes: dict[str, Any]) -> None:
        rows.append((attributes["phase"], duration, attributes.get("parent")))

    monkeypatch.setattr(timing_observability.phase_duration, "record", record)
    return rows


def test_judge_time_is_a_direct_child_excluded_from_the_residual(phase_rows: list[tuple[str, float, str | None]]):
    """The judge span opens after finalize closes, so parenting it under finalize would count its time twice."""
    clock = FakeClock()
    with observe_rollout_call(step=1, mode="train", enabled=True, clock=clock):
        with rollout_phase("finalize"):
            pass
        with rollout_phase("judge"):
            pass

    durations = {phase: duration for phase, duration, _ in phase_rows}
    parents = {phase: parent for phase, _, parent in phase_rows}
    assert parents["rollout_judge"] == "rollout_call"
    assert parents["rollout_finalize"] == "rollout_call"
    total = durations["rollout_call"]
    children = durations["rollout_finalize"] + durations["rollout_judge"]
    assert durations["rollout_call_residual"] == total - children
