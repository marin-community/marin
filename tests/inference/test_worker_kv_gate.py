# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import httpx
import pytest
from marin.inference.worker import KvCacheGate


def _metrics(usage: float) -> str:
    return f'vllm:kv_cache_usage_perc{{model_name="teacher"}} {usage}\n'


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def make_gate(probe, clock: Clock) -> KvCacheGate:
    return KvCacheGate(probe, interval=5.0, clock=clock)


def test_a_worker_below_the_gate_pulls_work() -> None:
    assert make_gate(lambda: _metrics(0.4), Clock()).admits()


def test_a_worker_at_the_gate_stops_pulling_until_its_cache_drains() -> None:
    clock = Clock()
    usage = 0.96
    gate = make_gate(lambda: _metrics(usage), clock)

    assert not gate.admits()
    clock.now += 6
    usage = 0.9
    assert not gate.admits()  # between resume and gate: hold, with hysteresis
    clock.now += 6
    usage = 0.8
    assert gate.admits()


def test_the_probe_is_reused_within_its_interval() -> None:
    clock = Clock()
    probes = []

    def probe() -> str:
        probes.append(clock.now)
        return _metrics(0.1)

    gate = make_gate(probe, clock)
    gate.admits()
    clock.now += 1
    gate.admits()

    assert len(probes) == 1


def test_a_failed_probe_never_starves_the_worker() -> None:
    def probe() -> str:
        raise httpx.ConnectError("engine metrics unavailable")

    assert make_gate(probe, Clock()).admits()


def test_metrics_without_the_gauge_leave_the_worker_eligible() -> None:
    assert make_gate(lambda: "vllm:num_requests_running 3\n", Clock()).admits()


def test_a_bad_threshold_pair_is_rejected() -> None:
    with pytest.raises(ValueError):
        KvCacheGate(lambda: "", gate=0.8, resume=0.9)
