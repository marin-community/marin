# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import httpx
from marin.inference.worker import KvCacheGate


def _metrics(usage: float) -> str:
    return f'vllm:kv_cache_usage_perc{{model_name="teacher"}} {usage}\n'


def clock_at(now: list[float]):
    return lambda: now[0]


def make_gate(probe, now: list[float]) -> KvCacheGate:
    return KvCacheGate(probe, interval=5.0, clock=clock_at(now))


def test_a_worker_below_the_gate_pulls_work() -> None:
    assert make_gate(lambda: _metrics(0.4), [0.0]).admits()


def test_a_worker_at_the_gate_stops_pulling_until_its_cache_drains() -> None:
    now = [0.0]
    usage = [0.96]
    gate = make_gate(lambda: _metrics(usage[0]), now)

    assert not gate.admits()
    now[0] += 6
    usage[0] = 0.9
    assert not gate.admits()  # between resume and gate: hold, with hysteresis
    now[0] += 6
    usage[0] = 0.8
    assert gate.admits()


def test_the_probe_is_reused_within_its_interval() -> None:
    now = [0.0]
    probes: list[float] = []

    def probe() -> str:
        probes.append(now[0])
        return _metrics(0.1)

    gate = make_gate(probe, now)
    gate.admits()
    now[0] += 1
    gate.admits()

    assert len(probes) == 1


def test_a_failed_probe_never_starves_the_worker() -> None:
    def probe() -> str:
        raise httpx.ConnectError("engine metrics unavailable")

    assert make_gate(probe, [0.0]).admits()


def test_metrics_without_the_gauge_leave_the_worker_eligible() -> None:
    assert make_gate(lambda: "vllm:num_requests_running 3\n", [0.0]).admits()


def test_the_kv_gauge_is_read_per_engine_in_a_data_parallel_worker() -> None:
    now = [0.0]

    def probe() -> str:
        return 'vllm:kv_cache_usage_perc{engine="0"} 0.2\nvllm:kv_cache_usage_perc{engine="1"} 0.97\n'

    gate = make_gate(probe, now)

    assert not gate.admits()
