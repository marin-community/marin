# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import httpx
import pytest
from marin.inference.routing import EndpointRouter, EndpointUnavailable


@dataclass(frozen=True)
class Registration:
    address: str


def _metrics(running: float, waiting: float) -> str:
    return (
        "# HELP vllm:num_requests_running Running requests\n"
        f'vllm:num_requests_running{{model_name="teacher"}} {running}\n'
        f'vllm:num_requests_waiting{{model_name="teacher"}} {waiting}\n'
    )


class Fleet:
    """Registered addresses plus per-address metrics, with a caller-controlled failure set."""

    def __init__(self, loads: dict[str, tuple[float, float]], *, brokered: set[str] | None = None) -> None:
        self.loads = loads
        self.brokered = brokered or set()
        self.failing: set[str] = set()
        self.probes: list[str] = []

    def instances(self, name: str) -> list[Registration]:
        assert name == "/serve/teacher"
        return [Registration(address) for address in self.loads]

    def metrics(self, address: str) -> str:
        self.probes.append(address)
        if address in {f"http://{candidate}" for candidate in self.failing}:
            raise httpx.ConnectError("connection refused")
        if address in {f"http://{candidate}" for candidate in self.brokered}:
            return "# HELP marin_broker_queued_requests queued\nmarin_broker_queued_requests 0\n"
        running, waiting = self.loads[address.removeprefix("http://")]
        return _metrics(running, waiting)


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def make_router(fleet: Fleet, clock: Clock, **kwargs) -> EndpointRouter:
    return EndpointRouter(
        "/serve/teacher",
        instances=fleet.instances,
        metrics=fleet.metrics,
        clock=clock,
        refresh_seconds=kwargs.pop("refresh_seconds", 0.0),
        failure_cooldown_seconds=kwargs.pop("failure_cooldown_seconds", 60.0),
    )


def test_routes_to_the_replica_with_the_fewest_outstanding_requests() -> None:
    fleet = Fleet({"a:1": (1, 0), "b:2": (7, 3), "c:3": (0, 12)})
    router = make_router(fleet, Clock())

    assert router.base_url(wait_seconds=0) == "http://a:1/v1"


def test_prefers_a_replica_without_waiting_requests() -> None:
    fleet = Fleet({"queued:1": (1, 2), "drained:2": (5, 0)})
    clock = Clock()
    router = make_router(fleet, clock)

    assert router.base_url(wait_seconds=0) == "http://drained:2/v1"

    fleet.loads["drained:2"] = (5, 1)
    clock.now += 5
    assert router.base_url(wait_seconds=0) == "http://queued:1/v1"


def test_a_burst_spreads_across_equally_idle_replicas() -> None:
    fleet = Fleet({"a:1": (0, 0), "b:2": (0, 0)})
    router = make_router(fleet, Clock(), refresh_seconds=60.0)

    picks = [router.base_url(wait_seconds=0) for _ in range(4)]

    assert sorted(picks) == ["http://a:1/v1", "http://a:1/v1", "http://b:2/v1", "http://b:2/v1"]


def test_an_unresponsive_registration_is_skipped_and_then_retried_after_its_cooldown() -> None:
    fleet = Fleet({"dead:1": (0, 0), "live:2": (9, 0)})
    fleet.failing.add("dead:1")
    clock = Clock()
    router = make_router(fleet, clock)

    assert router.base_url(wait_seconds=0) == "http://live:2/v1"

    fleet.failing.clear()
    clock.now += 30
    assert router.base_url(wait_seconds=0) == "http://live:2/v1"

    clock.now += 31
    assert router.base_url(wait_seconds=0) == "http://dead:1/v1"


def test_a_model_connection_failure_cools_down_a_replica_with_healthy_metrics() -> None:
    fleet = Fleet({"proxy:1": (0, 0), "live:2": (9, 0)}, brokered={"proxy:1"})
    clock = Clock()
    router = make_router(fleet, clock)

    failed_base = router.base_url(wait_seconds=0)
    assert failed_base == "http://proxy:1/v1"
    router.record_connection_failure(failed_base)

    assert router.base_url(wait_seconds=0) == "http://live:2/v1"
    clock.now += 61
    assert router.base_url(wait_seconds=0) == "http://proxy:1/v1"


def test_a_proxy_without_vllm_gauges_is_a_healthy_registration() -> None:
    fleet = Fleet({"proxy:1": (0, 0), "busy:2": (10, 0)}, brokered={"proxy:1"})
    router = make_router(fleet, Clock())

    assert router.base_url(wait_seconds=0) == "http://proxy:1/v1"


def test_a_fleet_that_is_entirely_in_cooldown_still_routes_somewhere() -> None:
    fleet = Fleet({"a:1": (0, 0), "b:2": (0, 0)})
    fleet.failing.update(fleet.loads)
    router = make_router(fleet, Clock())

    assert router.base_url(wait_seconds=0) == "http://a:1/v1"


def test_the_load_sample_is_reused_within_its_refresh_window() -> None:
    fleet = Fleet({"a:1": (5, 0), "b:2": (0, 0)})
    router = make_router(fleet, Clock(), refresh_seconds=5.0)

    assert router.base_url(wait_seconds=0) == "http://b:2/v1"
    probes = len(fleet.probes)
    assert router.base_url(wait_seconds=0) == "http://b:2/v1"
    assert len(fleet.probes) == probes


def test_a_reset_forces_a_new_sample() -> None:
    fleet = Fleet({"a:1": (5, 0), "b:2": (0, 0)})
    router = make_router(fleet, Clock(), refresh_seconds=60.0)

    assert router.base_url(wait_seconds=0) == "http://b:2/v1"
    fleet.loads["a:1"] = (0, 0)
    fleet.loads["b:2"] = (9, 0)
    assert router.base_url(wait_seconds=0) == "http://b:2/v1"

    router.reset()

    assert router.base_url(wait_seconds=0) == "http://a:1/v1"


def test_an_unregistered_alias_raises_after_its_budget() -> None:
    fleet = Fleet({})
    router = make_router(fleet, Clock())

    with pytest.raises(EndpointUnavailable):
        router.base_url(wait_seconds=0)


def test_gauges_are_summed_over_data_parallel_label_sets() -> None:
    fleet = Fleet({"dp:1": (0, 0), "single:2": (4, 0)})

    def metrics(address: str) -> str:
        if address == "http://dp:1":
            return (
                'vllm:num_requests_running{model_name="teacher",data_parallel_rank="0"} 2\n'
                'vllm:num_requests_running{model_name="teacher",data_parallel_rank="1"} 3\n'
            )
        return _metrics(4, 0)

    router = EndpointRouter(
        "/serve/teacher",
        instances=fleet.instances,
        metrics=metrics,
        refresh_seconds=0.0,
    )

    assert router.base_url(wait_seconds=0) == "http://single:2/v1"
