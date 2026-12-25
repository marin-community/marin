# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Route a rollout client across every live registration of one serving alias.

One teacher endpoint name is usually served by several independent Iris roots: a replica per root, each
registering the same ``/serve/teacher-*`` name. Picking ``instances[0]`` pins every runner to the first
registration, so siblings sit idle while it queues. This module resolves an alias to the least-outstanding
live replica instead:

- list every registration of the exact name,
- read each replica's vLLM gauges (``num_requests_running`` + ``num_requests_waiting``),
- put registrations that stopped answering on a cooldown,
- pick the minimum, with a small penalty for replicas this process has already chosen since the last
  sample so a burst of concurrent requests spreads instead of herding onto one replica,
- fall back to the registration whose cooldown expires soonest when every replica is cooling down.

A registration that answers ``/metrics`` is healthy even when the response holds no vLLM gauges: the
brokered endpoint's proxy is such a registration, and it balances across its own workers.

The load sample is cached for ``refresh_seconds`` per process, so a client that resolves once per request
does not scrape the fleet on every request. ``openai_base_url`` is the drop-in replacement for the
rollout clients' ``resolve_endpoint``.
"""

import logging
import re
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import httpx
from iris.client.client import iris_ctx

logger = logging.getLogger(__name__)

# A load sample is reused for this long; long enough to keep scrapes off the request path, short enough
# that a replica that just drained is noticed.
DEFAULT_REFRESH_SECONDS = 5.0
# One replica's /metrics must answer within this budget or it is treated as unhealthy.
DEFAULT_PROBE_TIMEOUT_SECONDS = 3.0
# An unresponsive registration is skipped this long; a dead pod's lease can take minutes to lapse.
DEFAULT_FAILURE_COOLDOWN_SECONDS = 60.0
# Added to a replica's load per choice this process made since the last sample, so concurrent requests
# from one client spread over the replicas that looked equally idle at sample time.
LOCAL_PICK_PENALTY = 0.5
ENDPOINT_POLL_SECONDS = 5.0
RUNNING_METRIC = "vllm:num_requests_running"
WAITING_METRIC = "vllm:num_requests_waiting"
_METRIC_VALUE = r"([\d.eE+\-]+)"
_API_SUFFIX = "/v1"
PROBE_WORKERS = 8


@dataclass(frozen=True)
class ReplicaLoad:
    """One registration's address and its outstanding-request count."""

    address: str
    running: float
    waiting: float

    @property
    def outstanding(self) -> float:
        return self.running + self.waiting


class EndpointUnavailable(TimeoutError):
    """No registration of an alias answered within the caller's budget."""


def _sum_metric(metrics: str, name: str) -> float | None:
    """Sum one vLLM gauge over every label set, or return None when it is absent."""
    pattern = re.escape(name) + r"(?:\{[^}]*\})?\s+" + _METRIC_VALUE
    values = re.findall(rf"^{pattern}\s*$", metrics, re.M)
    return sum(map(float, values)) if values else None


def _normalized(address: str) -> str:
    address = address.strip().rstrip("/")
    return address if "://" in address else f"http://{address}"


class EndpointRouter:
    """Least-outstanding selection across one alias's live registrations."""

    def __init__(
        self,
        name: str,
        *,
        instances: Callable[[str], Sequence[object]] | None = None,
        metrics: Callable[[str], str] | None = None,
        refresh_seconds: float = DEFAULT_REFRESH_SECONDS,
        probe_timeout_seconds: float = DEFAULT_PROBE_TIMEOUT_SECONDS,
        failure_cooldown_seconds: float = DEFAULT_FAILURE_COOLDOWN_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name = name
        self._instances = instances or _registered_instances
        self._metrics = metrics or _fetch_metrics(probe_timeout_seconds)
        self._refresh_seconds = refresh_seconds
        self._failure_cooldown_seconds = failure_cooldown_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._loads: tuple[ReplicaLoad, ...] = ()
        self._sampled_at = float("-inf")
        self._cooldown_until: dict[str, float] = {}
        self._picks: dict[str, int] = {}

    def _registered(self) -> list[str]:
        addresses = {_normalized(instance.address) for instance in self._instances(self.name)}
        return sorted(address for address in addresses if address)

    def _probe(self, address: str) -> ReplicaLoad | None:
        """Return the replica's load, or None when the replica did not answer."""
        try:
            metrics = self._metrics(address)
        except (httpx.HTTPError, OSError, ValueError) as error:
            logger.warning("Endpoint %s replica %s did not answer its metrics probe: %s", self.name, address, error)
            return None
        running = _sum_metric(metrics, RUNNING_METRIC)
        waiting = _sum_metric(metrics, WAITING_METRIC)
        if running is None and waiting is None:
            # A brokered endpoint's proxy answers /metrics without vLLM gauges; it is healthy and its
            # own broker balances the workers behind it.
            return ReplicaLoad(address, 0.0, 0.0)
        return ReplicaLoad(address, running or 0.0, waiting or 0.0)

    def _refresh(self, addresses: list[str], now: float) -> tuple[ReplicaLoad, ...]:
        probing = [address for address in addresses if self._cooldown_until.get(address, float("-inf")) <= now]
        with ThreadPoolExecutor(max_workers=min(PROBE_WORKERS, max(len(probing), 1))) as workers:
            probed = list(zip(probing, workers.map(self._probe, probing), strict=True))
        loads: list[ReplicaLoad] = []
        for address, load in probed:
            if load is None:
                self._cooldown_until[address] = now + self._failure_cooldown_seconds
                continue
            self._cooldown_until.pop(address, None)
            loads.append(load)
        self._loads = tuple(loads)
        self._sampled_at = now
        self._picks = {load.address: 0 for load in loads}
        return self._loads

    def _choose(self, addresses: list[str], now: float) -> str:
        if not addresses:
            raise EndpointUnavailable(f"Endpoint {self.name} has no live registration")
        if now - self._sampled_at >= self._refresh_seconds:
            self._refresh(addresses, now)
        candidates = [load for load in self._loads if load.address in addresses]
        if not candidates:
            # Every registration is in cooldown: prefer the one whose cooldown ends first so a fleet that
            # is briefly unreadable still routes somewhere instead of stalling every client.
            address = min(addresses, key=lambda candidate: (self._cooldown_until.get(candidate, 0.0), candidate))
            logger.warning(
                "Endpoint %s has no readable replica; routing to %s while probes are cooling down",
                self.name,
                address,
            )
            return address
        chosen = min(
            candidates,
            key=lambda load: (load.outstanding + LOCAL_PICK_PENALTY * self._picks[load.address], load.address),
        )
        self._picks[chosen.address] += 1
        return chosen.address

    def base_url(self, *, wait_seconds: float = 300.0) -> str:
        """The OpenAI base URL of the least-outstanding live replica, waiting for one to register."""
        deadline = self._clock() + wait_seconds
        while True:
            with self._lock:
                addresses = self._registered()
                if addresses:
                    return self._choose(addresses, self._clock()) + _API_SUFFIX
            if self._clock() >= deadline:
                raise EndpointUnavailable(f"Endpoint {self.name} did not register within {wait_seconds:.0f} seconds")
            time.sleep(ENDPOINT_POLL_SECONDS)

    def loads(self) -> tuple[ReplicaLoad, ...]:
        """The current sample, refreshing it if stale. Used by callers that report fleet state."""
        with self._lock:
            addresses = self._registered()
            if self._clock() - self._sampled_at >= self._refresh_seconds:
                self._refresh(addresses, self._clock())
            return self._loads


def _registered_instances(name: str) -> Sequence[object]:
    return iris_ctx().client.list_endpoint_instances(name)


def _fetch_metrics(timeout_seconds: float) -> Callable[[str], str]:
    def fetch(address: str) -> str:
        response = httpx.get(f"{address}/metrics", timeout=timeout_seconds)
        response.raise_for_status()
        return response.text

    return fetch


_ROUTERS: dict[str, EndpointRouter] = {}
_ROUTERS_LOCK = threading.Lock()


def router_for(name: str) -> EndpointRouter:
    """The process-wide router for one alias, so its load sample and cooldowns are shared."""
    with _ROUTERS_LOCK:
        router = _ROUTERS.get(name)
        if router is None:
            router = EndpointRouter(name)
            _ROUTERS[name] = router
        return router


def openai_base_url(name: str, *, wait_seconds: float = 300.0) -> str:
    """Resolve an alias to the OpenAI base URL of its least-outstanding live replica."""
    return router_for(name).base_url(wait_seconds=wait_seconds)
