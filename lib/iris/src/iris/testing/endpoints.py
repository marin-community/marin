# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""In-memory endpoint registry and resolver for tests of code that runs in Iris tasks."""

import itertools
import threading

from iris.actor.resolver import ResolvedEndpoint, ResolveResult


class InMemoryEndpointNamespace:
    """Endpoints of every job under one Iris root job.

    Iris prefixes endpoint names with the root job, so sibling jobs register and
    resolve names in one space. One instance stands in for the registry and the
    resolver of every task under that root, from any thread.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._ids = itertools.count(1)
        self._endpoints: dict[str, tuple[str, str]] = {}

    def register(self, name: str, address: str) -> str:
        with self._lock:
            endpoint_id = f"endpoint-{next(self._ids)}"
            self._endpoints[endpoint_id] = (name, address)
        return endpoint_id

    def unregister(self, endpoint_id: str) -> None:
        with self._lock:
            self._endpoints.pop(endpoint_id, None)

    def resolve(self, name: str) -> ResolveResult:
        with self._lock:
            endpoints = [
                ResolvedEndpoint(url=address, actor_id=endpoint_id)
                for endpoint_id, (registered_name, address) in self._endpoints.items()
                if registered_name == name
            ]
        return ResolveResult(name=name, endpoints=endpoints)
