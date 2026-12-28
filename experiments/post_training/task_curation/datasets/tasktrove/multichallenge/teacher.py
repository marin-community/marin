# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Round-robin access to the live registrations of the #155 DeepSeek teacher endpoint.

The endpoint name is registered by more than one teaching server, and they are not equally loaded:
the ``autobalance``-owned registration answers in a few seconds while the older one can take a minute.
This pool orders the registrations by owner, uses the least-loaded owner group, and rotates requests
within it. Concurrency stays low because the pool only spreads the requests the caller already allows.
"""

import threading
import time
from dataclasses import dataclass, field

from iris.client.client import iris_ctx
from openai import OpenAI

from experiments.post_training.task_curation.datasets.tasktrove.multichallenge.qc import QC_ENDPOINT


@dataclass
class TeacherPool:
    """OpenAI clients for the preferred registration group of an endpoint, picked in rotation."""

    endpoint: str = QC_ENDPOINT
    preferred: str = "autobalance"
    timeout: float = 240.0
    _clients: list[OpenAI] = field(default_factory=list)
    _index: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def resolve(self) -> list[str]:
        """The preferred group's OpenAI base URLs, waiting until a registration appears."""
        client = iris_ctx().client
        if client is None:
            raise RuntimeError("Iris client unavailable inside the task")
        deadline = time.monotonic() + 900.0
        while time.monotonic() < deadline:
            instances = list(client.list_endpoint_instances(self.endpoint))
            if instances:

                def rank(instance) -> tuple[int, str]:
                    return (0 if self.preferred in instance.task_id else 1, instance.address)

                best = min(rank(instance) for instance in instances)
                addresses = set()
                for instance in instances:
                    if rank(instance)[0] != best[0]:
                        continue
                    address = instance.address.strip().rstrip("/")
                    addresses.add(address if "://" in address else f"http://{address}")
                return [address if address.endswith("/v1") else f"{address}/v1" for address in sorted(addresses)]
            time.sleep(10)
        raise TimeoutError(f"{self.endpoint} has no registered instance")

    def clients(self) -> list[OpenAI]:
        if not self._clients:
            self._clients = [
                OpenAI(base_url=base, api_key="none", timeout=self.timeout, max_retries=1) for base in self.resolve()
            ]
            print(f"[teacher] {self.endpoint} replicas={[str(client.base_url) for client in self._clients]}", flush=True)
        return self._clients

    def pick(self) -> OpenAI:
        clients = self.clients()
        with self._lock:
            self._index += 1
            return clients[self._index % len(clients)]

    @property
    def bases(self) -> list[str]:
        return [str(client.base_url) for client in self.clients()]
