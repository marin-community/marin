# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Host LOCAL task machines on an Iris CPU task, serving them through Actor RPC.

This is the entrypoint of a task that ``IrisLocalMachineFactory`` spawns on demand. It prepares
the configured regional images, advertises its actual placement and capacity under the actor name
the factory generated, and closes every machine it owns on termination.
"""

import os
import platform
import signal
import threading

from iris.actor.server import ActorServer
from iris.client.client import iris_ctx
from iris.cluster.client.job_info import get_job_info
from rigging.filesystem.s3_compat import configure_coreweave_s3

from shellbox.backends.iris.local_images import LocalMachineSettings, local_machine_factory
from shellbox.backends.iris.machine_service import MachineService, MachineServiceContract
from shellbox.backends.local.machine import local_process_capabilities
from shellbox.machine import Backend, CommandSemantics

SERVICE_PORT = "machines"


def serve_iris_local_machines(
    settings: LocalMachineSettings, actor_local_name: str, slots: int, cpus: int, memory_mb: int
) -> None:
    """Prepare exact regional images, register readiness, and close machines on termination."""
    info = get_job_info()
    if info is None or info.worker_region is None:
        raise ValueError("LOCAL task machines require an attested Iris worker region")
    if platform.machine() != "x86_64":
        raise ValueError("LOCAL task machines require an x86 CPU worker for the original image")
    if settings.region is None:
        raise ValueError("LOCAL task machines require a run region")
    if not settings.image_mirrors:
        raise ValueError("LOCAL task machines require explicit prepared regional images")
    configure_coreweave_s3()
    factory = local_machine_factory(settings)
    contract = MachineServiceContract(
        backend=Backend.LOCAL,
        semantics=CommandSemantics.LINUX_PROCESS,
        capabilities=local_process_capabilities(factory.cgroup_parent),
        images=tuple(mirror.image for mirror in settings.image_mirrors),
        cpus=cpus,
        memory_mb=memory_mb,
        region=info.worker_region,
        architecture=platform.machine(),
        host_network_namespace=os.readlink("/proc/self/ns/net"),
    )
    context = iris_ctx()
    actor_name = f"{context.namespace}/{actor_local_name}"
    host = MachineService(factory, contract, slots=slots)
    server = ActorServer(host="0.0.0.0", port=context.get_port(SERVICE_PORT))
    server.register(actor_name, host)
    stopped = threading.Event()
    previous = {signum: signal.signal(signum, lambda *_: stopped.set()) for signum in (signal.SIGTERM, signal.SIGINT)}
    try:
        port = server.serve_background()
        address = f"http://{info.advertise_host}:{port}"
        with context.registry.registered(actor_name, address):
            stopped.wait()
    finally:
        try:
            server.stop()
        finally:
            try:
                host.close()
            finally:
                for signum, handler in previous.items():
                    signal.signal(signum, handler)
