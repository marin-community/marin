# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Ray endpoints allocated by Iris for each task on a shared host."""

from collections.abc import Iterable, Mapping
from enum import StrEnum

from rigging.port_lease import allocate_tcp_port

class RayPort(StrEnum):
    HEAD = "ray_head"
    DASHBOARD = "ray_dashboard"
    CLIENT = "ray_client"
    METRICS = "ray_metrics"
    RUNTIME_ENV_AGENT = "ray_runtime_env_agent"
    DASHBOARD_AGENT_GRPC = "ray_dashboard_agent_grpc"
    DASHBOARD_AGENT_LISTEN = "ray_dashboard_agent_listen"
    NODE_MANAGER = "ray_node_manager"
    OBJECT_MANAGER = "ray_object_manager"


RAY_WORKER_PORTS = tuple(port for port in RayPort if port not in (RayPort.HEAD, RayPort.DASHBOARD, RayPort.CLIENT))
# Ray 2.51 binds these listeners directly at port zero and reports their ports.
_RAY_BINDS_PORT_ZERO = (RayPort.DASHBOARD, RayPort.NODE_MANAGER, RayPort.OBJECT_MANAGER)


def resolve_ray_ports(assigned_ports: Mapping[str, int], names: Iterable[RayPort] = RayPort) -> dict[RayPort, int]:
    """Resolve Ray endpoints from Iris assignments, native binds, or process-lifetime leases."""
    ports = {port: assigned_ports.get(port, 0) for port in names}
    assigned = {port for port in ports.values() if port}
    for port, value in ports.items():
        if not value and port not in _RAY_BINDS_PORT_ZERO:
            ports[port] = allocate_tcp_port(excluded=assigned)
    return ports
