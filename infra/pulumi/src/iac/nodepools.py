# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Project Iris `scale_groups` onto CoreWeave NodePool specs.

Naming, labels, and rack-based derivation come from the shared
`iris.cluster.platforms.k8s.nodepool_manifests` builders, so IaC and any imperative
caller (e.g. the GPU gang smoke harness) render identically.
"""

from dataclasses import dataclass

from iris.cluster.config import IrisClusterConfig
from iris.cluster.platforms.k8s.nodepool_manifests import (
    CPU_TOPOLOGY_NODE_LABELS,
    compute_target_racks,
    nodepool_name,
    nodepool_node_labels,
)
from iris.cluster.types import AcceleratorType

from iac.config import CoreweaveProvisioning, NodeConfigurationUpdateStrategy


@dataclass(frozen=True)
class NodePoolSpec:
    """One CoreWeave NodePool projected from an Iris scale group.

    A rack-based (NVL72) pool sets `target_racks` and `autoscaling=False`; a node-based pool
    leaves `target_racks=None` and autoscales within `[min_nodes, max_nodes]`.
    """

    name: str
    instance_type: str
    min_nodes: int
    max_nodes: int
    node_labels: dict[str, str]
    autoscaling: bool = True
    target_racks: int | None = None
    node_configuration_update_strategy: NodeConfigurationUpdateStrategy | None = None


def derive_nodepools(config: IrisClusterConfig, provisioning: CoreweaveProvisioning) -> list[NodePoolSpec]:
    """Return one NodePoolSpec per scale group that defines a CoreWeave slice_template.

    An update strategy must name a scale group with a CoreWeave instance type.
    """
    label_prefix = config.platform.label_prefix
    cpu_scale_group = provisioning.kueue.cpu_scale_group
    update_strategies = dict(provisioning.node_configuration_update_strategies)
    specs: list[NodePoolSpec] = []
    for name, scale_group in config.scale_groups.items():
        template = scale_group.slice_template
        coreweave = template.coreweave if template is not None else None
        if coreweave is None or not coreweave.instance_type:
            continue
        num_vms = max(1, template.num_vms)
        min_nodes = scale_group.buffer_slices * num_vms
        max_nodes = scale_group.max_slices * num_vms
        target_racks = compute_target_racks(coreweave.instance_type, max_nodes, name)
        specs.append(
            NodePoolSpec(
                name=nodepool_name(label_prefix, name),
                instance_type=coreweave.instance_type,
                min_nodes=min_nodes,
                max_nodes=max_nodes,
                node_labels=nodepool_node_labels(
                    label_prefix,
                    name,
                    min_nodes=min_nodes,
                    topology_node_labels=(
                        CPU_TOPOLOGY_NODE_LABELS
                        if name != cpu_scale_group
                        and scale_group.resources is not None
                        and scale_group.resources.device_type == AcceleratorType.CPU
                        else ()
                    ),
                ),
                autoscaling=target_racks is None,
                target_racks=target_racks,
                node_configuration_update_strategy=update_strategies.pop(name, None),
            )
        )
    if update_strategies:
        raise ValueError(f"unknown CoreWeave scale groups in update strategies: {sorted(update_strategies)}")
    return specs
