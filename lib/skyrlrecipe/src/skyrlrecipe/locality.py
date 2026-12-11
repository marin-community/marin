# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Pack model GPU requirements into groups that each fit one topology domain."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum


class RoleTopologyMode(StrEnum):
    NVLINK_DOMAIN = "nvlink.domain"


@dataclass(frozen=True)
class LocalityPlan:
    group_sizes: tuple[int, ...]
    role_groups: tuple[tuple[int, ...], ...]
    role_ranks: tuple[tuple[int, ...], ...]

    @property
    def num_nodes(self) -> int:
        return sum(self.group_sizes)

    def group_for_rank(self, rank: int) -> int:
        if rank < 0:
            raise ValueError(f"Invalid task rank: {rank}")
        for index, size in enumerate(self.group_sizes):
            if rank < size:
                return index
            rank -= size
        raise ValueError("Task rank exceeds the locality allocation")


def plan_locality_groups(role_gpus: Sequence[int], *, gpus_per_node: int, max_nodes_per_domain: int) -> LocalityPlan:
    """Place roles in order, reusing space in the first domain that fits.

    Put the trainer first, followed by equally sized inference engines. Each
    domain rounds its GPU demand up to whole hosts independently.
    """
    capacity = gpus_per_node * max_nodes_per_domain
    occupied: list[int] = []
    role_groups = []
    role_slices = []
    for count in role_gpus:
        if not 0 < count <= capacity:
            raise ValueError(f"A local model group needs {count} GPUs; one domain holds {capacity}")
        group = next((index for index, used in enumerate(occupied) if used + count <= capacity), len(occupied))
        if group == len(occupied):
            occupied.append(0)
        start = occupied[group]
        occupied[group] += count
        role_groups.append((group,))
        role_slices.append((group, start // gpus_per_node, -(-(start + count) // gpus_per_node)))
    group_sizes = tuple(-(-count // gpus_per_node) for count in occupied)
    offsets = [sum(group_sizes[:index]) for index in range(len(group_sizes))]
    # Partial-host models share their domain's free GPUs through Ray placement.
    # Restricting them to overlapping host slices can strand free GPU capacity.
    if any(count % gpus_per_node for count in role_gpus):
        role_slices = [(group, 0, group_sizes[group]) for group, _, _ in role_slices]
    return LocalityPlan(
        group_sizes=group_sizes,
        role_groups=tuple(role_groups),
        role_ranks=tuple(
            tuple(range(offsets[group] + start, offsets[group] + end)) for group, start, end in role_slices
        ),
    )


def plan_nvlink_roles(
    *,
    policy_gpus: int,
    num_inference_engines: int,
    tensor_parallel_size: int,
    pipeline_parallel_size: int,
    data_parallel_size: int,
    expert_parallel_size: int,
    inference_backend: str,
    colocate_all: bool,
    colocate_policy_ref: bool,
    gpus_per_node: int,
    max_nodes_per_domain: int,
) -> LocalityPlan:
    """Keep inference replicas local while allowing the policy to span domains."""
    if colocate_all or not colocate_policy_ref:
        raise ValueError("NVLink role placement requires separate policy and inference GPUs with a shared reference")
    if num_inference_engines and (
        inference_backend != "vllm"
        or tensor_parallel_size != 1
        or pipeline_parallel_size != 1
        or expert_parallel_size != data_parallel_size
    ):
        raise ValueError("NVLink role placement requires vLLM TP1/PP1 EP=DP inference engines")
    capacity = gpus_per_node * max_nodes_per_domain
    policy_parts = [min(capacity, policy_gpus - start) for start in range(0, policy_gpus, capacity)]
    if not policy_parts:
        raise ValueError("The policy must request GPUs")
    if len(policy_parts) > 1 and num_inference_engines and data_parallel_size % gpus_per_node:
        raise ValueError("Distributed policy placement requires inference replicas that use whole hosts")
    plan = plan_locality_groups(
        policy_parts + [data_parallel_size] * num_inference_engines,
        gpus_per_node=gpus_per_node,
        max_nodes_per_domain=max_nodes_per_domain,
    )
    parts = len(policy_parts)
    return LocalityPlan(
        group_sizes=plan.group_sizes,
        role_groups=(tuple(group for groups in plan.role_groups[:parts] for group in groups), *plan.role_groups[parts:]),
        role_ranks=(tuple(rank for ranks in plan.role_ranks[:parts] for rank in ranks), *plan.role_ranks[parts:]),
    )
