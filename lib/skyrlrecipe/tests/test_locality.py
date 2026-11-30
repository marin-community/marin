# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest
from skyrlrecipe.locality import RoleTopologyMode, plan_locality_groups, plan_nvlink_roles


@pytest.mark.parametrize(
    "requirements,hosts,roles",
    [
        ((32, 64), (8, 16), (0, 1)),
        ((64, 64, 64), (16, 16, 16), (0, 1, 2)),
        ((4, 6, 6, 6), (6,), (0, 0, 0, 0)),
        ((4, 18, 18, 18, 18, 18, 18, 18), (15, 14, 5), (0, 0, 0, 0, 1, 1, 1, 2)),
    ],
)
def test_local_models_request_whole_hosts_per_domain(requirements, hosts, roles):
    plan = plan_locality_groups(requirements, gpus_per_node=4, max_nodes_per_domain=16)
    assert plan.group_sizes == hosts
    assert plan.role_groups == roles
    assert [plan.group_for_rank(rank) for rank in range(plan.num_nodes)] == [
        index for index, count in enumerate(hosts) for _ in range(count)
    ]


def test_sliced_policy_keeps_all_rollout_engines_local_and_disjoint():
    plan = plan_nvlink_roles(
        policy_gpus=96,
        num_inference_engines=5,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        data_parallel_size=16,
        expert_parallel_size=16,
        inference_backend="vllm",
        colocate_all=False,
        colocate_policy_ref=True,
        gpus_per_node=4,
        max_nodes_per_domain=16,
        mode=RoleTopologyMode.NVLINK_DOMAIN_SLICED,
    )
    assert plan.num_nodes == 44
    policy = set(plan.nodes_for_role(0))
    assert len(policy) == 24
    assert [sum(plan.group_for_rank(rank) == group for rank in policy) for group in (0, 1)] == [12, 12]
    used = set(policy)
    for role in range(1, 6):
        nodes = set(plan.nodes_for_role(role))
        assert len(nodes) == 4
        assert len({plan.group_for_rank(rank) for rank in nodes}) == 1
        assert nodes.isdisjoint(used)
        used.update(nodes)
    assert used == set(range(44))
