# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Check physical locality before model startup."""

import json
import sys
import uuid
from types import SimpleNamespace

import pynvml
import pytest
from skyrlrecipe.locality import LocalityPlan
from omegaconf import OmegaConf

from cloud.iris import task_runtime
from cloud.iris.launch_config import derive_launch_topology, load_launch_config
from cloud.iris.tests.launch_config_fixtures import raw_launch_config
from cloud.iris.role_topology import (
    FABRIC_LABEL,
    HOST_LABEL,
    LOCALITY_GROUP_LABEL,
    FabricSample,
    RoleTopology,
    node_physical_labels,
)

CLUSTER_UUID = uuid.UUID("12345678-1234-5678-1234-567812345678")


def fabric_info(**overrides):
    """Four GPUs on one healthy NVLink fabric, with every GPU carrying the same overrides."""
    fields = {
        "cluster_uuid": CLUSTER_UUID,
        "clique_id": 1,
        "state": pynvml.NVML_GPU_FABRIC_STATE_COMPLETED,
        "status": pynvml.NVML_SUCCESS,
    }
    fields.update(overrides)
    return tuple(FabricSample(**fields) for _ in range(4))


def role_nodes(topology):
    return [
        {
            "Alive": True,
            "Labels": {
                **topology.node_labels(rank),
                **node_physical_labels(rank=rank, gpus_per_node=4, host=f"host-{rank}", fabric_info=fabric_info()),
            },
        }
        for rank in range(topology.num_nodes)
    ]


@pytest.fixture
def audit(tmp_path, monkeypatch):
    def run(topology, nodes):
        monkeypatch.setitem(
            sys.modules,
            "ray",
            SimpleNamespace(
                init=lambda **kwargs: None,
                shutdown=lambda: None,
                nodes=lambda: nodes,
            ),
        )
        task_runtime.verify_role_placement("fixture", topology, tmp_path)
        return json.loads((tmp_path / "role-topology.json").read_text())

    return run


def test_healthy_single_node_writes_a_verified_report(audit):
    topology = RoleTopology(("policy",), LocalityPlan((1,), ((0,),), ((0,),)))
    report = audit(topology, role_nodes(topology))
    assert len(report["nodes"]) == 1
    assert report["nodes"][0]["fabric"] == f"{CLUSTER_UUID}.1"


def test_healthy_multi_node_groups_may_share_a_fabric(audit):
    topology = RoleTopology(("policy", "inference_0"), LocalityPlan((2, 1), ((0,), (1,)), ((0, 1), (2,))))
    report = audit(topology, role_nodes(topology))
    assert len(report["nodes"]) == 3
    assert len({row["host"] for row in report["nodes"]}) == 3
    assert {row["fabric"] for row in report["nodes"]} == {f"{CLUSTER_UUID}.1"}


def test_a_split_group_fabric_is_rejected(audit, tmp_path):
    topology = RoleTopology(("policy",), LocalityPlan((2,), ((0,),), ((0, 1),)))
    nodes = role_nodes(topology)
    nodes[1]["Labels"][FABRIC_LABEL] = f"{CLUSTER_UUID}.2"
    with pytest.raises(ValueError):
        audit(topology, nodes)
    assert not (tmp_path / "role-topology.json").exists()


def test_duplicate_hosts_do_not_fail_the_fabric_audit(audit, tmp_path):
    topology = RoleTopology(("policy",), LocalityPlan((2,), ((0,),), ((0, 1),)))
    nodes = role_nodes(topology)
    nodes[1]["Labels"][HOST_LABEL] = nodes[0]["Labels"][HOST_LABEL]
    report = audit(topology, nodes)
    assert [row["host"] for row in report["nodes"]] == ["host-0", "host-0"]


@pytest.mark.parametrize(
    "overrides",
    [{"state": pynvml.NVML_GPU_FABRIC_STATE_IN_PROGRESS}, {"status": pynvml.NVML_ERROR_UNINITIALIZED}],
    ids=["in-progress-fabric", "failed-fabric-attach"],
)
def test_unhealthy_node_fabric_is_rejected(overrides):
    with pytest.raises(ValueError):
        node_physical_labels(rank=0, gpus_per_node=4, host="host-0", fabric_info=fabric_info(**overrides))


def test_wrong_gpu_count_is_rejected():
    with pytest.raises(ValueError):
        node_physical_labels(rank=0, gpus_per_node=4, host="host-0", fabric_info=fabric_info()[:3])


def test_multi_rack_learner_keeps_ep8_replicas_on_disjoint_local_hosts(tmp_path, audit):
    raw = raw_launch_config()
    raw["iris"]["role_topology"] = "nvlink.domain"
    raw["iris"]["allocation"].update(num_nodes=48, gpus_per_node=4, gpu_variant="GB200")
    raw["skyrl"]["trainer"]["placement"].update(
        colocate_all=False, policy_num_nodes=24, policy_num_gpus_per_node=4,
    )
    raw["skyrl"]["generator"].update(
        num_inference_engines=12, inference_engine_data_parallel_size=8, inference_engine_expert_parallel_size=8,
    )
    path = tmp_path / "launch.json"
    path.write_text(json.dumps(raw))
    config = load_launch_config(path)
    topology = derive_launch_topology(OmegaConf.to_container(config, resolve=True)).role_topology
    assert topology is not None
    assert topology.locality.group_sizes == (16, 16, 16)
    nodes = role_nodes(topology)
    for node in nodes:
        node["Labels"][FABRIC_LABEL] = f"{CLUSTER_UUID}.{node['Labels'][LOCALITY_GROUP_LABEL]}"
    report = audit(topology, nodes)
    assert len(report["nodes"]) == 48

    def selected(role):
        selector = topology.selector(role)
        return [node for node in nodes if selector.items() <= node["Labels"].items()]

    policy = selected("policy")
    assert len(policy) * 4 == 96
    assert len({node["Labels"][FABRIC_LABEL] for node in policy}) == 2
    occupied = {node["Labels"][HOST_LABEL] for node in policy}
    for index in range(12):
        replica = selected(f"inference_{index}")
        hosts = {node["Labels"][HOST_LABEL] for node in replica}
        assert len(hosts) * 4 == 8
        assert len({node["Labels"][FABRIC_LABEL] for node in replica}) == 1
        assert occupied.isdisjoint(hosts)
        occupied.update(hosts)
    assert len(occupied) == 48

    nodes[-1]["Labels"][FABRIC_LABEL] = f"{CLUSTER_UUID}.broken"
    with pytest.raises(ValueError, match="one physical NVLink domain"):
        audit(topology, nodes)
