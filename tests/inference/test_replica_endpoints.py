# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses

import pytest
from marin.inference.replica_endpoints import (
    ReplicaEndpointPlan,
    RoundRobinEndpoints,
    decode_slots,
    recommended_workers,
    replica_service_configs,
)


def test_decode_slots_and_worker_oversubscription():
    assert decode_slots(replicas=12, max_num_seqs=16) == 192
    assert recommended_workers(replicas=12, max_num_seqs=16, oversubscription=5.0) == 960
    assert recommended_workers(replicas=1, max_num_seqs=16, oversubscription=1.0) == 16
    with pytest.raises(ValueError):
        decode_slots(replicas=0, max_num_seqs=16)
    with pytest.raises(ValueError):
        recommended_workers(replicas=1, max_num_seqs=16, oversubscription=0)


def test_replica_endpoint_plan_names_each_replica():
    plan = ReplicaEndpointPlan("/serve/model", replicas=3)
    assert plan.endpoint_names == ("/serve/model-r0", "/serve/model-r1", "/serve/model-r2")
    with pytest.raises(IndexError):
        plan.endpoint_name(3)
    with pytest.raises(ValueError):
        ReplicaEndpointPlan("serve/model", replicas=1)


def test_round_robin_endpoints_distribute_workers_evenly():
    pool = RoundRobinEndpoints(("http://a/v1", "http://b/v1", "http://c/v1"))
    assert pool.url_for(0) == "http://a/v1"
    assert pool.url_for(1) == "http://b/v1"
    assert pool.url_for(3) == "http://a/v1"
    assert pool.urls_for(5) == ("http://a/v1", "http://b/v1", "http://c/v1", "http://a/v1", "http://b/v1")
    with pytest.raises(ValueError):
        RoundRobinEndpoints(())
    with pytest.raises(ValueError):
        RoundRobinEndpoints(("a",))
    with pytest.raises(ValueError):
        pool.url_for(-1)


@dataclasses.dataclass(frozen=True)
class _FakeService:
    endpoint_name: str
    instances: int
    broker: str | None = None


def test_replica_service_configs_split_instances_and_endpoints():
    service = _FakeService(endpoint_name="/serve/model", instances=3, broker="shared")
    children = replica_service_configs(service, 3)
    assert [child.endpoint_name for child in children] == [
        "/serve/model-r0",
        "/serve/model-r1",
        "/serve/model-r2",
    ]
    assert all(child.instances == 1 for child in children)
    assert all(child.broker == "shared" for child in children)
