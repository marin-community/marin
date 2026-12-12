# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Failed collective setup must reach the trainer even when remote cleanup fails."""

import asyncio
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from marinskyrl.inference_placement import InferenceReplicaPlacement, InferenceWorkerPlacement
from skyrl_train.weight_sync.expert_block import driver
from skyrl_train.weight_sync.expert_block.groups import Rendezvous
from skyrl_train.weight_sync.expert_block.schedule import ExpertEntry, TrainerRank


class LocalStore:
    def __init__(self, namespace, *, timeout_seconds):
        self.rendezvous = Rendezvous("127.0.0.1", 0, namespace, timeout_seconds)
        self.closed = False

    def close(self):
        self.closed = True


class PolicyPeer:
    def __init__(self, inventory):
        self.inventory = inventory

    def async_run_ray_method(self, _dispatch, _rpc, method, *args):
        async def reply():
            if method == "inventory":
                return self.inventory
            if method == "trainer_init":
                return {"participant": 0}
            assert method == "shutdown"

        return [reply()]


class ReceiverPeer:
    def __init__(self, inventory, placement, error, cleanup):
        self.inventory = inventory
        self.engines = [SimpleNamespace(worker_placements=[placement])]
        self.error = error
        self.cleanup = cleanup

    async def expert_block_rpc(self, method, *args):
        if method == "inventory":
            return [[self.inventory]]
        if method == "init_transfer_engine":
            if self.error is not None:
                raise self.error
            await asyncio.Event().wait()
        assert method == "shutdown"
        if self.cleanup == "error":
            raise RuntimeError("shutdown RPC failed")
        await asyncio.Event().wait()


@pytest.fixture
def sync_factory(monkeypatch):
    stores = []

    def create_store(*args, **kwargs):
        store = LocalStore(*args, **kwargs)
        stores.append(store)
        return store

    # Replace the TCP rendezvous boundary; inventory validation and scheduling stay real.
    monkeypatch.setattr(driver, "RendezvousStore", create_store)
    model = {"num_experts": 1, "num_hidden_layers": 1}
    policy_inventory = {
        "trainer": asdict(TrainerRank(0, 0, 0, 0)),
        "model": model,
        "experts": [
            asdict(ExpertEntry("layer0.fc1.expert0", 0, 0, 0, "fc1", 16)),
            asdict(ExpertEntry("layer0.fc2.expert0", 0, 0, 0, "fc2", 8)),
        ],
        "dense": [],
    }
    placement = InferenceReplicaPlacement(
        replica=0,
        node_id="receiver-node",
        bundle_index=0,
        worker=InferenceWorkerPlacement("receiver", "gpu-rx", 0, 1, 0, 1, 0, 1),
        weight_receiver_rank=1,
    )
    receiver_inventory = {
        "gpu_uuid": "gpu-rx",
        "ep_rank": 0,
        "expert_parallel_size": 1,
        "pp_rank": 0,
        "pp_size": 1,
        "layers": [0],
        "model": model,
        "dense": {},
    }

    def create(error, cleanup):
        return driver.ExpertBlockSync(
            policy_model=PolicyPeer(policy_inventory),
            inference_engine_client=ReceiverPeer(receiver_inventory, placement, error, cleanup),
            timeout_seconds=1,
        )

    return create, stores


@pytest.mark.asyncio
@pytest.mark.timeout(10)
@pytest.mark.parametrize("cleanup", ["error", "hang"])
async def test_prepare_preserves_collective_error_when_cleanup_fails(sync_factory, cleanup):
    create, stores = sync_factory
    original = RuntimeError("NCCL CUDA out of memory")
    sync = create(original, cleanup)
    with pytest.raises(RuntimeError, match="NCCL CUDA out of memory") as raised:
        await sync.prepare()
    assert raised.value is original
    assert stores[0].closed
    assert sync.store is None
    assert sync.schedule is None


@pytest.mark.asyncio
@pytest.mark.timeout(10)
async def test_prepare_nonresponding_peer_exhausts_setup_budget(sync_factory):
    create, stores = sync_factory
    sync = create(None, "hang")
    with pytest.raises(TimeoutError):
        await sync.prepare()
    assert stores[0].closed
    assert sync.store is None
    assert sync.schedule is None
