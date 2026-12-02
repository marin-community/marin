# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from itertools import product

from skyrl_train.weight_sync.expert_block.schedule import (
    BF16,
    DenseDistribution,
    DenseSlice,
    ExpertEntry,
    ReceiverRank,
    TrainerRank,
    build_schedule,
)


def test_dense_replica_leader_only_accounts_for_the_ingress_ranks():
    receivers = [
        ReceiverRank(rank, replica, expert, stage)
        for rank, (replica, stage, expert) in enumerate(product(range(2), range(2), range(4)))
    ]
    experts = [
        ExpertEntry(f"{layer}.{expert}.{projection}", layer, 0, expert, projection, 8)
        for layer, expert, projection in product(range(2), range(8), ("fc1", "fc2"))
    ]
    dense = DenseSlice("weight", 0, 3, BF16, "weight", 0, 0)
    args = ([TrainerRank(0, 0, 0, 0)], receivers, {0: experts}, {0: [dense]})
    kwargs = {
        "receiver_ep": 4,
        "num_experts": 8,
        "receiver_layers_by_pp": [[0], [1]],
        "dense_holders": {"weight": [1]},
        "dense_numel": {"weight": 3},
    }
    fanout = build_schedule(*args, **kwargs)
    leaders = build_schedule(*args, dense_distribution=DenseDistribution.REPLICA_LEADER, **kwargs)

    assert leaders.experts == fanout.experts
    assert leaders.receiver_experts == fanout.receiver_experts
    (transfer,) = leaders.dense
    assert transfer.landings == (5, 13)
    assert not transfer.local_groups
    assert all(not group.name.startswith("local-") for group in leaders.groups)

    fanout_bytes = dict(fanout.receiver_bytes)
    leader_bytes = dict(leaders.receiver_bytes)
    for receiver in receivers:
        participant = receiver.rank + 1
        added_dense_bytes = dense.nbytes if receiver.pp == 1 else 0
        assert fanout_bytes[participant] == 32 + added_dense_bytes
        assert leader_bytes[participant] == 32 + (added_dense_bytes if receiver.ep == 0 else 0)
