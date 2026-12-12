# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from itertools import product

from skyrl_train.weight_sync.expert_block.schedule import (
    BF16,
    LOCAL_GROUP_PREFIX,
    DenseDistribution,
    DenseSlice,
    ExpertEntry,
    ReceiverRank,
    TrainerRank,
    build_schedule,
)


def test_dense_replica_leader_only_accounts_for_the_ingress_ranks():
    expert_parallel_size = 4
    expert_count = 8
    matrix_bytes = 8
    projections = ("fc1", "fc2")
    receivers = [
        ReceiverRank(rank, replica, expert, stage)
        for rank, (replica, stage, expert) in enumerate(product(range(2), range(2), range(expert_parallel_size)))
    ]
    experts = [
        ExpertEntry(f"{layer}.{expert}.{projection}", layer, 0, expert, projection, matrix_bytes)
        for layer, expert, projection in product(range(2), range(expert_count), projections)
    ]
    trainers = [TrainerRank(rank, rank, 0, 0) for rank in range(expert_parallel_size)]
    dense = [
        DenseSlice("weight", 0, 2, BF16, "weight", 0, 0),
        DenseSlice("weight", 2, 1, BF16, "weight", 2, 0),
    ]
    args = (
        trainers,
        receivers,
        {trainer.rank: experts for trainer in trainers},
        {trainer.rank: dense for trainer in trainers},
    )
    kwargs = {
        "receiver_ep": expert_parallel_size,
        "num_experts": expert_count,
        "receiver_layers_by_pp": [[0], [1]],
        "dense_holders": {"weight": [1]},
        "dense_numel": {"weight": 3},
    }
    fanout = build_schedule(*args, dense_distribution=DenseDistribution.LOCAL_BROADCAST, **kwargs)
    leaders = build_schedule(*args, dense_distribution=DenseDistribution.REPLICA_LEADER, **kwargs)

    assert leaders.experts == fanout.experts
    assert leaders.receiver_experts == fanout.receiver_experts
    expert_groups = {transfer.group for transfer in leaders.experts}
    assert {transfer.group for transfer in leaders.dense} <= expert_groups
    for transfer in leaders.dense:
        assert transfer.landings == (8, 16)
        assert not transfer.local_groups
    assert all(not group.name.startswith(LOCAL_GROUP_PREFIX) for group in leaders.groups)

    expert_bytes = expert_count // expert_parallel_size * len(projections) * matrix_bytes
    fanout_bytes = dict(fanout.receiver_bytes)
    leader_bytes = dict(leaders.receiver_bytes)
    for receiver in receivers:
        participant = receiver.rank + len(trainers)
        added_dense_bytes = sum(item.nbytes for item in dense) if receiver.pp == 1 else 0
        assert fanout_bytes[participant] == expert_bytes + added_dense_bytes
        assert leader_bytes[participant] == expert_bytes + (added_dense_bytes if receiver.ep == 0 else 0)
