"""Replay targets keep their values without retaining nonlocal storage."""

import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from marinskyrl.runtime_options import R3Transport
from skyrl_train.dataset.routed_expert_batch import RoutedExpertRows
from skyrl_train.distributed import dispatch
from skyrl_train.training_batch import TrainingInputBatch
from skyrl_train.models.megatron_router_replay import SENTINEL_EXPERT_ID, MegatronRouterReplay

MPU = "skyrl_train.workers.megatron.megatron_model_wrapper.mpu"


def _wrapper(megatron_wrapper, *, packing):
    controller = MegatronRouterReplay(range(3), recompute_enabled=True)
    controller.num_moe_layers_total = 3
    controller.topk = 2
    return megatron_wrapper(packing=packing, controller=controller, num_experts=8)


@pytest.mark.parametrize("packing", [False, True], ids=["unpacked", "packed"])
def test_local_replay_targets_do_not_retain_other_layers(megatron_wrapper, packing):
    wrapper = _wrapper(megatron_wrapper, packing=packing)
    sequences = torch.ones((2, 8), dtype=torch.long)
    routes = (torch.arange(48) % 7).reshape(2, 4, 3, 2)

    targets = wrapper._build_router_replay_targets(sequences, sequences.bool(), routes, 4, (1,))

    expected = torch.full((2, 8, 2), SENTINEL_EXPERT_ID, dtype=routes.dtype)
    expected[:, 3:7] = routes[:, :, 1]
    expected = expected.reshape(-1, 2) if packing else expected.transpose(0, 1).reshape(-1, 2)
    actual = targets.per_layer[1]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.untyped_storage().nbytes() == actual.numel() * actual.element_size()


@pytest.mark.parametrize("layer_indices", [(1,), (0, 1, 2)], ids=["local_layer", "all_layers"])
def test_single_router_row_does_not_retain_other_tp_rows(megatron_wrapper, monkeypatch, layer_indices):
    wrapper = _wrapper(megatron_wrapper, packing=True)
    monkeypatch.setattr(f"{MPU}.get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(f"{MPU}.get_tensor_model_parallel_rank", lambda: 0, raising=False)
    sequences = torch.ones((1, 2), dtype=torch.long)
    routes = torch.arange(6).reshape(1, 1, 3, 2)
    targets = wrapper._build_router_replay_targets(sequences, sequences.bool(), routes, 1, layer_indices)

    storages = {}
    for layer, actual in targets.per_layer.items():
        torch.testing.assert_close(actual, routes[0, :, layer], rtol=0, atol=0)
        storages[actual.untyped_storage().data_ptr()] = actual.untyped_storage().nbytes()
    assert sum(storages.values()) == len(layer_indices) * 2 * routes.element_size()


@pytest.mark.parametrize(("n_experts", "dtype"), [(128, np.uint8), (384, np.int16)])
def test_pipeline_transport_preserves_global_replay_mask(megatron_wrapper, monkeypatch, n_experts, dtype):
    rng = np.random.default_rng(0)
    rows = tuple(rng.integers(1, n_experts, size=(n, 6, 4), dtype=dtype) for n in (9, 0, 5))
    rows[0][2, 0] = 0  # Missing on the first stage only.
    rows[2][1, -1] = 0  # Missing on the last stage only.
    rows[2][3, 1, :-1] = 0  # Valid capture with zero IDs.
    routes = RoutedExpertRows(rows, response_len=12, num_experts=n_experts)
    batch = TrainingInputBatch({"sequences": torch.ones(3, 20)}, routed_expert_rows=routes)
    batch.metadata = {"global_step": 4}
    full = batch.routed_experts_tensor()
    sequences = batch["sequences"]
    calls = []

    def put(obj, _timeout, _what):
        calls.append(obj)
        return pickle.loads(pickle.dumps(obj, protocol=5))

    def receive(shared, part):
        assert shared.metadata == batch.metadata
        assert shared.routed_experts is None
        torch.testing.assert_close(shared["sequences"], batch["sequences"])
        layers, local = part
        controller = MegatronRouterReplay(layers, recompute_enabled=True)
        controller.num_moe_layers_total = 6
        controller.topk = 4
        wrapper = megatron_wrapper(packing=True, controller=controller, num_experts=n_experts)
        expected = wrapper._build_router_replay_targets(sequences, sequences.bool(), full, 12, layers)
        wrapper.pipeline_route_layers = layers
        actual = wrapper._build_router_replay_targets(sequences, sequences.bool(), local.materialize(), 12, layers)
        torch.testing.assert_close(actual.mask, expected.mask)
        torch.testing.assert_close(actual.prediction_mask, expected.prediction_mask)
        for index in layers:
            torch.testing.assert_close(actual.per_layer[index][actual.mask], expected.per_layer[index][expected.mask])
        return layers

    monkeypatch.setattr(dispatch, "_ray_put_bounded", put)
    worker = SimpleNamespace(train_stage=SimpleNamespace(remote=receive))
    stages = [2, 1, 0, 1, 2, 0]
    actors = [
        dispatch.ActorInfo(worker, dispatch.MeshRank(0, sp, 0, pp, 6, 1, 3))
        for sp, pp in zip([0, 0, 0, 1, 1, 1], stages, strict=True)
    ]
    settings = dispatch.DispatchSettings(R3Transport.PIPELINE, 30)
    result = dispatch.MeshDispatch.dispatch(actors, "ppo_train", batch, settings=settings)
    assert result == [(pp * 2, pp * 2 + 1) for pp in stages]
    assert len(calls) == 4
    assert sum(part[1].nbytes for part in calls[1:]) == routes.nbytes
    assert batch.routed_experts is routes
    torch.testing.assert_close(batch.routed_experts_tensor(), full)


def test_pipeline_transport_checks_resolved_router_ownership():
    # The launcher may not have model metadata. Check actual capture indices
    # at policy initialization, including equal counts with the wrong offset.
    routes = RoutedExpertRows((np.ones((1, 28, 2), dtype=np.uint8),), 1, 128)
    for rank, (layers, _) in enumerate(routes.split_by_pipeline_stage(4)):
        controller = MegatronRouterReplay(layers, recompute_enabled=False)
        controller.num_moe_layers_total = 28
        controller.validate_pipeline_stage(rank, 4)

    for indices in (range(6, 14), range(6, 13)):
        controller = MegatronRouterReplay(indices, recompute_enabled=False)
        controller.num_moe_layers_total = 28
        with pytest.raises(ValueError, match="r3_transport=decentral"):
            controller.validate_pipeline_stage(1, 4)


def test_pipeline_transport_rejects_incomplete_partitions_and_corrupt_targets():
    row = np.ones((3, 4, 2), dtype=np.int32)
    routes = RoutedExpertRows((row,), 3, 256)
    with pytest.raises(ValueError, match="equal nonempty stages"):
        routes.split_by_pipeline_stage(3)
    row[1, 2] = 0
    row[1, 0, 0] = 256  # Would wrap to zero in the compact dtype.
    with pytest.raises(ValueError, match="expert ID"):
        routes.split_by_pipeline_stage(2)
