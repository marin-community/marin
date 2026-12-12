"""Verify the actual per-token replay choices after sending compact stage-specific rows."""

import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from marinskyrl.runtime_options import R3Transport
from skyrl_train.config.utils import get_default_config
from skyrl_train.config.validation import validate_training_settings
from skyrl_train.dataset.routed_expert_batch import RoutedExpertRows
from skyrl_train.distributed import dispatch
from skyrl_train.models.megatron_router_replay import MegatronRouterReplay
from skyrl_train.training_batch import TrainingInputBatch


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

    def put(obj, timeout, what):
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


def test_pipeline_transport_rejects_incomplete_partitions_and_corrupt_targets():
    row = np.ones((3, 4, 2), dtype=np.int32)
    routes = RoutedExpertRows((row,), 3, 256)
    with pytest.raises(ValueError, match="equal nonempty stages"):
        routes.split_by_pipeline_stage(3)
    row[1, 2] = 0
    row[1, 0, 0] = 256  # Would wrap to zero in the compact dtype.
    with pytest.raises(ValueError, match="expert ID"):
        routes.split_by_pipeline_stage(2)


def test_pipeline_transport_cannot_skip_the_separate_score_dispatch():
    cfg = get_default_config()
    cfg.generator.r3_transport = "pipeline"
    with pytest.raises(ValueError, match="single_pass_ppo"):
        validate_training_settings(cfg)
