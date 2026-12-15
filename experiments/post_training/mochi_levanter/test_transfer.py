# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run with the native learner's Torch extra and vendor/skyrl/skyrl-train on PYTHONPATH."""

import multiprocessing
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

import jax
import numpy as np
import pytest
from levanter.grug.sharding import compact_grug_mesh
from levanter.testing.devices import use_cpu_devices

from experiments.grug.moe_hero_ep.model import GrugModelConfig, Transformer, grugmoe_inference_state_dict

try:
    import torch
    from skyrl_train.weight_sync.expert_block.groups import RendezvousStore, destroy_groups
    from skyrl_train.weight_sync.expert_block.schedule import (
        DenseSlice,
        ExpertEntry,
        ReceiverRank,
        TrainerRank,
        build_schedule,
        to_wire,
    )
    from skyrl_train.weight_sync.expert_block.stream import bind
    from skyrl_train.weight_sync.expert_block.verify_weights import replay

    from experiments.post_training.mochi_levanter.initialization import MOCHI_MODEL
    from experiments.post_training.mochi_levanter.publication import MAX_WIRE_BYTES, publication_plan
    from experiments.post_training.mochi_levanter.sync_benchmark_worker import swap_output_tokens
    from experiments.post_training.mochi_levanter.transfer import HeroSender, _dense_slices
except ModuleNotFoundError as exc:
    if exc.name not in ("torch", "skyrl_train"):
        raise
    pytest.skip("Gloo publication requires the native learner's SkyRL and Torch dependencies", allow_module_level=True)


def _expected(state):
    """Convert the canonical HF state to the receiver's packed TRITON parameter layout."""
    weights = {}
    for name, value in state.items():
        tensor = torch.from_numpy(value)
        if not name.endswith(".mlp.router.bias"):
            tensor = tensor.bfloat16()
        if name.endswith(".mlp.router.weight"):
            tensor = tensor.float()
        weights[name] = tensor
    expert_maps = {}
    for name in list(weights):
        if name.endswith(".mlp.experts.gate_proj.weight"):
            prefix = name.removesuffix(".gate_proj.weight")
            target = f"{prefix}.routed_experts"
            gate = weights.pop(name)
            up = weights.pop(f"{prefix}.up_proj.weight")
            weights[f"{target}.w13_weight"] = torch.cat([gate, up], dim=1)
            weights[f"{target}.w2_weight"] = weights.pop(f"{prefix}.down_proj.weight")
            expert_maps[target] = tuple(range(len(gate)))
    return weights, expert_maps


def _receive(plan, rendezvous, states):
    expected, maps = _expected(states[0])
    params = {name: tensor.clone() for name, tensor in expected.items()}
    groups, stream, _ = bind(
        1, plan, rendezvous, torch.device("cpu"), backend="gloo", parameters=params, expert_maps=maps
    )
    try:
        reports = [replay(stream, 0)]
        for tensor in params.values():
            tensor.fill_(torch.nan)
        for version, state in enumerate(states):
            stream.run(version)
            expected, _ = _expected(state)
            for name, tensor in expected.items():
                torch.testing.assert_close(params[name], tensor, rtol=0, atol=0)
            reports.append(replay(stream, version))
        params["model.embed_tokens.weight"].view(torch.uint8)[0, 0] ^= 1
        return reports, replay(stream, version)
    finally:
        destroy_groups(groups)


def _tiny_config() -> GrugModelConfig:
    return GrugModelConfig(
        vocab_size=32,
        hidden_dim=16,
        intermediate_dim=24,
        shared_expert_intermediate_dim=32,
        num_shared_experts=2,
        num_experts=12,
        num_experts_per_token=2,
        latent_dim=8,
        num_layers=2,
        num_heads=2,
        num_kv_heads=1,
        max_seq_len=32,
        sliding_window=16,
        global_every=2,
        sconv=True,
    )


@pytest.mark.multidevice
@pytest.mark.parametrize(("expert", "context"), [(16, 1), (12, 4), (3, 16)])
def test_mochi_attention_fanout_is_balanced_and_covers_every_byte(expert, context):
    # Trace the actual 535B shapes without allocating the model.
    with use_cpu_devices(expert * context):
        mesh = compact_grug_mesh(expert_axis_size=expert, context_axis_size=context, replica_axis_size=1)
        with jax.set_mesh(mesh):
            model = jax.eval_shape(lambda: Transformer.init(MOCHI_MODEL, key=jax.random.key(0)))
            plan = publication_plan(model, mesh)
        sent = Counter()
        for stage in plan:
            if not stage.name.endswith(("self_attn.q_proj.weight", "self_attn.o_proj.weight")):
                continue
            offset = 0
            calls = 0
            for rank in range(mesh.size):
                for item in _dense_slices(stage, stage.local_rows(rank, mesh.size)):
                    assert item.hf_offset == offset
                    assert item.nbytes <= MAX_WIRE_BYTES
                    sent[rank] += item.nbytes
                    offset += item.numel
                    calls += 1
            assert offset == MOCHI_MODEL.hidden_dim**2
            assert calls == 2
        total = 2 * MOCHI_MODEL.num_layers * MOCHI_MODEL.hidden_dim**2 * 2
        assert sent == {rank: total // mesh.size for rank in range(mesh.size)}


@pytest.mark.multidevice
def test_canary_switches_greedy_token_on_sharded_lm_head():
    with use_cpu_devices(4):
        mesh = compact_grug_mesh(expert_axis_size=2, context_axis_size=2, replica_axis_size=1)
        with jax.set_mesh(mesh):
            model = Transformer.init(_tiny_config(), key=jax.random.key(5))
            scores = np.asarray(model.output_proj).sum(axis=0)
            source = int(scores.argmax())
            target = int(scores.argmin())
            updated = swap_output_tokens(model, source, target)
            assert updated.output_proj.sharding == model.output_proj.sharding
            scores[source], scores[target] = scores[target], scores[source]
            np.testing.assert_array_equal(np.asarray(updated.output_proj).sum(axis=0), scores)


@pytest.mark.timeout(120)
def test_hero_sender_installs_two_versions_and_detects_corruption():
    cfg = _tiny_config()
    mesh = compact_grug_mesh(expert_axis_size=1, replica_axis_size=1)
    if mesh.size != 1 or mesh.devices.flat[0].platform != "cpu":
        pytest.skip("The Gloo test needs one CPU device")
    with jax.set_mesh(mesh):
        initial = Transformer.init(cfg, key=jax.random.key(7))
        models = (initial, jax.tree.map(lambda x: x + 0.12345, initial))
        states = [
            {k: np.array(v, dtype=np.float32) for k, v in grugmoe_inference_state_dict(model).items()}
            for model in models
        ]
    sender = HeroSender(initial, mesh)
    (row,) = sender.inventory()
    dense = {name: value.size for name, value in states[0].items() if ".mlp.experts." not in name}
    plan = build_schedule(
        [TrainerRank(**row["trainer"])],
        [ReceiverRank(0, 0, 0)],
        {0: [ExpertEntry(**entry) for entry in row["experts"]]},
        {0: [DenseSlice(**item) for item in row["dense"]]},
        receiver_ep=1,
        num_experts=cfg.num_experts,
        receiver_layers_by_pp=(tuple(range(cfg.num_layers)),),
        dense_holders={name: (0,) for name in dense},
        dense_numel=dense,
    )
    store = RendezvousStore("test-hero", address="127.0.0.1", timeout_seconds=30)
    try:
        with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as pool:
            result = pool.submit(_receive, plan, store.rendezvous, states)
            sender.trainer_init({"schedule": to_wire(plan), "rendezvous": asdict(store.rendezvous), "backend": "gloo"})
            (loaded,) = sender.compare_loaded({"version": 0}, model=initial, version=0)
            checks = [loaded]
            for version, model in enumerate(models):
                with pytest.raises(ValueError):
                    sender.send_weights({"version": version + 1}, model=model, version=version)
                (sent,) = sender.send_weights({"version": version}, model=model, version=version)
                assert sent["wire_bytes"] == dict(plan.receiver_bytes)[1]
                (verified,) = sender.verify({"version": version}, model=model, version=version)
                checks.append(verified)
            sender.verify({"version": version}, model=model, version=version)
            reports, corrupted = result.result(timeout=30)
        for check in checks:
            assert check["replicas"]["source_bytes"] == dict(plan.receiver_bytes)[1]
            assert check["replicas"]["compared_bytes"] == 0
        for version, report in zip((0, 0, 1), reports, strict=True):
            assert report.version == version
            assert report.compared_bytes == report.parameter_bytes == dict(plan.receiver_bytes)[1]
            assert report.mismatched_bytes == 0
        assert corrupted.mismatched_bytes == 1
    finally:
        sender.shutdown()
        store.close()
