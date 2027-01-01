# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Exercise an isolated JAX optimizer and a live Torch receiver over Gloo."""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict

import numpy as np
import pytest
from marin.rl.levanter_worker_protocol import LearnerProcess

from tests.rl.test_levanter_worker import _hf_initializer, _worker_config

try:
    import torch
    from safetensors.torch import load_file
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
except ModuleNotFoundError as exc:
    if exc.name not in ("torch", "skyrl_train"):
        raise
    pytest.skip("Publication needs Torch and SkyRL on the learner path", allow_module_level=True)


def _receiver_layout(initializer):
    weights = {}
    for path in initializer.glob("*.safetensors"):
        for name, value in load_file(path).items():
            weights[name] = value.float() if name.endswith((".router.bias", ".router.weight")) else value.bfloat16()
    maps = {}
    for name in list(weights):
        if name.endswith(".mlp.experts.gate_proj.weight"):
            prefix = name.removesuffix(".gate_proj.weight")
            target = f"{prefix}.routed_experts"
            gate = weights.pop(name)
            up = weights.pop(f"{prefix}.up_proj.weight")
            weights[f"{target}.w13_weight"] = torch.cat([gate, up], dim=1)
            weights[f"{target}.w2_weight"] = weights.pop(f"{prefix}.down_proj.weight")
            maps[target] = tuple(range(len(gate)))
    return weights, maps


@pytest.mark.timeout(240)
def test_worker_publishes_live_optimizer_and_restored_weights(tmp_path):
    initializer = tmp_path / "initializer"
    initializer.mkdir()
    _hf_initializer(initializer)
    config = _worker_config(initializer, 1)
    expected, maps = _receiver_layout(initializer)
    child = LearnerProcess(
        sys.executable,
        environment=dict(os.environ, JAX_PLATFORMS="cpu"),
        runtime_module="experiments.post_training.snowball_levanter_worker",
        timeout_seconds=90,
    )

    def publish(method, *args):
        return child.request("publication", {"method": method, "args": list(args)})

    store = RendezvousStore("snowball-worker", address="127.0.0.1", timeout_seconds=60)
    groups = {}
    try:
        child.request("initialize", config)
        row = publish("inventory")
        dense = {key: tensor.numel() for key, tensor in expected.items() if ".routed_experts." not in key}
        plan = build_schedule(
            [TrainerRank(**row["trainer"])],
            [ReceiverRank(0, 0, 0)],
            {0: [ExpertEntry(**entry) for entry in row["experts"]]},
            {0: [DenseSlice(**entry) for entry in row["dense"]]},
            receiver_ep=1,
            num_experts=row["model"]["num_experts"],
            receiver_layers_by_pp=(tuple(row["layers"]),),
            dense_holders={name: (0,) for name in dense},
            dense_numel=dense,
        )
        params = {k: torch.full_like(v, torch.nan) for k, v in expected.items()}
        with ThreadPoolExecutor(max_workers=1) as pool:
            init = {"schedule": to_wire(plan), "rendezvous": asdict(store.rendezvous), "backend": "gloo"}
            ready = pool.submit(publish, "trainer_init", init)
            groups, stream, _ = bind(
                1, plan, store.rendezvous, torch.device("cpu"), backend="gloo", parameters=params, expert_maps=maps
            )
            assert ready.result()["participant"] == 0

            def install(version):
                sent = pool.submit(publish, "send_weights", {"version": version})
                installed = stream.run(version)
                assert sent.result()["wire_bytes"] == installed.wire_bytes
                verified = pool.submit(publish, "verify", {"version": version})
                checked = replay(stream, version)
                assert verified.result()["replicas"]["source_bytes"] == checked.compared_bytes == checked.parameter_bytes
                assert checked.mismatched_bytes == 0

            install(0)
            torch.testing.assert_close(params, expected, atol=0, rtol=0)
            checkpoint = {"ckpt_dir": str(tmp_path / "original")}
            saved = child.request("save_checkpoint", checkpoint)
            tokens = np.tile(np.arange(7, dtype=np.int32), (config["mini_batch_size"], 1))
            arrays = {
                "tokens": tokens,
                "attention_mask": tokens != 0,
                "position_ids": np.maximum(tokens - 1, 0),
                "response_mask": np.ones((len(tokens), 2), dtype=np.bool_),
            }
            batch = {"arrays": arrays, "response_length": 2, "global_step": 1}
            scores = child.request("forward", batch)["output"]
            arrays.update(
                old_logprobs=scores,
                advantages=np.ones_like(scores),
                policy_weights=np.full_like(scores, 1 / scores.size),
                kl_weights=np.zeros_like(scores),
            )
            assert child.request("train", batch)["policy_version"] == 1
            install(1)
            assert not torch.equal(params["lm_head.weight"], expected["lm_head.weight"])
            assert child.request("load_checkpoint", checkpoint)["policy_id"] == saved["policy_id"]
            install(0)
            torch.testing.assert_close(params, expected, atol=0, rtol=0)
            publish("shutdown")
        child.request("shutdown", {})
    finally:
        child.close()
        destroy_groups(groups)
        store.close()
