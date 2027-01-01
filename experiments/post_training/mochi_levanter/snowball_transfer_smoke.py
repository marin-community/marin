# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

r"""Exercise two sharded Snowball learner ranks and one expert-block receiver on one host.

Run from the repository root. The Iris command uses the locked Levanter GPU extra
plus SkyRL's pinned loguru. Use --cpu on the module in a local Torch CPU environment
to exercise the same sharding, receiver and byte checks through Gloo.

uv run --locked --package marin-iris iris --cluster=marin job run \
  --job-name snowball-dlpack-ep2-gb200-0ebece36-0101-b \
  --enable-extra-resources --gpu GB200x3 --target-cluster cw-us-east-08a --cpu 9 --memory 48GB --disk 80GB \
  --priority batch --timeout 600 --max-retries 0 --no-wait \
  --tracking-category inference --description "Tiny Snowball two-shard DLPack correctness and 2 NCCL installs" \
  --secret-behavior isolate --sync-package marin-levanter --extra gpu \
  -e PYTHONPATH .:vendor/skyrl:vendor/skyrl/skyrl-train -e JAX_PLATFORMS cpu \
  -e OMP_NUM_THREADS 1 -e OPENBLAS_NUM_THREADS 1 -e NCCL_CUMEM_ENABLE 1 \
  -- uv run --no-sync --with loguru==0.7.3 python -u -m experiments.post_training.mochi_levanter.snowball_transfer_smoke
"""

import argparse
import json
import os
import socket
import subprocess
import sys
from contextlib import ExitStack, nullcontext
from dataclasses import asdict
from datetime import timedelta
from importlib.metadata import version as package_version

import jax
import numpy as np
import torch
import torch.distributed as dist
from haliax import Axis
from jax.sharding import Mesh, NamedSharding
from levanter.grug.sharding import compact_grug_mesh
from levanter.models.snowball import SnowballConfig, SnowballLMHeadModel, snowball_to_state_dict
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

from experiments.post_training.mochi_levanter.transfer import SnowballSender

_LEARNERS = 2
_TIMEOUT = 120
_HOST = "127.0.0.1"


def _model(mesh: Mesh, version: int) -> SnowballLMHeadModel:
    cfg = SnowballConfig(
        vocab_size=48,
        hidden_dim=32,
        intermediate_dim=64,
        shared_expert_intermediate_dim=48,
        num_experts=8,
        num_experts_per_token=2,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        head_dim=12,
        max_seq_len=32,
        sliding_window=4,
        attention_implementation="reference",
    )
    template = jax.eval_shape(
        lambda: SnowballLMHeadModel.init(Axis("vocab", cfg.vocab_size), cfg, key=jax.random.key(0))
    )
    # Use the same global FP32 values for every partitioning. Only each local shard goes to the device.
    rng = np.random.default_rng(17 + version)

    def fill(leaf):
        values = rng.standard_normal(leaf.shape, dtype=np.float32)
        return jax.make_array_from_callback(leaf.shape, NamedSharding(mesh, leaf.sharding.spec), lambda idx: values[idx])

    return jax.tree.map(fill, template)


def _oracle(mesh: Mesh, version: int):
    model = _model(mesh, version)
    expected = {}
    for name, value in snowball_to_state_dict(model.transformer).items():
        dtype = torch.float32 if name.endswith((".mlp.router.weight", ".mlp.router.bias")) else torch.bfloat16
        expected[name] = torch.tensor(np.asarray(value), dtype=dtype).contiguous()
    maps = {}
    for layer in range(model.config.num_layers):
        source = f"model.layers.{layer}.mlp.experts"
        target = f"{source}.routed_experts"
        gate = expected.pop(f"{source}.gate_proj.weight")
        up = expected.pop(f"{source}.up_proj.weight")
        expected[f"{target}.w13_weight"] = torch.cat((gate, up), dim=1)
        expected[f"{target}.w2_weight"] = expected.pop(f"{source}.down_proj.weight")
        maps[target] = tuple(range(model.config.num_experts))
    return expected, maps


def _learner(rank: int, port: int, coordinator: str, cpu: bool):
    jax.distributed.initialize(
        coordinator_address=coordinator,
        num_processes=_LEARNERS,
        process_id=rank,
        local_device_ids=[0],
        initialization_timeout=_TIMEOUT,
    )
    try:
        mesh = compact_grug_mesh(replica_axis_size=1, expert_axis_size=_LEARNERS)
        store = dist.TCPStore(_HOST, port, world_size=None, is_master=False, timeout=timedelta(seconds=_TIMEOUT))
        with jax.set_mesh(mesh):
            initial = _model(mesh, 0)
            gate = initial.transformer.blocks[0].mlp.expert_mlp.w_gate
            (shard,) = gate.addressable_shards
            assert shard.data.shape[0] * _LEARNERS == gate.shape[0]
            sender = SnowballSender(initial, mesh)
            assert sender.rank == rank and sender.device.type == ("cpu" if cpu else "cuda")
            if not cpu:
                assert torch.cuda.device_count() == jax.local_device_count() == 1
                assert torch.from_dlpack(shard.data).data_ptr() == shard.data.unsafe_buffer_pointer()
            (inventory,) = sender.inventory()
            store.set(f"inventory/{rank}", json.dumps(inventory))
            (ready,) = sender.trainer_init(json.loads(store.get("schedule")))
            assert ready["participant"] == rank
            try:
                # Exercise DLPack/NCCL dependencies outside the default CUDA stream.
                with nullcontext() if cpu else torch.cuda.stream(torch.cuda.Stream()):
                    for version in (0, 1):
                        model = initial if version == 0 else _model(mesh, version)
                        (sent,) = sender.send_weights({"version": version}, model=model, version=version)
                        (check,) = sender.verify({"version": version}, model=model, version=version)
                        assert sent["participant"] == rank and sent["version"] == version
                        assert sent["wire_bytes"] == check["replicas"]["source_bytes"]
                        store.set(f"report/{version}/{rank}", json.dumps(sent))
                    sender.verify({"version": 1}, model=model, version=1)
            finally:
                sender.shutdown()
                print(f"Learner {rank} groups released", flush=True)
    finally:
        jax.distributed.shutdown()


def _stop(child):
    if child.poll() is None:
        child.kill()
        child.wait()


def _run(cpu: bool):
    os.environ["JAX_PLATFORMS"] = "cpu"
    backend = "gloo" if cpu else "nccl"
    if not cpu:
        assert torch.cuda.device_count() >= _LEARNERS + 1
        torch.cuda.set_device(_LEARNERS)
        print(
            json.dumps(
                {
                    "gpu": torch.cuda.get_device_name(_LEARNERS),
                    "jax": jax.__version__,
                    "torch": torch.__version__,
                    "nccl": package_version("nvidia-nccl-cu13"),
                }
            ),
            flush=True,
        )
    device = torch.device("cpu" if cpu else f"cuda:{_LEARNERS}")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2").split(",")
    with socket.socket() as listener:
        listener.bind((_HOST, 0))
        coordinator = f"{_HOST}:{listener.getsockname()[1]}"
    with ExitStack() as stack:
        rendezvous = RendezvousStore("snowball", address=_HOST, timeout_seconds=_TIMEOUT)
        stack.callback(rendezvous.close)
        store = rendezvous.store
        children = []
        for rank in range(_LEARNERS):
            env = dict(os.environ)
            if not cpu:
                env.update(
                    CUDA_VISIBLE_DEVICES=visible[rank], JAX_PLATFORMS="cuda,cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false"
                )
            cmd = [sys.executable, "-u", __file__, "--learner", str(rank), str(rendezvous.rendezvous.port), coordinator]
            if cpu:
                cmd.append("--cpu")
            child = subprocess.Popen(cmd, env=env)
            stack.callback(_stop, child)
            children.append(child)
        mesh = compact_grug_mesh(replica_axis_size=1)
        with jax.set_mesh(mesh):
            reference, maps = _oracle(mesh, 0)
            updated, _ = _oracle(mesh, 1)
        rows = [json.loads(store.get(f"inventory/{rank}")) for rank in range(_LEARNERS)]
        dense = {name: param.numel() for name, param in reference.items() if ".mlp.experts." not in name}
        plan = build_schedule(
            [TrainerRank(**row["trainer"]) for row in rows],
            [ReceiverRank(0, 0, 0)],
            {i: [ExpertEntry(**entry) for entry in row["experts"]] for i, row in enumerate(rows)},
            {i: [DenseSlice(**entry) for entry in row["dense"]] for i, row in enumerate(rows)},
            receiver_ep=1,
            num_experts=rows[0]["model"]["num_experts"],
            receiver_layers_by_pp=(tuple(rows[0]["layers"]),),
            dense_holders={name: (0,) for name in dense},
            dense_numel=dense,
        )
        store.set(
            "schedule",
            json.dumps({"schedule": to_wire(plan), "rendezvous": asdict(rendezvous.rendezvous), "backend": backend}),
        )
        params = {name: torch.full_like(value, torch.nan, device=device) for name, value in reference.items()}
        groups, stream, _ = bind(
            _LEARNERS, plan, rendezvous.rendezvous, device, backend=backend, parameters=params, expert_maps=maps
        )
        # NCCL teardown is collective. Release receiver groups before waiting for learner exit.
        try:
            for version, expected in enumerate((reference, updated)):
                installed = stream.run(version)
                for name, tensor in expected.items():
                    torch.testing.assert_close(
                        params[name].cpu(), tensor, rtol=0, atol=0, msg=lambda msg, name=name: f"{name}: {msg}"
                    )
                report = replay(stream, version)
                sent = [json.loads(store.get(f"report/{version}/{rank}")) for rank in range(_LEARNERS)]
                assert sum(item["wire_bytes"] for item in sent) == installed.wire_bytes
                assert report.compared_bytes == report.parameter_bytes == installed.wire_bytes
                assert report.mismatched_bytes == 0
                print(
                    json.dumps({"backend": backend, "params": len(params), "sent": sent, "replay": asdict(report)}),
                    flush=True,
                )
            params["model.embed_tokens.weight"].view(torch.uint8)[0, 0] ^= 1
            assert replay(stream, 1).mismatched_bytes == 1
            print("Corruption probe detected exactly one mismatched byte", flush=True)
        finally:
            destroy_groups(groups)
        print("Receiver groups released", flush=True)
        for child in children:
            assert child.wait(timeout=_TIMEOUT) == 0
        print("PASS two versions with one deliberately corrupted byte detected", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learner", nargs=3)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    if args.learner:
        rank, port, address = args.learner
        _learner(int(rank), int(port), address, args.cpu)
    else:
        _run(args.cpu)
