# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""End-to-end check of the hero model's MXFP8 recipes on one GB200 node (EP over 4 GPUs).

Each ``--mode`` runs a small SwiGLU hero model's forward and backward in its own process (one NCCL symmetric-memory
pool per process) and saves the loss and gradients; ``--compare`` reports each mode against ``bf16``::

    for m in bf16 mxfp8_experts mxfp8_experts_wgrad mxfp8; do python -m experiments.grug.moe_hero_ep.check_mxfp8 \
        --mode $m --out /tmp/wg; done
    python -m experiments.grug.moe_hero_ep.check_mxfp8 --compare --out /tmp/wg

``mxfp8`` is the GB200 recipe: MXFP8 routed experts with MXFP8 weight gradients, and MXFP8 dense projections with
the fused output-gradient quantizer.
"""

import argparse
import dataclasses
import os

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import AxisType, Mesh, set_mesh

from experiments.grug.moe_hero_ep import model

_MODES = ("bf16", "mxfp8_experts", "mxfp8_experts_wgrad", "mxfp8")


def _config(mode: str) -> model.GrugModelConfig:
    cfg = model.GrugModelConfig(
        vocab_size=1024,
        hidden_dim=1024,
        intermediate_dim=512,
        shared_expert_intermediate_dim=512,
        num_shared_experts=1,
        num_experts=16,
        num_experts_per_token=4,
        latent_dim=512,
        num_layers=2,
        num_heads=8,
        num_kv_heads=2,
        head_dim=128,
        max_seq_len=1024,
        sliding_window=512,
        capacity_factor=1.25,
        moe_implementation="ragged_all_to_all",
    )
    if mode == "bf16":
        return cfg
    if mode == "mxfp8":
        return dataclasses.replace(
            cfg, fp8_recipe=model.Fp8Recipe.MXFP8, mxfp8_expert_wgrad=True, mxfp8_fused_grad_quant=True
        )
    return dataclasses.replace(
        cfg, fp8_recipe=model.Fp8Recipe.MXFP8_EXPERTS, mxfp8_expert_wgrad=mode == "mxfp8_experts_wgrad"
    )


def run(mode: str, out: str) -> None:
    mesh = Mesh(
        np.asarray(jax.devices()[:4]).reshape(1, 1, 1, 4, 1),
        ("replica_dcn", "data", "context", "expert", "model"),
        axis_types=(AxisType.Explicit,) * 5,
    )
    cfg = _config(mode)
    tokens = jax.random.randint(jax.random.key(1), (8, 1024), 0, cfg.vocab_size, dtype=jnp.int32)
    with set_mesh(mesh):
        params = model.Transformer.init(cfg, key=jax.random.key(0))

        def loss_fn(p):
            compute = jax.tree.map(lambda a: a.astype(jnp.bfloat16) if jnp.issubdtype(a.dtype, jnp.floating) else a, p)
            return compute.next_token_loss(tokens, jnp.ones(tokens.shape, jnp.float32), reduction="mean")

        loss, grads = jax.jit(jax.value_and_grad(loss_fn))(params)
        leaves = jax.tree_util.tree_leaves_with_path(grads)
        arrays = {jax.tree_util.keystr(path): np.asarray(jax.device_get(g), np.float32) for path, g in leaves}
    print(f"{mode} loss {float(loss):.6f}", flush=True)
    np.savez(os.path.join(out, f"{mode}.npz"), loss=np.float32(loss), **arrays)


def compare(out: str) -> None:
    ref = np.load(os.path.join(out, "bf16.npz"))
    for mode in _MODES[1:]:
        got = np.load(os.path.join(out, f"{mode}.npz"))
        print(f"{mode}: loss {float(got['loss']):.6f} vs bf16 {float(ref['loss']):.6f}")
        worst = 0.0
        for key in ref.files:
            if key == "loss":
                continue
            a, b = got[key], ref[key]
            rel = float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))
            worst = max(worst, rel)
            print(f"  {key}: rel L2 {rel:.3e}, max abs err {float(np.max(np.abs(a - b))):.3e}")
        print(f"{mode}: worst gradient rel L2 {worst:.3e}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=_MODES)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.compare:
        compare(args.out)
    else:
        run(args.mode, args.out)


if __name__ == "__main__":
    main()
