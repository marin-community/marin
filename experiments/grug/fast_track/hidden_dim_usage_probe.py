# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""How every hidden dimension of an mvb-d2048-3-belayarch (#13705) checkpoint is read and written.

For each layer and hidden dim ``d``: the MLP input norm's gain, the energy the shared experts' ``w_up`` read from
``d`` (with and without the gain), how many shared neurons effectively use ``d`` (participation ratio), the energy
the shared experts' ``w_down`` write to ``d``, and the same read/write energies of the router, latent MoE and
attention, plus the embedding's and output head's per-dim energy. Energies are normalized so the mean over dims is
1. Reads only parameters; uploads the arrays as a W&B artifact.

    python -m experiments.grug.fast_track.hidden_dim_usage_probe --checkpoint <ckpt dir> --artifact <name>
"""

import argparse
import asyncio
import logging
import os
import tempfile

import numpy as np
import wandb
from levanter.tensorstore_serialization import _list_ocdbt_keys
from rigging.secrets import require_secret

from experiments.grug.fast_track.attn_res_embed_probe import model_config, read_array
from experiments.grug.fast_track.model import _stack_layer_indices

logger = logging.getLogger(__name__)

STACKS = ("stacked_blocks", "kda_blocks")


def per_dim(energy: np.ndarray) -> np.ndarray:
    """``energy`` normalized to mean 1 over its last axis."""
    return energy / energy.mean(axis=-1, keepdims=True)


def participation(weights_sq: np.ndarray) -> np.ndarray:
    """Per row of ``[D, N]`` squared weights: the participation ratio over the N columns divided by N (1 = every
    column uses the row equally, 1/N = one column only)."""
    total = weights_sq.sum(axis=1)
    return total**2 / np.maximum((weights_sq**2).sum(axis=1), 1e-30) / weights_sq.shape[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--artifact", required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    cfg = model_config()
    keys = {
        k[: -len("/zarr.json")]
        for k in asyncio.run(_list_ocdbt_keys(args.checkpoint))
        if k.endswith("/zarr.json") and k.startswith("params/")
    }
    print("NORM KEYS", sorted(k for k in keys if "norm" in k and "blocks" in k))
    softmax_layers, kda_layers = _stack_layer_indices(cfg)
    num_layers, dim = cfg.num_layers, cfg.hidden_dim
    out = {
        name: np.zeros((num_layers, dim), np.float32)
        for name in (
            "mlp_gain",
            "shared_read",
            "shared_read_raw",
            "shared_participation",
            "shared_write",
            "latent_read",
            "router_read",
            "latent_write",
            "attn_gain",
            "attn_read",
            "attn_write",
        )
    }
    shared_neuron_dims = np.zeros((num_layers, 2 * cfg.shared_expert_intermediate_dim), np.float32)
    for stack, layers in zip(STACKS, (softmax_layers, kda_layers), strict=True):
        if not layers:
            continue
        p = f"params/{stack}/stacked"

        # Run 3's norms use the linear gain function: the gain is the weight.
        def gain(name, p=p):
            return read_array(args.checkpoint, f"{p}/{name}/weight")

        g_mlp = gain("rms_mlp")
        attn_norm = "rms_attn" if f"{p}/rms_attn/weight" in keys else None
        g_attn = gain(attn_norm) if attn_norm else np.ones_like(g_mlp)
        ups = [read_array(args.checkpoint, f"{p}/shared/{i}/w_up") for i in range(cfg.num_shared_experts)]
        downs = [read_array(args.checkpoint, f"{p}/shared/{i}/w_down") for i in range(cfg.num_shared_experts)]
        latent_down = read_array(args.checkpoint, f"{p}/mlp/w_latent_down")
        latent_up = read_array(args.checkpoint, f"{p}/mlp/w_latent_up")
        router = read_array(args.checkpoint, f"{p}/mlp/router")
        attn_in = [
            k
            for k in keys
            if k.startswith(f"{p}/attn/") and k.rsplit("/", 1)[1] in ("w_q", "w_k", "w_v", "w_dkv", "w_dq", "w_q_down")
        ]
        attn_out = [k for k in keys if k.startswith(f"{p}/attn/") and k.rsplit("/", 1)[1] in ("w_o", "w_out")]
        print(stack, "attn reads", attn_in, "attn writes", attn_out)
        attn_in_arrays = [read_array(args.checkpoint, k) for k in attn_in]
        attn_out_arrays = [read_array(args.checkpoint, k) for k in attn_out]
        for row, layer in enumerate(layers):
            up = np.concatenate([u[row] for u in ups], axis=1).astype(np.float32)  # [D, 2I]
            down = np.concatenate([d[row] for d in downs], axis=0).astype(np.float32)  # [2I, D]
            gained = (g_mlp[row][:, None] * up) ** 2
            out["mlp_gain"][layer] = g_mlp[row]
            out["shared_read"][layer] = per_dim(gained.sum(axis=1))
            out["shared_read_raw"][layer] = per_dim((up**2).sum(axis=1))
            out["shared_participation"][layer] = participation(gained)
            out["shared_write"][layer] = per_dim((down**2).sum(axis=0))
            shared_neuron_dims[layer] = participation(gained.T) * dim
            out["latent_read"][layer] = per_dim(((g_mlp[row][:, None] * latent_down[row]) ** 2).sum(axis=1))
            out["router_read"][layer] = per_dim(((g_mlp[row][:, None] * router[row]) ** 2).sum(axis=1))
            out["latent_write"][layer] = per_dim((latent_up[row] ** 2).sum(axis=0))
            out["attn_gain"][layer] = g_attn[row]
            if attn_in_arrays:
                out["attn_read"][layer] = per_dim(
                    sum(((g_attn[row][:, None] * a[row]) ** 2).sum(axis=1) for a in attn_in_arrays)
                )
            if attn_out_arrays:
                out["attn_write"][layer] = per_dim(sum((a[row] ** 2).sum(axis=0) for a in attn_out_arrays))
        print(f"{stack}: layers {layers} done", flush=True)

    embed = read_array(args.checkpoint, "params/token_embed").astype(np.float32)
    frequency = np.mean(
        read_array(args.checkpoint, next(k for k in all_keys(args.checkpoint) if k.endswith("/nu/token_embed"))),
        axis=-1,
    )
    frequent = np.argsort(frequency)[::-1][:32768]
    head = read_array(args.checkpoint, "params/output_proj").astype(np.float32)
    head_dim_axis = 0 if head.shape[0] == dim else 1
    final_gain = read_array(args.checkpoint, "params/final_norm/weight")
    for name in ("shared_read", "shared_write", "latent_read", "router_read", "attn_read", "attn_write"):
        arr = out[name]
        weakest = np.argsort(arr.min(axis=0))[:5]
        print(f"{name}: per-layer min over dims {arr.min():.4f}, dims weakest across layers {weakest.tolist()}")
    with tempfile.TemporaryDirectory() as tmp:
        np.savez_compressed(
            os.path.join(tmp, "hidden_dim_usage.npz"),
            **out,
            shared_neuron_dims=shared_neuron_dims,
            embed_energy=per_dim((embed[frequent] ** 2).mean(axis=0)),
            embed_mean=embed[frequent].mean(axis=0),
            head_read=per_dim((head**2).sum(axis=1 - head_dim_axis) * final_gain**2),
            final_gain=final_gain,
        )
        wandb.login(key=require_secret("WANDB_API_KEY"))
        run = wandb.init(project=os.environ.get("WANDB_PROJECT", "marin_moe"), job_type="analysis", name=args.artifact)
        artifact = wandb.Artifact(args.artifact, type="analysis")
        artifact.add_dir(tmp)
        run.log_artifact(artifact)
        run.finish()
    print("DONE")


def all_keys(checkpoint: str) -> list[str]:
    return [k[: -len("/zarr.json")] for k in asyncio.run(_list_ocdbt_keys(checkpoint)) if k.endswith("/zarr.json")]


if __name__ == "__main__":
    main()
