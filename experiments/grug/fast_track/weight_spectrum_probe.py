# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Singular-value spectra and read/write subspaces of an mvb-d2048-3-belayarch (#13705) checkpoint.

Per layer: the singular values of the shared experts' input map ``diag(gain) @ [w_up_0 | w_up_1]`` (the MLP input
norm's gain folded in), of each expert's ``w_up``, of their output map ``[w_down_0; w_down_1]``, and of the router,
latent MoE and attention projections (gains folded into reads). Also the hidden-space bases of the top
``SUBSPACE_RANK`` read directions of the shared experts and attention, and write directions of the shared experts,
attention and latent MoE, for cross-layer overlaps. A random Gaussian matrix of each shape gives the full-rank
reference spectrum. Reads only parameters; uploads the arrays as a W&B artifact.

    python -m experiments.grug.fast_track.weight_spectrum_probe --checkpoint <ckpt dir> --artifact <name>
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
SUBSPACE_RANK = 128
ATTN_READS = ("w_q", "w_k", "w_v", "w_dkv")


def svd(matrix: np.ndarray, rank: int = 0, side: str = "left"):
    """Singular values of ``matrix`` and, when ``rank`` > 0, its top-``rank`` singular vectors on ``side`` (left:
    column space, the rows' index; right: row space)."""
    u, s, vt = np.linalg.svd(matrix.astype(np.float32), full_matrices=False)
    if not rank:
        return s, None
    return s, (u[:, :rank] if side == "left" else vt[:rank].T)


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
    softmax_layers, kda_layers = _stack_layer_indices(cfg)
    num_layers, dim = cfg.num_layers, cfg.hidden_dim
    spectra: dict[str, list] = {}
    bases = {
        name: np.zeros((num_layers, dim, SUBSPACE_RANK), np.float16)
        for name in ("shared_read", "shared_write", "attn_read", "attn_write", "latent_write")
    }

    def put(name, layer, values):
        spectra.setdefault(name, [None] * num_layers)[layer] = values

    for stack, layers in zip(STACKS, (softmax_layers, kda_layers), strict=True):
        p = f"params/{stack}/stacked"
        g_mlp = read_array(args.checkpoint, f"{p}/rms_mlp/weight")
        attn_norm = f"{p}/rms_attn/weight"
        g_attn = read_array(args.checkpoint, attn_norm) if attn_norm in keys else np.ones_like(g_mlp)
        ups = [read_array(args.checkpoint, f"{p}/shared/{i}/w_up") for i in range(cfg.num_shared_experts)]
        downs = [read_array(args.checkpoint, f"{p}/shared/{i}/w_down") for i in range(cfg.num_shared_experts)]
        latent_down = read_array(args.checkpoint, f"{p}/mlp/w_latent_down")
        latent_up = read_array(args.checkpoint, f"{p}/mlp/w_latent_up")
        router = read_array(args.checkpoint, f"{p}/mlp/router")
        attn_in = {n: read_array(args.checkpoint, f"{p}/attn/{n}") for n in ATTN_READS if f"{p}/attn/{n}" in keys}
        w_o = read_array(args.checkpoint, f"{p}/attn/w_o")
        for row, layer in enumerate(layers):
            gm, ga = g_mlp[row][:, None], g_attn[row][:, None]
            s, basis = svd(gm * np.concatenate([u[row] for u in ups], axis=1), SUBSPACE_RANK, "left")
            put("shared_read", layer, s)
            bases["shared_read"][layer] = basis
            for i, u in enumerate(ups):
                put(f"shared{i}_up", layer, svd(gm * u[row])[0])
            s, basis = svd(np.concatenate([d[row] for d in downs], axis=0), SUBSPACE_RANK, "right")
            put("shared_write", layer, s)
            bases["shared_write"][layer] = basis
            put("router_read", layer, svd(gm * router[row])[0])
            put("latent_read", layer, svd(gm * latent_down[row])[0])
            s, basis = svd(latent_up[row], SUBSPACE_RANK, "right")
            put("latent_write", layer, s)
            bases["latent_write"][layer] = basis
            s, basis = svd(np.concatenate([ga * a[row] for a in attn_in.values()], axis=1), SUBSPACE_RANK, "left")
            put("attn_read", layer, s)
            bases["attn_read"][layer] = basis
            s, basis = svd(w_o[row], SUBSPACE_RANK, "right")
            put("attn_write", layer, s)
            bases["attn_write"][layer] = basis
            print(f"layer {layer} done", flush=True)

    rng = np.random.default_rng(0)
    reference = {
        name: np.linalg.svd(rng.standard_normal(shape).astype(np.float32), compute_uv=False)
        for name, shape in {
            "2048x3072": (dim, 2 * cfg.shared_expert_intermediate_dim),
            "2048x1536": (dim, cfg.shared_expert_intermediate_dim),
            "2048x512": (dim, cfg.num_experts),
            "2048x1024": (dim, 1024),
            "2048x2048": (dim, dim),
        }.items()
    }
    embed = read_array(args.checkpoint, "params/token_embed").astype(np.float32)
    frequency = np.mean(
        read_array(args.checkpoint, next(k for k in all_keys(args.checkpoint) if k.endswith("/nu/token_embed"))),
        axis=-1,
    )
    frequent = embed[np.argsort(frequency)[::-1][:32768]]
    embed_s = np.linalg.svd(frequent - frequent.mean(axis=0), compute_uv=False)
    head = read_array(args.checkpoint, "params/output_proj").astype(np.float32)
    head_s = np.linalg.svd(head if head.shape[0] == dim else head.T, compute_uv=False)
    with tempfile.TemporaryDirectory() as tmp:
        np.savez_compressed(
            os.path.join(tmp, "weight_spectra.npz"),
            **{f"s_{k}": np.stack(v) for k, v in spectra.items()},
            **{f"basis_{k}": v for k, v in bases.items()},
            **{f"ref_{k}": v for k, v in reference.items()},
            embed_s=embed_s,
            head_s=head_s,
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
