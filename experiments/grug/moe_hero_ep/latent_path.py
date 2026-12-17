# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The path around a hero checkpoint's routed experts: latent projections, latent norm, and what the experts use of it.

Per layer it saves the singular values of ``w_latent_down`` and ``w_latent_up``, the weight and momentum norm of each
latent dimension in both, the latent norm's gains, and how much weight a few experts put on each latent dimension.
"""

import argparse
import io
import logging
import os

import fsspec
import numpy as np
import tensorstore as ts
from levanter.tensorstore_serialization import build_kvstore_spec

from experiments.grug.moe_hero_ep.expert_momentum import open_leaf

logger = logging.getLogger(__name__)

MLP = "stacked_blocks/stacked/mlp"
LEAVES = ("w_latent_down", "w_latent_up", "latent_norm/weight")


def latent_leaf_paths(checkpoint: str) -> dict[str, str]:
    """Stored paths as ``weight/<leaf>`` and, where the optimizer keeps one, ``momentum/<leaf>``."""
    store = ts.KvStore.open({"driver": "ocdbt", "base": build_kvstore_spec(checkpoint)}).result()
    keys = [key.decode() for key in store.list().result() if key.endswith(b"/zarr.json")]
    paths = {}
    for leaf in LEAVES:
        for key in keys:
            path = key.removesuffix("/zarr.json")
            if not path.endswith(f"{MLP}/{leaf}"):
                continue
            if path.startswith("params/"):
                paths[f"weight/{leaf}"] = path
            elif "momentum_buffer" in path:
                paths[f"momentum/{leaf}"] = path
    return paths


def layer_statistics(leaves: dict[str, ts.TensorStore], experts: dict[str, ts.TensorStore], layer: int, picked):
    out = {}
    for name, leaf in leaves.items():
        x = leaf[layer].read().result().astype(np.float32)
        if name == "weight/latent_norm/weight":
            out[name] = x
            continue
        if x.ndim != 2:
            continue
        # down is [hidden, latent] and up is [latent, hidden].
        out[f"{name}/per_latent"] = np.linalg.norm(x, axis=0 if name.endswith("down") else 1)
        out[f"{name}/singular"] = np.linalg.svd(x, compute_uv=False)
    for name, leaf in experts.items():
        # gate and up are [latent, neuron]; down is [neuron, latent].
        rows = [leaf[layer, expert].read().result().astype(np.float32) for expert in picked]
        out[f"expert/{name}/per_latent"] = np.stack([np.linalg.norm(x, axis=0 if name == "w_down" else 1) for x in rows])
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True, action="append")
    parser.add_argument("--layer", required=True, type=int, action="append")
    parser.add_argument("--expert", required=True, type=int, action="append")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.environ.setdefault("TENSORSTORE_CURL_LOW_SPEED_TIME_SECONDS", "120")
    for checkpoint in args.checkpoint:
        step = checkpoint.rstrip("/").rsplit("-", 1)[-1]
        paths = latent_leaf_paths(checkpoint)
        logger.info("step %s leaves %s", step, sorted(paths))
        leaves = {name: open_leaf(checkpoint, path) for name, path in paths.items()}
        experts = {
            name: open_leaf(checkpoint, f"params/{MLP}/expert_mlp/{name}") for name in ("w_gate", "w_up", "w_down")
        }
        for layer in args.layer:
            buffer = io.BytesIO()
            np.savez(buffer, **layer_statistics(leaves, experts, layer, args.expert))
            with fsspec.open(f"{args.out}/step{step}-layer{layer}.npz", "wb") as f:
                f.write(buffer.getvalue())
            logger.info("step %s layer %d done", step, layer)


if __name__ == "__main__":
    main()
