# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""What MuonH does to each neuron of a few routed experts, from a checkpoint's weights and momentum.

Runs the hero's Newton-Schulz on the stored momentum and saves, per neuron: the weight norm, the momentum norm, the
norm of the orthogonalized direction, and the direction's component along the weight. The step also uses the current
gradient (Nesterov), which a checkpoint does not hold, so the direction is the momentum's alone.
"""

import argparse
import io
import logging
import os

import fsspec
import jax.numpy as jnp
import numpy as np
import tensorstore as ts
from levanter.tensorstore_serialization import build_kvstore_spec

from experiments.grug.moe_hero_ep.grugmuon_hero import _zeropower_via_newtonschulz_local

logger = logging.getLogger(__name__)

PROJECTIONS = ("w_gate", "w_up", "w_down")
BANK = "stacked_blocks/stacked/mlp/expert_mlp"


def leaf_paths(checkpoint: str) -> dict[str, str]:
    """The stored paths of the weight and momentum banks, as ``<kind>/<projection>``."""
    store = ts.KvStore.open({"driver": "ocdbt", "base": build_kvstore_spec(checkpoint)}).result()
    keys = (key.decode() for key in store.list().result())
    leaves = [key.removesuffix("/zarr.json") for key in keys if key.endswith("/zarr.json") and BANK in key]
    paths = {}
    for leaf in leaves:
        logger.info("leaf %s", leaf)
        name = leaf.rsplit("/", 1)[-1]
        if leaf.startswith("params/"):
            paths[f"weight/{name}"] = leaf
        elif "momentum_buffer" in leaf:
            paths[f"momentum/{name}"] = leaf
    missing = {f"{kind}/{name}" for kind in ("weight", "momentum") for name in PROJECTIONS} - paths.keys()
    if missing:
        raise ValueError(f"{checkpoint} has no {sorted(missing)}")
    return paths


def open_leaf(checkpoint: str, path: str) -> ts.TensorStore:
    kvstore = {"driver": "ocdbt", "base": build_kvstore_spec(checkpoint), "path": path}
    return ts.open({"driver": "zarr3", "kvstore": kvstore}, read=True).result()


def neuron_statistics(weight: np.ndarray, momentum: np.ndarray) -> dict[str, np.ndarray]:
    """Per-neuron values of one expert's matrix, both [neuron, hidden] in float32."""
    direction = np.asarray(_zeropower_via_newtonschulz_local(jnp.asarray(momentum), 5, 1e-8, "quintic"))
    return {
        "weight": np.linalg.norm(weight, axis=1),
        "momentum": np.linalg.norm(momentum, axis=1),
        "direction": np.linalg.norm(direction, axis=1),
        "along": np.sum(direction * weight, axis=1),
    }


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
        leaves = {name: open_leaf(checkpoint, path) for name, path in leaf_paths(checkpoint).items()}
        for name, leaf in leaves.items():
            logger.info("%s %s %s read chunk %s", name, leaf.shape, leaf.dtype, leaf.chunk_layout.read_chunk.shape)
        for layer in args.layer:
            arrays: dict[str, list[np.ndarray]] = {}
            for name in PROJECTIONS:
                for expert in args.expert:
                    weight, momentum = (
                        leaves[f"{kind}/{name}"][layer, expert].read().result().astype(np.float32)
                        for kind in ("weight", "momentum")
                    )
                    # gate and up are [hidden, neuron]; down is [neuron, hidden].
                    if name != "w_down":
                        weight, momentum = weight.T, momentum.T
                    for key, value in neuron_statistics(weight, momentum).items():
                        arrays.setdefault(f"{name}/{key}", []).append(value)
                    logger.info("step %s layer %d %s expert %d done", step, layer, name, expert)
            buffer = io.BytesIO()
            np.savez(buffer, experts=args.expert, **{key: np.stack(value) for key, value in arrays.items()})
            with fsspec.open(f"{args.out}/step{step}-layer{layer}.npz", "wb") as f:
                f.write(buffer.getvalue())


if __name__ == "__main__":
    main()
