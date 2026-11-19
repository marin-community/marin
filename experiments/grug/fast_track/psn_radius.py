# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""belay-wn node psn: a per-slice initial radius for radial MuonH (``GrugMoeMuonHConfig.radial_r0_table``).

A slice is one MuonH sphere: a whole 2-D leaf, or one layer of a stacked leaf (``radial_muonh.sphere_axes``). Its
key is the name the recipe's watch logs its norm under (``params/norm/<key>``, levanter's ``tree_stats`` with
``split_scan_layers``): a stacked leaf ``X.stacked.Y`` [L, ...] gives ``X.<i>.Y`` for layer i, a 2-D leaf its own
path. The table maps those keys to Frobenius norms (node psn: the end norms of tuned MuonC + tl-d's schedule,
lambda 0.2 / LR x1, seed 0, at the d512 speedrun), so a run's own W&B norms can be compared with it key by key.

At init every slice of a learned-radius leaf is rescaled to its table norm: ``W_slice * (r_table / |W_slice|)``.
"""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
from levanter.utils.jax_utils import leaf_key_paths

STACK_TOKEN = ".stacked."


def table_path(name: str) -> Path:
    path = Path(name)
    return path if path.is_absolute() else Path(__file__).resolve().parent / name


def load_table(name: str) -> dict[str, float]:
    """The ``slices`` mapping of a psn table file ({key: norm}); every norm finite and positive."""
    data = json.loads(table_path(name).read_text())
    slices = data["slices"] if "slices" in data else data
    out = {str(k): float(v) for k, v in slices.items()}
    bad = {k: v for k, v in out.items() if not (v > 0 and v < float("inf"))}
    if bad:
        raise ValueError(f"psn table {name}: non-positive or non-finite norms {bad}")
    return out


def path_string(path) -> str:
    return ".".join(path) if isinstance(path, (list, tuple)) else str(path)


def slice_keys(path: str, shape: tuple[int, ...]) -> list[str]:
    """The watch keys of a MuonH leaf's spheres, in sphere order (leading axis for a stack)."""
    if len(shape) == 2:
        return [path]
    if STACK_TOKEN not in path:
        raise ValueError(f"{path} {shape}: a >2-D MuonH leaf outside a layer stack has no per-slice watch key")
    head, tail = path.split(STACK_TOKEN, 1)
    return [f"{head}.{i}.{tail}" for i in range(shape[0])]


def learned_slices(params, mask, learned_labels) -> dict[str, tuple[str, int]]:
    """{watch key: (leaf path, layer index or -1)} for every slice of a learned-radius leaf."""
    out: dict[str, tuple[str, int]] = {}
    paths = jax.tree.leaves(leaf_key_paths(params))
    labels = jax.tree.leaves(mask)
    leaves = jax.tree.leaves(params)
    if not (len(paths) == len(labels) == len(leaves)):
        raise RuntimeError(f"psn: {len(paths)} paths, {len(labels)} labels, {len(leaves)} leaves")
    for path, label, leaf in zip(paths, labels, leaves, strict=True):
        if label not in learned_labels:
            continue
        name = path_string(path)
        keys = slice_keys(name, tuple(leaf.shape))
        for i, key in enumerate(keys):
            out[key] = (name, i if len(leaf.shape) > 2 else -1)
    return out


def rescale_to_table(params, mask, table: dict[str, float], learned_labels):
    """Every slice of a learned-radius leaf rescaled to its table norm; every other leaf returned as is."""
    paths = leaf_key_paths(params)

    def scale(p, label, path):
        if label not in learned_labels:
            return p
        name = path_string(path)
        keys = slice_keys(name, tuple(p.shape))
        missing = [k for k in keys if k not in table]
        if missing:
            raise KeyError(f"psn table has no norm for {missing} (leaf {name})")
        axes = (0, 1) if p.ndim == 2 else tuple(range(1, p.ndim))
        x = p.astype(jnp.float32)
        norm = jnp.sqrt(jnp.sum(jnp.square(x), axis=axes, keepdims=True))
        target = jnp.asarray([table[k] for k in keys], dtype=jnp.float32).reshape(norm.shape)
        return (x * (target / norm)).astype(p.dtype)

    return jax.tree.map(scale, params, mask, paths)


__all__ = ["learned_slices", "load_table", "rescale_to_table", "slice_keys", "table_path"]
