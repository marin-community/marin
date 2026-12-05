# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Operator node nrp (2026-12-04): MuonH spheres whose radius follows another run's measured norm trajectory.

``GrugMoeMuonHConfig.radial_norm_replay`` names a table (``table_path``: relative to this directory, or absolute) of
per-slice Frobenius norms over training, keyed as the recipe's watch logs them (``params/norm/<key>``, one key per
MuonH sphere: ``psn_radius.slice_keys``). Every slice of the learned-radius leaves (``muonh_radial``, and with the
replay also ``kda_beta_radial``) takes the recipe's unchanged MuonH sphere step at the run's angular LR, and then its
radius is set to the table's norm at that update:

    W_k = r_table(k) * W_hat_k,    W_hat_k = the MuonH sphere point after update k,

with r_table linearly interpolated between the table's steps (held at its last value past the end). At init every
such slice is rescaled to r_table(0). No radius is learned, so the softcap / pin machinery is unused. The angular
path, the scale-invariant spheres (``RADIAL_FROZEN``), the head and the Adam groups are exactly the recipe's.

Table file (JSON): {"source": str, "steps": [int, ...] increasing from 0, "slices": {key: [norm per step]}}.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments.grug.fast_track.psn_radius import slice_keys
from experiments.grug.fast_track.radial_muonh import leaf_name, sphere_axes


def table_path(name: str) -> Path:
    path = Path(name)
    return path if path.is_absolute() else Path(__file__).resolve().parent / name


def load_replay_table(name: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """(steps, {key: norms}) of a replay table; steps strictly increasing from 0, every norm finite and positive."""
    data = json.loads(table_path(name).read_text())
    steps = np.asarray(data["steps"], np.float64)
    if steps.ndim != 1 or steps.size < 2 or steps[0] != 0 or not np.all(np.diff(steps) > 0):
        raise ValueError(f"replay table {name}: steps must increase strictly from 0")
    slices = {str(k): np.asarray(v, np.float64) for k, v in data["slices"].items()}
    bad = [k for k, v in slices.items() if v.shape != steps.shape or not np.all(np.isfinite(v) & (v > 0))]
    if bad:
        raise ValueError(f"replay table {name}: wrong length or non-positive norms for {bad[:5]}")
    return steps, slices


def norms_at(slices: dict[str, np.ndarray], steps: np.ndarray, step: float) -> dict[str, float]:
    """Every slice's table norm at ``step`` (linear interpolation, the last value past the end)."""
    return {k: float(np.interp(step, steps, v)) for k, v in slices.items()}


def _leaf_tables(params, steps: np.ndarray, slices: dict[str, np.ndarray]):
    """Per leaf, the (num_table_steps, num_slices) norm table of its slices in sphere order (None for MaskedNode)."""
    flat, treedef = jax.tree_util.tree_flatten_with_path(params)
    tables = []
    for path, p in flat:
        keys = slice_keys(leaf_name(path), tuple(p.shape))
        missing = [k for k in keys if k not in slices]
        if missing:
            raise KeyError(f"replay table has no norms for {missing} (leaf {leaf_name(path)})")
        tables.append(np.stack([slices[k] for k in keys], axis=1).astype(np.float32))
    return flat, treedef, tables


class NormReplayState(NamedTuple):
    base: object
    count: jax.Array


def norm_replay(base: optax.GradientTransformation, table: str) -> optax.GradientTransformation:
    """``base`` (the recipe's MuonH sphere step: the full delta to the new sphere point, which keeps each slice's
    norm) followed by a per-slice rescale to the table's norm at this update."""
    from experiments.grug.fast_track.optimizer import _match_named_sharding_to_params

    steps, slices = load_replay_table(table)
    xp = jnp.asarray(steps, jnp.float32)

    def init(params):
        _leaf_tables(params, steps, slices)  # fail at init on a missing key, not at the first step
        return NormReplayState(base.init(params), jnp.zeros([], jnp.int32))

    def update(grads, state, params=None):
        if params is None:
            raise ValueError("norm_replay requires params")
        sphere_updates, base_state = base.update(grads, state.base, params)
        sphere_updates = _match_named_sharding_to_params(sphere_updates, params)
        count = optax.safe_increment(state.count)
        flat_p, treedef, tables = _leaf_tables(params, steps, slices)
        flat_u = jax.tree.leaves(sphere_updates)
        k = count.astype(jnp.float32)
        out = []
        for (_, p), u, tab in zip(flat_p, flat_u, tables, strict=True):
            target = jax.vmap(lambda fp: jnp.interp(k, xp, fp), in_axes=1)(jnp.asarray(tab))  # (num_slices,)
            pf, uf = p.astype(jnp.float32), u.astype(jnp.float32)
            norm = jnp.sqrt(jnp.sum(jnp.square(pf + uf), axis=sphere_axes(p), keepdims=True))
            scale = target.reshape(norm.shape) / norm
            # (p + u) * scale - p, written as u * scale + p * (scale - 1): exactly u when the norm already matches.
            out.append((uf * scale + pf * (scale - 1.0)).astype(u.dtype))
        updates = _match_named_sharding_to_params(jax.tree.unflatten(treedef, out), params)
        return updates, NormReplayState(base_state, count)

    return optax.GradientTransformation(init, update)


__all__ = ["NormReplayState", "load_replay_table", "norm_replay", "norms_at", "table_path"]
