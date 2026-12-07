# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""OKLS directions of a pytree of matrix leaves, with the work batched by shape and spread over the devices.

Every 2D/3D/4D leaf is a stack of matrices (its trailing two dims). Tall matrices are transposed to wide (OKLS is
exactly symmetric under G -> G^T, with S_a and S_b swapped), and every matrix of the same (m, n) goes into one
bucket, a (rows, m, n) batch that ``core.okls_update`` handles in one set of batched GEMMs (DASH, arXiv:2602.02016,
batches Shampoo's blocks the same way). Two kinds of bucket:

- replicated leaves: the bucket's rows are padded to a multiple of the device count and split across the devices
  (``shard_axes``, every mesh axis of size > 1 but ``exclude_axes``); each device updates its rows only, and the
  directions are all-gathered back. The release port computed every such root on every device.
- leaves sharded over ``expert_axis`` on dim 1 (4D (L, E, m, n) expert banks): each device updates its own experts
  inside one ``shard_map``, every same-shape bank of the bucket together.

The state (momentum, factors, roots) lives in the bucket layout, sharded as the work is, so no state moves between
steps. ``norm="matrix"`` rescales each matrix's direction to |D|_F = sqrt(n) (n its fan-out: Muon's norm);
``"sphere"`` returns OKLS's own magnitudes. Directions come back in each leaf's dtype and sharding.
"""

from __future__ import annotations

import dataclasses
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from jax import shard_map
from jax.sharding import PartitionSpec, reshard

from .cans import cans_inv_sqrt, exact_inv_sqrt
from .core import MM_MODES, Factors, okls_update

NORMS = ("sphere", "matrix")
ROOTS = {"cans": cans_inv_sqrt, "exact": exact_inv_sqrt}


class BucketState(NamedTuple):
    momentum: jax.Array  # (rows, m, n)
    factors: Factors  # (rows, m, m), (rows, n, n), (rows, m, m), (rows, n, n)


class OKLSKernelState(NamedTuple):
    count: jax.Array
    buckets: tuple


@dataclasses.dataclass(frozen=True)
class Piece:
    leaf: int
    shape: tuple  # the leaf's shape
    transpose: bool
    rows: int  # matrices this piece adds: all of them (replicated) or one device's (expert)


@dataclasses.dataclass(frozen=True)
class Bucket:
    m: int
    n: int
    expert: bool
    pieces: tuple
    rows: int  # replicated: the global rows before padding; expert: rows per device
    padded: int  # replicated: global rows after padding to the device count; expert: rows per device


def plan(shapes, expert_flags, shards: int, expert_shards: int) -> list[Bucket]:
    """Buckets of same-shape (wide-oriented) matrices, in first-appearance order."""
    groups: dict[tuple, list[Piece]] = {}
    for i, (shape, expert) in enumerate(zip(shapes, expert_flags, strict=True)):
        if len(shape) not in (2, 3, 4):
            raise ValueError(f"OKLS needs 2D/3D/4D matrix leaves, got shape {shape}")
        *batch, a, b = shape
        transpose = a > b
        count = math.prod(batch)
        if expert:
            if len(shape) != 4 or shape[1] % expert_shards:
                raise ValueError(f"an expert-sharded leaf is (L, E, m, n) with E divisible by {expert_shards}: {shape}")
            count //= expert_shards
        key = (min(a, b), max(a, b), bool(expert))
        groups.setdefault(key, []).append(Piece(i, tuple(shape), transpose, count))
    out = []
    for (m, n, expert), pieces in groups.items():
        rows = sum(p.rows for p in pieces)
        padded = rows if expert else -(-rows // shards) * shards
        out.append(Bucket(m, n, expert, tuple(pieces), rows, padded))
    return out


def _as_rows(x, piece: Piece):
    """A leaf (or one device's block of it) as (rows, m, n) wide matrices."""
    x = x.reshape((-1, *x.shape[-2:]))
    return jnp.swapaxes(x, -1, -2) if piece.transpose else x


def _from_rows(rows, piece: Piece, local_shape):
    rows = jnp.swapaxes(rows, -1, -2) if piece.transpose else rows
    return rows.reshape(local_shape)


def _matrix_norm(d, piece: Piece):
    target = math.sqrt(piece.shape[-1])
    return d * (target / jnp.maximum(jnp.sqrt(jnp.sum(jnp.square(d), axis=(-2, -1), keepdims=True)), 1e-30))


def default_shard_axes(mesh, exclude_axes=("replica_dcn",)) -> tuple:
    """Mesh axes of size > 1 but ``exclude_axes`` (those, if every axis > 1 is excluded)."""
    if mesh is None or mesh.empty:
        return ()
    axes = [name for name, size in mesh.shape.items() if size > 1]
    intra = [name for name in axes if name not in exclude_axes]
    return tuple(intra if intra else axes)


def okls_directions(
    *, beta1: float, beta2: float, eps: float, norm: str = "sphere", root: str = "cans", mm: str = "highest",
    refresh_every: int = 1, balance: bool = False, expert_axis: str | None = "expert", exclude_axes=("replica_dcn",),
    ablate: tuple = (),
) -> optax.GradientTransformation:
    """OKLS directions of every leaf (2D/3D/4D); see the module docstring. ``expert_axis`` names the mesh axis that
    shards dim 1 of 4D expert banks (None: no such leaves). ``balance``: see ``core`` (off: the release)."""
    if not (0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0 and eps >= 0.0 and norm in NORMS and root in ROOTS
            and mm in MM_MODES and refresh_every >= 1):
        raise ValueError(f"bad OKLS settings: beta1={beta1} beta2={beta2} eps={eps} norm={norm!r} root={root!r} "
                         f"mm={mm!r} refresh_every={refresh_every}")
    root_fn = ROOTS[root]
    kw = dict(beta1=beta1, beta2=beta2, eps=eps, root=root_fn, mm=mm, refresh_every=refresh_every,
              balance=bool(balance), ablate=tuple(ablate))  # ablate: benchmarks only (core.okls_update)

    def layout(leaves, mesh):
        axes = default_shard_axes(mesh, exclude_axes)
        shards = math.prod(int(mesh.shape[a]) for a in axes) if axes else 1
        e_shards = int(mesh.shape[expert_axis]) if (axes and expert_axis in mesh.shape) else 1

        def is_expert(x):
            return e_shards > 1 and x.ndim == 4 and x.shape[1] % e_shards == 0

        flags = [is_expert(x) for x in leaves]
        return plan([tuple(x.shape) for x in leaves], flags, shards, e_shards), axes, e_shards

    def specs(bucket: Bucket, axes):
        if bucket.expert:
            row = PartitionSpec(expert_axis, None, None)
        else:
            row = PartitionSpec(axes if len(axes) > 1 else axes[0], None, None) if axes else PartitionSpec(None, None, None)
        return row

    def init(params):
        mesh = jax.sharding.get_abstract_mesh()
        leaves = jax.tree_util.tree_leaves(params)
        buckets, axes, e_shards = layout(leaves, mesh)
        states = []
        for b in buckets:
            total = b.padded * (e_shards if b.expert else 1)
            row = specs(b, axes)

            def z(*shape):
                x = jnp.zeros((total, *shape), jnp.float32)
                return reshard(x, row) if axes else x

            states.append(BucketState(z(b.m, b.n), Factors(z(b.m, b.m), z(b.n, b.n), z(b.m, b.m), z(b.n, b.n))))
        return OKLSKernelState(jnp.zeros([], jnp.int32), tuple(states))

    def update(updates, state, params=None):
        del params
        mesh = jax.sharding.get_abstract_mesh()
        count = optax.safe_increment(state.count)
        leaves, treedef = jax.tree_util.tree_flatten(updates)
        buckets, axes, e_shards = layout(leaves, mesh)
        if len(buckets) != len(state.buckets):
            raise ValueError("OKLS state does not match the update's leaves")
        out = [None] * len(leaves)
        new_states = []
        for b, st in zip(buckets, state.buckets, strict=True):
            row = specs(b, axes)
            if b.expert:
                leaf_spec = PartitionSpec(None, expert_axis, None, None)
                gs = [reshard(leaves[p.leaf], leaf_spec) for p in b.pieces]

                def local(c, st_, *blocks, b=b):
                    g = jnp.concatenate([_as_rows(x.astype(jnp.float32), p) for x, p in zip(blocks, b.pieces, strict=True)])
                    d, mom, f = okls_update(c, g, st_.momentum, st_.factors, **kw)
                    pieces, off = [], 0
                    for x, p in zip(blocks, b.pieces, strict=True):
                        part = d[off: off + p.rows]
                        off += p.rows
                        part = _matrix_norm(part, p) if norm == "matrix" else part
                        pieces.append(_from_rows(part, p, x.shape).astype(x.dtype))
                    return tuple(pieces), BucketState(mom, f)

                st_specs = BucketState(row, Factors(row, row, row, row))
                run = shard_map(local, mesh=mesh, in_specs=(PartitionSpec(), st_specs, *([leaf_spec] * len(gs))),
                                out_specs=(tuple([leaf_spec] * len(gs)), st_specs), check_vma=False)
                pieces, new_st = run(count, st, *gs)
            else:
                # replicate first on any mesh: a leaf naming a size-1 axis in its matrix dims cannot be contracted
                replicated = lambda x: x if mesh.empty else reshard(x, PartitionSpec(*([None] * x.ndim)))  # noqa: E731
                g = jnp.concatenate([_as_rows(replicated(leaves[p.leaf]).astype(jnp.float32), p) for p in b.pieces])
                if b.padded > b.rows:
                    g = jnp.pad(g, ((0, b.padded - b.rows), (0, 0), (0, 0)))
                if axes:
                    g = reshard(g, row)
                    st_specs = BucketState(row, Factors(row, row, row, row))
                    run = shard_map(lambda c, gg, s: okls_update(c, gg, s.momentum, s.factors, **kw), mesh=mesh,
                                    in_specs=(PartitionSpec(), row, st_specs), out_specs=(row, row, st_specs[1]),
                                    check_vma=False)
                    d, mom, f = run(count, g, st)
                    d = replicated(d)
                else:
                    d, mom, f = okls_update(count, g, st.momentum, st.factors, **kw)
                new_st = BucketState(mom, f)
                pieces, off = [], 0
                for p in b.pieces:
                    part = d[off: off + p.rows]
                    off += p.rows
                    part = _matrix_norm(part, p) if norm == "matrix" else part
                    pieces.append(_from_rows(part, p, p.shape).astype(leaves[p.leaf].dtype))
            for p, x in zip(b.pieces, pieces, strict=True):
                target = getattr(jax.typeof(leaves[p.leaf]), "sharding", None)
                if target is not None and not mesh.empty:
                    x = reshard(x, target.spec)
                out[p.leaf] = x
            new_states.append(new_st)
        return treedef.unflatten(out), OKLSKernelState(count, tuple(new_states))

    return optax.GradientTransformation(init, update)


__all__ = ["NORMS", "ROOTS", "Bucket", "BucketState", "OKLSKernelState", "Piece", "default_shard_axes",
           "okls_directions", "plan"]
