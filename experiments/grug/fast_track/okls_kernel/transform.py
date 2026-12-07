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

The update runs in phases over all buckets (``core``: warm start, factor update, roots, direction), and its two
data-dependent branches, the warm start (any matrix's first nonzero gradient) and the ``refresh_every`` roots, are
one ``lax.cond`` each around every bucket: on GPU a cond's predicate is read by the host, which stalls the launch
pipeline, and one cond per bucket cost 3.7 ms of a 59 ms update (GB200 r14100).

The state (momentum, factors, roots) lives in the bucket layout, sharded as the work is, so no state moves between
steps. ``norm="matrix"`` rescales each matrix's direction to |D|_F = sqrt(n) (n its fan-out: Muon's norm);
``"sphere"`` returns OKLS's own magnitudes. Directions come back in each leaf's dtype and sharding.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from jax import shard_map
from jax.sharding import PartitionSpec, reshard

import functools as _ft

from .cans import CANS_GEMMS, CANS_SCHEDULES, cans_inv_sqrt, cans_inv_sqrt_delta, exact_inv_sqrt
from .core import MM_MODES, Factors, check_ablate, direction, factor_update, newton_schulz, relative_ridge, roots, start_rows, warm_rows

NORMS = ("sphere", "matrix")
POSTS = ("none", "ns")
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
    refresh_every: int = 1, balance: bool = False, cans_delta: float | None = None, cans_gemm: str = "fp16",
    post: str = "none", eps_rel: float = 0.0, warm_ridge: float = 1.0,
    ns_coeffs: tuple = (), expert_axis: str | None = "expert", exclude_axes=("replica_dcn",), ablate: tuple = (),
) -> optax.GradientTransformation:
    """OKLS directions of every leaf (2D/3D/4D); see the module docstring. ``expert_axis`` names the mesh axis that
    shards dim 1 of 4D expert banks (None: no such leaves). ``balance``: see ``core`` (off: the release).
    ``cans_delta``: CANS with the shorter schedule for eigenvalue ratios down to ``cans_delta``
    (``cans.CANS_SCHEDULES``; None: the release's 10 steps); ``cans_gemm="tf32"`` runs those steps with TF32 GEMMs
    (needs ``cans_delta``). ``post="ns"``: Muon's Newton-Schulz on each OKLS
    direction with the per-step ``ns_coeffs`` ((a, b, c), ...) (variant B2; ``core.newton_schulz``). ``eps_rel``: every
    root (warm start and refresh) is taken of S + eps_rel (tr S / d) I (``core.relative_ridge``; 0: the release); it
    turns ``balance`` on. ``warm_ridge``: the warm start's isotropic term (``core``; 1: the release; 0 needs eps_rel)."""
    if not (0.0 <= beta1 < 1.0 and 0.0 <= beta2 < 1.0 and eps >= 0.0 and norm in NORMS and root in ROOTS
            and mm in MM_MODES and refresh_every >= 1
            and (cans_delta is None or (root == "cans" and cans_delta in CANS_SCHEDULES))
            and cans_gemm in CANS_GEMMS and (cans_gemm == "fp16" or cans_delta is not None)
            and post in POSTS and (post == "none" or len(ns_coeffs) > 0) and eps_rel >= 0.0
            and warm_ridge >= 0.0 and (warm_ridge > 0.0 or eps_rel > 0.0)):
        raise ValueError(f"bad OKLS settings: beta1={beta1} beta2={beta2} eps={eps} norm={norm!r} root={root!r} "
                         f"mm={mm!r} refresh_every={refresh_every} cans_delta={cans_delta!r} cans_gemm={cans_gemm!r} post={post!r} "
                         f"ns_coeffs={ns_coeffs!r} eps_rel={eps_rel!r} warm_ridge={warm_ridge!r}")
    root_fn = ROOTS[root] if cans_delta is None else _ft.partial(cans_inv_sqrt_delta, delta=cans_delta,
                                                                            gemm=cans_gemm)
    root_fn = relative_ridge(root_fn, float(eps_rel))
    balance = bool(balance) or eps_rel > 0  # the gauge pin (core: eps_rel)
    check_ablate(tuple(ablate))
    ns = tuple(tuple(float(v) for v in c) for c in ns_coeffs) if post == "ns" else ()

    def finish(d):  # the bucket's directions, rows of the device's shard
        return newton_schulz(d, ns) if ns else d
    kw = dict(ablate=tuple(ablate))  # benchmarks only (core.okls_update)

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
        # replicate first on any mesh: a leaf naming a size-1 axis in its matrix dims cannot be contracted
        replicated = lambda x: x if mesh.empty else reshard(x, PartitionSpec(*([None] * x.ndim)))  # noqa: E731
        leaf_spec = PartitionSpec(None, expert_axis, None, None)

        def on_rows(fn, b, *args):
            """``fn(count, *args)`` on each device's rows of bucket ``b`` (every arg and output in the bucket layout)."""
            if not axes:
                return fn(count, *args)
            row = specs(b, axes)
            return shard_map(fn, mesh=mesh, in_specs=(PartitionSpec(), *([row] * len(args))), out_specs=row,
                             check_vma=False)(count, *args)

        def bucket_grad(b: Bucket):
            if b.expert:
                gs = [reshard(leaves[p.leaf], leaf_spec) for p in b.pieces]
                cat = lambda *blocks: jnp.concatenate(  # noqa: E731
                    [_as_rows(x.astype(jnp.float32), p) for x, p in zip(blocks, b.pieces, strict=True)])
                return shard_map(cat, mesh=mesh, in_specs=tuple([leaf_spec] * len(gs)), out_specs=specs(b, axes),
                                 check_vma=False)(*gs)
            g = jnp.concatenate([_as_rows(replicated(leaves[p.leaf]).astype(jnp.float32), p) for p in b.pieces])
            if b.padded > b.rows:
                g = jnp.pad(g, ((0, b.padded - b.rows), (0, 0), (0, 0)))
            return reshard(g, specs(b, axes)) if axes else g

        def leaf_dirs(b: Bucket, d):
            """The bucket's directions back as its leaves' blocks (norm applied, leaf dtype; not yet resharded)."""
            def split(d, shapes):
                pieces, off = [], 0
                for p, shape in zip(b.pieces, shapes, strict=True):
                    part = d[off: off + p.rows]
                    off += p.rows
                    part = _matrix_norm(part, p) if norm == "matrix" else part
                    pieces.append(_from_rows(part, p, shape).astype(leaves[p.leaf].dtype))
                return tuple(pieces)

            if b.expert:
                local = [(p.shape[0], p.shape[1] // e_shards, *p.shape[2:]) for p in b.pieces]
                return shard_map(lambda dd: split(dd, local), mesh=mesh, in_specs=specs(b, axes),
                                 out_specs=tuple([leaf_spec] * len(b.pieces)), check_vma=False)(d)
            return split(replicated(d) if axes else d, [p.shape for p in b.pieces])

        gs = [bucket_grad(b) for b in buckets]
        fs = [st.factors for st in state.buckets]
        if "warm" not in kw["ablate"]:
            # one cond for every bucket (each cond is a host sync on GPU)
            starts = [start_rows(g, f.s_a) for g, f in zip(gs, fs, strict=True)]
            pred = functools.reduce(jnp.logical_or, [jnp.any(x) for x in starts])

            def warm_all():
                return tuple(
                    on_rows(lambda c, g, f, st: warm_rows(g, f, st, eps=eps, root=root_fn, mm=mm,
                                                                      ridge=float(warm_ridge)), b, g, f, st)
                    for b, g, f, st in zip(buckets, gs, fs, starts, strict=True))

            with jax.named_scope("okls_warm"):
                fs = list(jax.lax.cond(pred, warm_all, lambda: tuple(fs)))
        upd = dict(beta1=beta1, beta2=beta2, eps=eps, mm=mm, balance=bool(balance), ablate=kw["ablate"])
        skip_root = "root" in kw["ablate"]
        new_states, dirs = [], []
        if refresh_every == 1:
            for b, g, f, st in zip(buckets, gs, fs, state.buckets, strict=True):
                def full(c, g, mom, f):
                    mom, nest, s_a, s_b, p_a, p_b = factor_update(g, mom, f, **upd)
                    if not skip_root:
                        p_a, p_b = roots(s_a, s_b, root_fn)
                    d = finish(direction(p_a, nest, p_b, mm, kw["ablate"]))
                    return d, BucketState(mom, Factors(s_a, s_b, p_a, p_b))

                d, new_st = on_rows(full, b, g, st.momentum, f)
                dirs.append(d)
                new_states.append(new_st)
        else:
            parts = [on_rows(lambda c, g, mom, f: factor_update(g, mom, f, **upd), b, g, st.momentum, f)
                     for b, g, f, st in zip(buckets, gs, fs, state.buckets, strict=True)]
            kept = tuple((p_a, p_b) for (_, _, _, _, p_a, p_b) in parts)
            if not skip_root:
                # one cond for every bucket; a matrix that warm-started this step keeps its warm-start roots (of S_0)
                # until the next refresh
                def fresh_all():
                    return tuple(on_rows(lambda c, s_a, s_b: roots(s_a, s_b, root_fn), b, s_a, s_b)
                                 for b, (_, _, s_a, s_b, _, _) in zip(buckets, parts, strict=True))

                kept = jax.lax.cond(count % refresh_every == 0, fresh_all, lambda: kept)
            for b, (mom, nest, s_a, s_b, _, _), (p_a, p_b) in zip(buckets, parts, kept, strict=True):
                dirs.append(on_rows(lambda c, p_a, nest, p_b: finish(direction(p_a, nest, p_b, mm, kw["ablate"])), b,
                                    p_a, nest, p_b))
                new_states.append(BucketState(mom, Factors(s_a, s_b, p_a, p_b)))
        out = [None] * len(leaves)
        for b, d in zip(buckets, dirs, strict=True):
            for p, x in zip(b.pieces, leaf_dirs(b, d), strict=True):
                target = getattr(jax.typeof(leaves[p.leaf]), "sharding", None)
                if target is not None and not mesh.empty:
                    x = reshard(x, target.spec)
                out[p.leaf] = x
        return treedef.unflatten(out), OKLSKernelState(count, tuple(new_states))

    return optax.GradientTransformation(init, update)


__all__ = ["NORMS", "POSTS", "ROOTS", "Bucket", "BucketState", "OKLSKernelState", "Piece", "default_shard_axes",
           "okls_directions", "plan"]
