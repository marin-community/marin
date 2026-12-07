# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Newton-Schulz orthogonalization for the always-stacked EP grug MoE model.

Opinionated companion to ``levanter.optim.grugmuon`` for this variant, whose layers are always
array-stacked. The transform orthogonalizes each Muon leaf:

- 2D matrices: replicated Newton-Schulz.
- 3D matrix stacks (stacked non-expert layers): distributed over the intra-rack batch mesh axes,
  zero-padding the leading axis so it divides the shard count.
- 4D expert stacks ``[layers, experts, fan_in, fan_out]``: reshaped to a matrix stack and
  distributed over the intra-rack batch axes without gathering the matrix dimensions, using QuACK's
  symmetric GEMM for ``X @ X.T``.

With a mesh, same-shaped matrices of different leaves are orthogonalized together
(``_bucketed_newton_schulz``): Newton-Schulz acts on each matrix independently, so one batched call
per matrix shape computes exactly the per-leaf result with a fraction of the kernel launches and
collectives -- which dominate the optimizer at small width.

``coefficient_type="aol"`` is Turbo-Muon (arXiv 2512.04632): every path replaces the Frobenius
normalization with AOL rescaling (``_newton_schulz_start``) and runs exactly the four AOL steps.

The optimizer config (routing, LR groups, the MuonH hyperball step) lives in ``optimizer.py``.
"""

import functools
import json
import math
import re
import os
import time
from importlib import import_module
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import shard_map
from jax.sharding import NamedSharding, PartitionSpec, reshard
from levanter.optim.muon import ScaleByMuonState
from levanter.optim.util import NEWTON_SCHULZ_COEFFICIENTS, CoefficientType
from optax import tree_utils as otu


def _intra_rack_axes(mesh) -> list[tuple[str, int]]:
    """Batch mesh axes with size > 1, excluding the cross-rack DCN axis.

    Orthogonalization stays within a rack: distributing the Newton-Schulz stack over
    ``replica_dcn`` would run the reshards across the slow inter-rack link.
    """
    axes = [(name, size) for name, size in mesh.shape.items() if size > 1]
    intra = [(name, size) for name, size in axes if name != "replica_dcn"]
    return intra if intra else axes


def _vmap_on_one_device_mesh(fn, x: jax.Array) -> jax.Array:
    """Run the per-matrix map on a mesh whose every axis has size 1 (a one-device check, e.g. pss's traced update).

    The leaf still names mesh axes in its matrix dims (``P(None, 'data', 'model')``), and explicit sharding rejects
    the X X^T contraction over a named dim even at size 1 (r2268, ShardingTypeError in ``gram``). Replicate first
    (a no-op on one device), then put the result back on the leaf's layout. Meshes with a batch axis > 1 never come
    here."""
    spec = getattr(getattr(jax.typeof(x), "sharding", None), "spec", None)
    replicated = PartitionSpec(*([None] * x.ndim))
    out = fn(reshard(x, replicated))
    return reshard(out, spec) if spec is not None and tuple(spec) != tuple(replicated) else out


def _target_named_sharding(array) -> NamedSharding | None:
    if array is None or not hasattr(array, "shape"):
        return None
    sharding = getattr(array, "sharding", None)
    if sharding is None:
        sharding = getattr(jax.typeof(array), "sharding", None)
    # A traced array under jit with no mesh carries a NamedSharding on an empty AbstractMesh; there is nothing
    # to reshard to (wnx: jitted CPU unit tests). Training always runs under a non-empty mesh.
    if not isinstance(sharding, NamedSharding) or sharding.mesh.empty:
        return None
    return sharding


def _is_matrix_stack(x) -> bool:
    return x is not None and hasattr(x, "ndim") and x.ndim in (2, 3, 4)


def _pre_normalize(x, mode: str):
    if not _is_matrix_stack(x):
        return x
    if mode not in ("in", "out"):
        raise ValueError(f"pre_norm must be none, in or out, got {mode!r}")
    axis = -2 if mode == "out" else -1
    x32 = x.astype(jnp.float32)
    return (x32 / (jnp.sqrt(jnp.sum(jnp.square(x32), axis=axis, keepdims=True)) + 1e-8)).astype(x.dtype)


SPARROW_ROWSPEC = re.compile(r"(?:^|\.)(?:mlp\.expert_mlp\.w_up|shared\.\d+\.w_up)$")
"""Sparrow (arXiv 2611.31513) row + spectral leaves: the first matrix of the ReLU^2 MLPs (routed and shared experts,
ungated in the S7 recipe; with a gate their w_gate would join), which the paper's Lipschitz bound constrains in both
the row (2 -> inf) and the spectral norm."""
SPARROW_ROW = re.compile(r"(?:^|\.)kda_blocks\.\w+(?:\.\d+)?\.attn\.w_g$")
"""Sparrow row-only leaves: gate matrices on the Muon groups (the KDA output gate ``sigmoid(x W_g)``); the attention
gate, KDA decay and router are Adam leaves here."""


def _leaf_name(path) -> str:
    parts = []
    for key in path:
        for attr in ("name", "key", "idx"):
            if hasattr(key, attr):
                parts.append(str(getattr(key, attr)))
                break
        else:
            parts.append(str(key).strip(".[]'\""))
    return ".".join(parts).lower()


SPARROW_ATTN = re.compile(r"(?:^|\.)attn\.w_(?:q|k|v|dkv)$")
"""Sparrow scope ``up_g_attn`` adds these: the attention matrices that read the residual stream (GQA and KDA ``w_q``/
``w_k``/``w_v``; MLA ``w_q`` and ``w_dkv``), which take Row -> Spectral -> RowClip like ``w_up``. With fan_out <= fan_in
the clip only trims the columns Newton-Schulz leaves above norm 1 (exact polar factor: slack). Off-paper: the paper keeps Q/K/V/O spectral (decision 2026-12-06)."""
SPARROW_SCOPES = ("up", "up_g", "up_g_attn")
"""Which matrices take the Sparrow direction: ``up`` the ReLU^2 ``w_up`` only; ``up_g`` (the node's default) also the
KDA output gate ``w_g`` (Row only); ``up_g_attn`` also the attention input projections. All others keep Muon."""


def sparrow_mode(name: str, shape, scope: str = "up_g") -> str:
    """``rowspec`` (Row -> Spectral -> RowClip), ``row`` (Row only) or ``spectral`` (Muon) for one leaf. Leaves are
    laid out [..., fan_in, fan_out], so the paper's rows (output units) are our columns (norms over axis -2). The
    row bound is redundant unless fan_out > fan_in (r = s min(1, sqrt(fan_in / fan_out))). ``scope``: SPARROW_SCOPES."""
    if scope not in SPARROW_SCOPES:
        raise ValueError(f"sparrow scope must be one of {SPARROW_SCOPES}, got {scope!r}")
    if SPARROW_ROWSPEC.search(name) and shape[-1] > shape[-2]:
        return "rowspec"
    if scope != "up" and SPARROW_ROW.search(name):
        return "row"
    if scope == "up_g_attn" and SPARROW_ATTN.search(name):
        return "rowspec"
    return "spectral"


def _col_clip(x, limit):
    """RowClip in our layout: every output unit's column scaled to norm at most ``limit`` (rows of the paper)."""
    x32 = x.astype(jnp.float32)
    norm = jnp.sqrt(jnp.sum(jnp.square(x32), axis=-2, keepdims=True))
    return (x32 / jnp.maximum(1.0, norm / limit)).astype(x.dtype)


SPARROW_IMPLS = ("fused", "reference")
"""``fused``: the Sparrow column norm and clip run inside the bucketed Newton-Schulz on its local whole-matrix layout
(replicated stacks, expert-sharded batches), and Row-only leaves skip Newton-Schulz; ``reference``: the first
implementation (6edb5788f), which pins every Sparrow leaf to its parameter layout before and after Newton-Schulz, so
its column norms reduce over sharded axes. Same math up to bf16 rounding (the fused pre-norm acts on the bf16 copy)."""


def _unit_output_columns(wide: jax.Array, shape) -> jax.Array:
    """Row(G) on a matrix stack already oriented wide (``_to_wide``) from a leaf of ``shape`` ([..., fan_in, fan_out]):
    every output unit unit-norm. Output units are the wide matrix's columns unless the leaf was transposed."""
    axis = -1 if shape[-2] > shape[-1] else -2
    x32 = wide.astype(jnp.float32)
    return (x32 / (jnp.sqrt(jnp.sum(jnp.square(x32), axis=axis, keepdims=True)) + 1e-8)).astype(wide.dtype)


class ScaleByNorMuonState(NamedTuple):
    """Muon's momentum plus NorMuon's per-output-unit second moment ``nu`` ([..., 1, fan_out] per matrix leaf)."""

    momentum_buffer: object
    nu: object


def _normuon_nu_init(p):
    """NorMuon's second-moment state for one leaf: one entry per output unit of every matrix, a scalar otherwise."""
    if _is_matrix_stack(p):
        return jnp.zeros_like(jnp.sum(p, axis=-2, keepdims=True), dtype=jnp.float32)
    return jnp.zeros([], jnp.float32)


def _grug_scale_with_muon(
    momentum=0.95,
    nesterov=True,
    steps=5,
    muon_eps=1e-8,
    coefficient_type="quintic",
    pre_norm="none",
    sparrow=False,
    sparrow_scope="up_g",
    normuon_beta2=0.0,
    sparrow_impl="fused",
    normuon_eps=1e-8,
):
    """Muon gradient transformation for the stacked model (2D/3D/4D leaves).

    ``pre_norm`` normalizes the momentum before Newton-Schulz (MuonEq, arXiv 2603.28254): ``"out"`` gives
    every output unit's column unit norm, ``"in"`` every input unit's row. With ``sparrow`` it applies to the Muon
    (``spectral``) leaves only; the Sparrow leaves keep their own normalization (operator-optimizer directions).

    ``sparrow`` (operator node sparrow, arXiv 2611.31513 Algorithm 1, the direction-normalized SparrowH of its
    appendix): per leaf (``sparrow_mode``), ``rowspec`` leaves take RowClip_r(Spectral_s(Row(G))), i.e. every output
    unit's momentum column normalized, Newton-Schulz, then every output column clipped to r/s = sqrt(fan_in / fan_out)
    of the orthogonal factor (to norm 1 after Muon's sqrt(fan_out / fan_in) scale); ``row`` leaves take Row(G) (unit
    output columns, no Newton-Schulz); the rest are Muon unchanged. The caller's hyperball step rescales the direction,
    so only its direction matters. ``sparrow_scope`` picks the matrices (SPARROW_SCOPES).

    ``normuon_beta2`` > 0 (NorMuon, arXiv 2510.05491 Algorithm 1): after the direction above, every output unit
    (our column, the paper's row) is divided by sqrt(nu) + ``normuon_eps``, where nu is an EMA (decay
    ``normuon_beta2``, no bias correction, as the paper) of the column's mean squared entry. The paper's scalar
    0.2 sqrt(mn) / ||O||_F rescale is left to the caller's hyperball step, which sets the length.
    """
    if pre_norm not in ("none", "in", "out"):
        raise ValueError(f"pre_norm must be none, in or out, got {pre_norm!r}")
    if sparrow_scope not in SPARROW_SCOPES:
        raise ValueError(f"sparrow_scope must be one of {SPARROW_SCOPES}, got {sparrow_scope!r}")
    if sparrow_impl not in SPARROW_IMPLS:
        raise ValueError(f"sparrow_impl must be one of {SPARROW_IMPLS}, got {sparrow_impl!r}")
    steps = int(steps)
    _newton_schulz_coefficients(coefficient_type, steps)

    if not 0.0 <= normuon_beta2 < 1.0:
        raise ValueError(f"normuon_beta2 must be in [0, 1), got {normuon_beta2}")

    def init_fn(params):
        if normuon_beta2:
            return ScaleByNorMuonState(otu.tree_zeros_like(params), jax.tree.map(_normuon_nu_init, params))
        return ScaleByMuonState(momentum_buffer=otu.tree_zeros_like(params))

    def update_fn(updates, state, params=None):
        buf = jax.tree.map(
            lambda m, g: None if g is None else momentum * m + g,
            state.momentum_buffer,
            updates,
            is_leaf=lambda x: x is None,
        )
        if nesterov:
            updates = jax.tree.map(
                lambda m, g: None if g is None else momentum * m + g,
                buf,
                updates,
                is_leaf=lambda x: x is None,
            )
        else:
            updates = buf

        def transform_array(path, x, param):
            if not hasattr(x, "ndim") or x.ndim not in (2, 3, 4):
                return x
            if x.ndim == 2:
                updated = _zeropower_via_newtonschulz_replicated(x, steps, muon_eps, coefficient_type)
            elif x.ndim == 3:
                updated = _newtonschulz_padded_stack_sharded(
                    x,
                    steps,
                    muon_eps,
                    coefficient_type,
                    target_sharding=_target_named_sharding(param),
                )
            else:
                updated = _newtonschulz_4d_distributed(path, x, steps, muon_eps, coefficient_type)

            fan_in, fan_out = updated.shape[-2:]
            scale = jnp.sqrt(jnp.maximum(1, fan_out / fan_in))
            return updated * scale

        if pre_norm != "none" and not sparrow:
            updates = jax.tree.map(lambda x: _pre_normalize(x, pre_norm), updates, is_leaf=lambda x: x is None)
        mesh = jax.sharding.get_abstract_mesh()
        bucketed = not (mesh.empty or not _intra_rack_axes(mesh))
        # fused: the bucketed Newton-Schulz does the rowspec column norm and clip on its local layout (SPARROW_IMPLS)
        fused = sparrow and sparrow_impl == "fused" and bucketed
        modes = None
        if sparrow:
            flat, treedef = jax.tree_util.tree_flatten_with_path(updates, is_leaf=lambda x: x is None)
            modes = [sparrow_mode(_leaf_name(p), x.shape, sparrow_scope) if _is_matrix_stack(x) else "skip" for p, x in flat]
            raw = [x for _, x in flat]
            # Column norms of computed intermediates reduce over sharded axes: pin each to its parameter's own named
            # sharding first (as the hyperball step does; issue #8073). No mesh (CPU tests): a no-op.
            targets = [_target_named_sharding(p) for p in jax.tree.leaves(params, is_leaf=lambda x: x is None)]
            pin = lambda x, t: reshard(x, t) if t is not None and hasattr(x, "ndim") else x

            def start(x, m, t):
                if m == "rowspec" and not fused:
                    return _pre_normalize(pin(x, t), "out")
                if m == "spectral" and pre_norm != "none":
                    return _pre_normalize(x, pre_norm)  # the Muon leaves take pre_norm as without sparrow
                return x

            with jax.named_scope("sparrow_start"):
                updates = jax.tree.unflatten(treedef, [start(x, m, t) for (_, x), m, t in zip(flat, modes, targets)])
        if not bucketed:
            updates = jax.tree_util.tree_map_with_path(
                transform_array,
                updates,
                params,
                is_leaf=lambda x: x is None,
            )
        else:
            updates = _bucketed_newton_schulz(updates, params, mesh, steps, muon_eps, coefficient_type,
                                              modes=modes if fused else None)
        if sparrow:
            outs = jax.tree.leaves(updates, is_leaf=lambda x: x is None)

            def finish(o, g, m, t):
                if m == "rowspec" and not fused:
                    return _col_clip(pin(o, t), 1.0)  # RowClip_r after Muon's shape scale: r/s * sqrt(fan_out/fan_in) = 1
                if m == "row":
                    return _pre_normalize(pin(g, t), "out").astype(o.dtype)  # Row(G); the hyperball sets its length
                return o

            with jax.named_scope("sparrow_finish"):
                updates = jax.tree.unflatten(treedef, [finish(o, g, m, t) for o, g, m, t in zip(outs, raw, modes, targets)])
        if normuon_beta2:

            def col_mean_sq(o, p):
                # Pin to the parameter's layout first: the column mean reduces over a possibly sharded axis (#8073).
                t = _target_named_sharding(p)
                o = reshard(o, t) if t is not None else o
                return jnp.mean(jnp.square(o.astype(jnp.float32)), axis=-2, keepdims=True), o

            def new_nu(o, v, p):
                if o is None or not _is_matrix_stack(o):
                    return v
                return normuon_beta2 * v + (1.0 - normuon_beta2) * col_mean_sq(o, p)[0]

            nu = jax.tree.map(new_nu, updates, state.nu, params, is_leaf=lambda x: x is None)

            def normalize(o, v, p):
                if o is None or not _is_matrix_stack(o):
                    return o
                o = col_mean_sq(o, p)[1]
                return (o.astype(jnp.float32) / (jnp.sqrt(v) + normuon_eps)).astype(o.dtype)

            updates = jax.tree.map(normalize, updates, nu, params, is_leaf=lambda x: x is None)
            return updates, ScaleByNorMuonState(buf, nu)
        return updates, ScaleByMuonState(momentum_buffer=buf)

    return optax.GradientTransformation(init_fn, update_fn)


def _muon_shape_scale(shape: tuple[int, ...]) -> float:
    fan_in, fan_out = shape[-2:]
    return math.sqrt(max(1, fan_out / fan_in))


def _to_wide(x: jax.Array) -> jax.Array:
    """Orient the trailing matrix dims wide (rows <= cols), as Newton-Schulz iterates internally."""
    return jnp.swapaxes(x, -1, -2) if x.shape[-2] > x.shape[-1] else x


def _from_wide(result: jax.Array, like: jax.Array) -> jax.Array:
    return jnp.swapaxes(result, -1, -2) if like.shape[-2] > like.shape[-1] else result


_NS_CHUNK_BYTES = 1 << 30


def _largest_divisor_at_most(n: int, limit: int) -> int:
    return max(d for d in range(1, min(n, limit) + 1) if n % d == 0)


def _bucketed_newton_schulz(
    updates, params, mesh, steps: int, eps: float, coefficient_type: CoefficientType, modes: list[str] | None = None
):
    """Muon directions of every 2D/3D/4D leaf, batching same-shaped matrices across leaves.

    Each matrix is oriented wide (the transpose Newton-Schulz applies internally to tall matrices),
    cast to bf16 (its first step), and grouped with every other matrix of the same wide shape: the 2D
    and 3D leaves into one padded stack per shape (``_newtonschulz_padded_stack_sharded``), the 4D
    expert leaves into one expert-sharded batch per shape. The per-matrix math is unchanged.

    ``modes`` (Sparrow, fused; one ``sparrow_mode`` per flattened leaf): ``row`` leaves are returned as given (no
    Newton-Schulz; the caller takes Row(G)); ``rowspec`` leaves get the column pre-norm on the bucket's local copy
    (whole matrices: replicated stacks or expert-sharded batches, so no reduction over a sharded axis) and the column
    clip at 1 after Muon's shape scale before the reshard back. Paths without a local whole-matrix copy (4D leaves
    without expert sharding, oversized stack buckets) pin to the parameter layout first, as the reference does.
    """
    flat, treedef = jax.tree_util.tree_flatten(updates, is_leaf=lambda x: x is None)
    param_leaves = treedef.flatten_up_to(params)
    out = list(flat)
    modes = list(modes) if modes is not None else ["spectral"] * len(flat)
    rowspec = lambda i: modes[i] == "rowspec"

    def pinned(x, i):
        target = _target_named_sharding(param_leaves[i])
        return reshard(x, target) if target is not None else x

    stack_buckets: dict[tuple[int, int], list[int]] = {}
    expert_buckets: dict[tuple[int, int, int], list[int]] = {}
    use_expert_sharding = int(mesh.shape.get("expert", 1)) > 1
    for i, x in enumerate(flat):
        if x is None or not hasattr(x, "ndim") or x.ndim not in (2, 3, 4):
            continue
        if modes[i] == "row":
            continue
        rows, cols = x.shape[-2:]
        key = (min(rows, cols), max(rows, cols))
        if x.ndim == 4 and not use_expert_sharding:
            xin = _pre_normalize(pinned(x, i), "out") if rowspec(i) else x
            res = _newtonschulz_4d_distributed((), xin, steps, eps, coefficient_type) * _muon_shape_scale(x.shape)
            out[i] = _col_clip(pinned(res, i), 1.0) if rowspec(i) else res
        elif x.ndim == 4:
            expert_buckets.setdefault((x.shape[1], *key), []).append(i)
        else:
            stack_buckets.setdefault(key, []).append(i)

    def scatter(indices: list[int], pieces: list[jax.Array], updated: jax.Array, local: bool = False) -> None:
        # local: ``updated`` holds whole matrices on each device, so a rowspec clip reduces locally before the reshard
        offset = 0
        for i, piece in zip(indices, pieces, strict=True):
            x = flat[i]
            part = _from_wide(updated[offset : offset + piece.shape[0]], x).astype(x.dtype)
            offset += piece.shape[0]
            part = part if x.ndim == piece.ndim else part[0]
            if rowspec(i) and local:
                out[i] = pinned(_col_clip(part * _muon_shape_scale(x.shape), 1.0), i)
            elif rowspec(i):
                out[i] = _col_clip(pinned(part, i) * _muon_shape_scale(x.shape), 1.0)
            else:
                out[i] = pinned(part, i) * _muon_shape_scale(x.shape)

    replicated = PartitionSpec(None, None, None)
    def stack_piece(i, x):
        return _to_wide((x if x.ndim == 3 else x[None]).astype(jnp.bfloat16))

    for indices in stack_buckets.values():
        pieces = [stack_piece(i, flat[i]) for i in indices]
        if sum(p.size for p in pieces) * 2 <= _NS_CHUNK_BYTES:
            # Small buckets (the ladder rungs): one replicated stack, one batched Newton-Schulz.
            local = [reshard(p, replicated) for p in pieces]
            local = [_unit_output_columns(p, flat[i].shape) if rowspec(i) else p for p, i in zip(local, indices)]
            stacked = jnp.concatenate(local, axis=0)
            scatter(indices, pieces, _newtonschulz_padded_stack_sharded(stacked, steps, eps, coefficient_type), True)
            continue
        # Large buckets: one leaf at a time, distributed over its layer axis. Concatenating needs every leaf
        # replicated, a full copy of the bucket (18 GiB at hero width) on every device.
        for i, piece in zip(indices, pieces, strict=True):
            if rowspec(i):
                piece = stack_piece(i, _pre_normalize(pinned(flat[i], i), "out"))
            updated = _newtonschulz_padded_stack_sharded(piece, steps, eps, coefficient_type, keep_distributed=True)
            scatter([i], [piece], updated)

    expert_spec = PartitionSpec(None, "expert", None, None)

    def local_syrk(stack):
        local_layers, local_experts, local_d, local_last = stack.shape
        count = local_layers * local_experts
        # Chunk the batch so the Newton-Schulz temporaries (X, X X^T, its square) stay ~_NS_CHUNK_BYTES per operand
        # instead of spanning every expert matrix of every layer at once. Same per-matrix math.
        chunk = _largest_divisor_at_most(count, max(1, _NS_CHUNK_BYTES // (local_d * local_last * 2)))
        matrices = jax.lax.reshape(stack, (count // chunk, chunk, local_d, local_last))
        result = jax.lax.map(lambda m: _newtonschulz_batched_syrk(m, steps, eps, coefficient_type), matrices)
        return jax.lax.reshape(result, stack.shape)

    for indices in expert_buckets.values():
        # expert-sharded: every device holds whole matrices, so the rowspec column norms and clip are local
        pieces = [reshard(_to_wide(flat[i].astype(jnp.bfloat16)), expert_spec) for i in indices]
        pieces = [_unit_output_columns(p, flat[i].shape) if rowspec(i) else p for p, i in zip(pieces, indices)]
        if sum(p.size for p in pieces) * 2 <= _NS_CHUNK_BYTES * jax.device_count():
            stacked = jnp.concatenate(pieces, axis=0)
            run = shard_map(local_syrk, mesh=mesh, in_specs=expert_spec, out_specs=expert_spec, check_vma=False)
            scatter(indices, pieces, run(stacked), True)
            continue
        # Large buckets: one leaf at a time. Concatenating every layer's up and down matrices makes the bf16 input
        # and output stacks (15 GiB each per GPU at hero width) live together; per leaf they are half that.
        for i, piece in zip(indices, pieces, strict=True):
            run = shard_map(local_syrk, mesh=mesh, in_specs=expert_spec, out_specs=expert_spec, check_vma=False)
            scatter([i], [piece], run(piece), True)
    return treedef.unflatten(out)


_POLAR_EXPRESS_RAW = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
    (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
    (1.875, -1.25, 0.375),
)
POLAR_EXPRESS_COEFFICIENTS = [(a / 1.01, b / 1.01**3, c / 1.01**5) for a, b, c in _POLAR_EXPRESS_RAW[:-1]] + [
    _POLAR_EXPRESS_RAW[-1]
]
"""Polar Express (Amsel et al. 2025, arXiv 2505.16932, its Python listing "Polar Express of degree = 5"): the greedy
minimax quintics for l = 1e-3, u = 1, each but the last taken at x / 1.01 (the paper's finite-precision safety
factor). The first ``steps`` are used and the last repeats beyond eight. Full precision; levanter's
``"polar_express"`` table is the same list rounded to four decimals. The paper also divides the input by
1.01 ||X||_F (``_newton_schulz_start``). Five steps give singular values in [0.84, 1.12] for every input
sigma / ||X||_F in [1e-3, 1]; the default "quintic" gives [0.98, 1.03] above 1e-2 but 0.47 at 1e-3."""


def _newton_schulz_coefficients(coefficient_type: CoefficientType, steps: int) -> list[tuple[float, float, float]]:
    """The per-step ``(a, b, c)``, cycling the table; ``"aol"`` must run its four steps exactly once;
    ``"polar_express"`` uses the paper's list, repeating its last (fixed-point) quintic."""
    if coefficient_type == "polar_express":
        return [POLAR_EXPRESS_COEFFICIENTS[min(i, len(POLAR_EXPRESS_COEFFICIENTS) - 1)] for i in range(steps)]
    coeffs = NEWTON_SCHULZ_COEFFICIENTS[coefficient_type]
    if coefficient_type == "aol" and steps != len(coeffs):
        raise ValueError(f"coefficient_type='aol' runs exactly {len(coeffs)} Newton-Schulz steps, got steps={steps}")
    return [coeffs[i % len(coeffs)] for i in range(steps)]


def _newton_schulz_start(X, gram, eps: float, coefficient_type: CoefficientType):
    """Scale wide matrices ``X`` (batched over leading axes) for Newton-Schulz; return them and their Gram.

    The default divides by the Frobenius norm. ``"aol"`` (Turbo-Muon, arXiv 2512.04632) forms
    ``A = X X^T`` first and rescales by ``D^{-1/2}`` with ``D_ii = sum_j |A_ij|`` (Prach & Lampert's AOL,
    which bounds the spectral norm by 1 and moves the matrix toward orthogonal). The rescaled Gram
    ``D^{-1/2} A D^{-1/2}`` feeds the first iteration, so the preconditioner costs no extra matmul.
    """
    if coefficient_type != "aol":
        # Polar Express divides by 1.01 ||X||_F (its listing), the other tables by ||X||_F.
        margin = 1.01 if coefficient_type == "polar_express" else 1.0
        X = X / (jnp.linalg.norm(X, axis=(-2, -1), keepdims=True) * margin + eps)
        return X, gram(X)
    A = gram(X)
    row_sums = jnp.sum(jnp.abs(A.astype(jnp.float32)), axis=-1)
    s = jax.lax.rsqrt(jnp.maximum(row_sums, eps)).astype(X.dtype)
    # The outer product first keeps the rescaled Gram exactly symmetric, as QuACK's symmetric GEMM assumes.
    return X * s[..., :, None], A * (s[..., :, None] * s[..., None, :])


def _zeropower_via_newtonschulz_replicated(
    X: jax.Array,
    steps: int = 5,
    eps: float = 1e-7,
    coefficient_type: CoefficientType = "quintic",
) -> jax.Array:
    """Newton-Schulz on a single matrix, fully replicated across devices.

    Replicates before iterating to avoid sharding ambiguity in the X @ X.T contractions. Runs in
    bf16 to halve all-gather bytes and double matmul throughput; casts back to the param dtype.
    """
    P = PartitionSpec
    assert X.ndim == 2
    orig_dtype = X.dtype
    X = X.astype(jnp.bfloat16)

    coeffs = _newton_schulz_coefficients(coefficient_type, steps)
    has_mesh = not jax.sharding.get_abstract_mesh().empty
    if has_mesh:
        X = reshard(X, P(None, None))

    transpose = X.shape[0] > X.shape[1]
    if transpose:
        X = X.T

    out_sharding = P(None, None) if has_mesh else None

    def gram(M):
        return jnp.einsum("ik,jk->ij", M, M, out_sharding=out_sharding)

    X, A = _newton_schulz_start(X, gram, eps, coefficient_type)
    for i, (a, b, c) in enumerate(coeffs):
        if i:
            A = gram(X)
        B = b * A + c * jnp.einsum("ik,kj->ij", A, A, out_sharding=out_sharding)
        X = a * X + jnp.einsum("ik,kj->ij", B, X, out_sharding=out_sharding)

    if transpose:
        X = X.T
    return X.astype(orig_dtype)


def _zeropower_via_newtonschulz_local(
    X: jax.Array,
    steps: int = 5,
    eps: float = 1e-7,
    coefficient_type: CoefficientType = "quintic",
) -> jax.Array:
    """Run Newton-Schulz on a matrix that is already local to one device."""
    assert X.ndim == 2
    orig_dtype = X.dtype
    X = X.astype(jnp.bfloat16)

    coeffs = _newton_schulz_coefficients(coefficient_type, steps)
    transpose = X.shape[0] > X.shape[1]
    if transpose:
        X = X.T

    def gram(M):
        return jnp.einsum("ik,jk->ij", M, M)

    X, A = _newton_schulz_start(X, gram, eps, coefficient_type)
    for i, (a, b, c) in enumerate(coeffs):
        if i:
            A = gram(X)
        B = b * A + c * jnp.einsum("ik,kj->ij", A, A)
        X = a * X + jnp.einsum("ik,kj->ij", B, X)

    if transpose:
        X = X.T
    return X.astype(orig_dtype)


def _xla_symmetric_gemm(X: jax.Array) -> jax.Array:
    """``X[L, M, K] -> X @ X^T [L, M, M]`` through XLA, f32 accumulation, in ``X``'s dtype (QuACK's contract)."""
    return jnp.einsum("lmk,lnk->lmn", X, X, preferred_element_type=jnp.float32).astype(X.dtype)


def _f32_symmetric_gemm(X: jax.Array) -> jax.Array:
    """``X @ X^T`` in f32 at full precision: the reference iteration of ``GRUG_NS_GRAM=compare``."""
    return jnp.einsum("lmk,lnk->lmn", X, X, precision=jax.lax.Precision.HIGHEST)


NS_GRAM_MODES = ("auto", "xla", "compare")


def ns_gram_mode() -> str:
    """``GRUG_NS_GRAM`` (read at trace time): ``auto`` = QuACK on GPU, XLA elsewhere; ``xla`` = XLA everywhere;
    ``compare`` = train on ``auto``'s update and also form the XLA-path and an all-f32 update from the same input,
    appending their per-slice relative Frobenius differences to ``GRUG_NS_COMPARE_OUT`` (planner q0167's check)."""
    mode = os.environ.get("GRUG_NS_GRAM", "auto")
    if mode not in NS_GRAM_MODES:
        raise ValueError(f"GRUG_NS_GRAM={mode!r}; expected one of {NS_GRAM_MODES}")
    return mode


def _newtonschulz_batched_core(X, steps, eps, coefficient_type, gram, dtype=jnp.bfloat16, precision=None):
    orig_dtype = X.dtype
    X = X.astype(dtype)
    coeffs = _newton_schulz_coefficients(coefficient_type, steps)
    transpose = X.shape[-2] > X.shape[-1]
    if transpose:
        X = jnp.swapaxes(X, -1, -2)

    X, A = _newton_schulz_start(X, gram, eps, coefficient_type)
    for i, (a, b, c) in enumerate(coeffs):
        if i:
            A = gram(X)
        B = b * A + c * gram(A)
        X = a * X + jnp.matmul(B, X, precision=precision)

    if transpose:
        X = jnp.swapaxes(X, -1, -2)
    return X.astype(orig_dtype)


def _relative_frobenius(a: jax.Array, ref: jax.Array) -> jax.Array:
    """Per-slice ``|a - ref|_F / |ref|_F`` over the last two axes, in f32."""
    a, ref = a.astype(jnp.float32), ref.astype(jnp.float32)
    num = jnp.sqrt(jnp.sum(jnp.square(a - ref), axis=(-2, -1)))
    return num / (jnp.sqrt(jnp.sum(jnp.square(ref), axis=(-2, -1))) + 1e-30)


def _record_ns_compare(shape, quack_vs_xla, quack_vs_f32, xla_vs_f32) -> None:
    path = os.environ.get("GRUG_NS_COMPARE_OUT")
    row = {
        "time": time.time(), "shape": list(shape),
        "quack_vs_xla": np.asarray(quack_vs_xla).ravel().tolist(),
        "quack_vs_f32": np.asarray(quack_vs_f32).ravel().tolist(),
        "xla_vs_f32": np.asarray(xla_vs_f32).ravel().tolist(),
    }  # fmt: skip
    if path:
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")
    else:
        print(f"NS_COMPARE {json.dumps(row)}", flush=True)


def _newtonschulz_batched_syrk(
    X: jax.Array,
    steps: int,
    eps: float,
    coefficient_type: CoefficientType,
) -> jax.Array:
    """Run batched Newton-Schulz with QuACK symmetric products (X @ X.T). Off-GPU (TPU, planner q0160) the same product
    goes through XLA: bf16 operands, f32 accumulation and a bf16 result, as QuACK's kernel (CUTLASS is GPU-only).
    ``GRUG_NS_GRAM`` (``ns_gram_mode``) forces the XLA path on GPU or compares the two."""
    mode = ns_gram_mode()
    on_gpu = jax.default_backend() == "gpu"
    if on_gpu and mode != "xla":
        gram = import_module("levanter.grug._moe.quack_symmetric_cute").quack_symmetric_gemm
    else:
        gram = _xla_symmetric_gemm
    out = _newtonschulz_batched_core(X, steps, eps, coefficient_type, gram)
    if mode == "compare":  # off-GPU the trained path is XLA too, so quack_vs_xla is 0 there (CPU unit test)
        xla = _newtonschulz_batched_core(X, steps, eps, coefficient_type, _xla_symmetric_gemm)
        f32 = _newtonschulz_batched_core(
            X, steps, eps, coefficient_type, _f32_symmetric_gemm, dtype=jnp.float32, precision=jax.lax.Precision.HIGHEST
        )
        jax.debug.callback(
            functools.partial(_record_ns_compare, X.shape),
            _relative_frobenius(out, xla), _relative_frobenius(out, f32), _relative_frobenius(xla, f32),
        )  # fmt: skip
    return out


def _newtonschulz_4d_distributed(
    path,
    x: jax.Array,
    steps: int,
    eps: float,
    coefficient_type: CoefficientType,
) -> jax.Array:
    """Run Newton-Schulz on a stacked 4D expert leaf without gathering matrix dims."""

    def local_ns(matrix):
        return _zeropower_via_newtonschulz_local(matrix, steps, eps, coefficient_type)

    mesh = jax.sharding.get_abstract_mesh()
    if mesh.empty:
        return jax.vmap(jax.vmap(local_ns))(x)
    mesh_shape_items = _intra_rack_axes(mesh)
    if not mesh_shape_items:
        return _vmap_on_one_device_mesh(jax.vmap(jax.vmap(local_ns)), x)

    layers, expert_count, d, last = x.shape
    is_w_down = any(getattr(entry, "name", None) == "w_down" for entry in path)
    trailing = ("model", "data") if is_w_down else ("data", "model")
    orig_4d_spec = PartitionSpec(None, "expert", *trailing)

    if int(mesh.shape.get("expert", 1)) > 1:
        distributed_4d_spec = PartitionSpec(None, "expert", None, None)
        x_distributed = reshard(x.astype(jnp.bfloat16), distributed_4d_spec)

        def local_syrk(stack):
            local_layers, local_experts, local_d, local_last = stack.shape
            flat = jax.lax.reshape(stack, (local_layers * local_experts, local_d, local_last))
            updated = _newtonschulz_batched_syrk(flat, steps, eps, coefficient_type)
            return jax.lax.reshape(updated, stack.shape)

        updated_distributed = shard_map(
            local_syrk,
            mesh=mesh,
            in_specs=distributed_4d_spec,
            out_specs=distributed_4d_spec,
            check_vma=False,
        )(x_distributed)
        return reshard(updated_distributed, orig_4d_spec).astype(x.dtype)

    merged = layers * expert_count

    best_axes: tuple[str, ...] = ()
    best_shards = 0
    for mask in range(1, 1 << len(mesh_shape_items)):
        subset = [mesh_shape_items[i] for i in range(len(mesh_shape_items)) if mask & (1 << i)]
        prod = math.prod(size for _, size in subset)
        if merged % prod == 0 and prod > best_shards:
            best_axes = tuple(name for name, _ in subset)
            best_shards = prod
    if not best_axes:
        raise ValueError(
            f"4D NS: no subset of batch mesh axes {dict(mesh.shape)} divides "
            f"merged={merged} (layers={layers} * experts={expert_count}) for "
            f"{jax.tree_util.keystr(path)}."
        )

    intermediate_3d_spec = PartitionSpec(None, *trailing)
    target_3d_spec = (
        PartitionSpec(best_axes[0], None, None) if len(best_axes) == 1 else PartitionSpec(best_axes, None, None)
    )

    x_bf16 = x.astype(jnp.bfloat16)
    x_flat = jax.lax.reshape(x_bf16, (merged, d, last), out_sharding=intermediate_3d_spec)
    x_distributed = reshard(x_flat, target_3d_spec)
    updated_distributed = shard_map(
        lambda stack: _newtonschulz_batched_syrk(stack, steps, eps, coefficient_type),
        mesh=mesh,
        in_specs=target_3d_spec,
        out_specs=target_3d_spec,
        check_vma=False,
    )(x_distributed)
    updated_flat = reshard(updated_distributed, intermediate_3d_spec)
    updated_bf16 = jax.lax.reshape(updated_flat, (layers, expert_count, d, last), out_sharding=orig_4d_spec)
    return updated_bf16.astype(x.dtype)


def _newtonschulz_padded_stack_sharded(
    X: jax.Array,
    steps: int = 5,
    eps: float = 1e-7,
    coefficient_type: CoefficientType = "quintic",
    *,
    target_sharding: NamedSharding | None = None,
    keep_distributed: bool = False,
) -> jax.Array:
    """Distribute a matrix stack over the intra-rack batch axes, zero-padding the leading axis. ``keep_distributed``
    returns the result still sharded over that axis (the caller reshards each leaf to its parameter's layout)."""
    P = PartitionSpec
    assert X.ndim == 3

    def local(matrix):
        return _zeropower_via_newtonschulz_local(matrix, steps, eps, coefficient_type)

    mesh = jax.sharding.get_abstract_mesh()
    if mesh.empty:
        return jax.vmap(local)(X)
    axes = _intra_rack_axes(mesh)
    if not axes:
        return _vmap_on_one_device_mesh(jax.vmap(local), X)

    batch_axis = tuple(name for name, _ in axes)
    batch_shards = math.prod(size for _, size in axes)
    layers = X.shape[0]
    pad = (-layers) % batch_shards

    Xp = jnp.pad(X, ((0, pad), (0, 0), (0, 0))) if pad else X
    Xd = reshard(Xp, P(batch_axis[0], None, None))
    if len(batch_axis) > 1:
        Xd = reshard(Xd, P(batch_axis, None, None))
    updated = jax.vmap(local)(Xd)
    if target_sharding is not None:
        target_spec = target_sharding.spec
        if target_spec and target_spec[0] is not None:
            raise ValueError("padded stack Newton-Schulz requires a replicated parameter layer axis")
        updated = reshard(updated, target_sharding)
        return updated[:layers] if pad else updated
    if keep_distributed:
        if not pad:
            return updated
        # Explicit sharding cannot slice the padded leading axis while it is sharded; move the shards to the rows.
        rows_spec = P(None, batch_axis, None) if X.shape[1] % batch_shards == 0 else P(None, None, None)
        return reshard(updated, rows_spec)[:layers]
    updated = reshard(updated, P(None, None, None))
    return updated[:layers] if pad else updated
