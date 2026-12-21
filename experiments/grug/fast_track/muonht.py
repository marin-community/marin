# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0
"""Fixed-radius Hyperball in Toner's input metric, GB200 s7n.

The model stores W in [input,output] layout. A bank shares one radius per
layer as in Grug MuonH, but has a separate full covariance per expert.
"""

import os
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax
from jax.sharding import PartitionSpec as P, reshard

from experiments.grug.fast_track.radial_muonh import leaf_name, sphere_axes

ENABLED = os.environ.get("MUONHT") in ("proj", "full")
HP = jax.lax.Precision.HIGHEST


def sample(x, n=4096):
    rows = jax.lax.stop_gradient(x).reshape(-1, x.shape[-1])

    # One contiguous strided sample per data shard. Gather only sampled rows.
    def local(y):
        step = max(1, y.shape[0] // (n // 4))
        return y[step // 2 :: step][: n // 4]

    spec = P(("replica_dcn", "data", "expert"), None)
    rows = jax.shard_map(local, in_specs=spec, out_specs=spec, check_vma=False)(reshard(rows, spec))
    return reshard(rows, P(None, None))


def gated(stats, name, module, x):
    if module is not None:
        s = sample(x)
        stats["ht/" + name + ".w_down"] = s
        stats["ht/" + name + ".w_up"] = jax.nn.silu(s @ reshard(module.w_down, P(None, None)))


def routed(stats, x, indices, up):
    # Sorted assignments select up to 64 real tokens per expert. Zero padding
    # is excluded from the denominator. No token gets reassigned.
    n = up.shape[0]
    rows = sample(x)
    ids = sample(indices)
    flat = ids.reshape(-1)
    order = jnp.argsort(flat)
    counts = jnp.bincount(flat, length=n)
    pos = (jnp.cumsum(counts) - counts)[:, None] + jnp.arange(64)
    mask = jnp.arange(64) < counts[:, None]
    gather = order[jnp.minimum(pos, flat.size - 1)] // ids.shape[-1]
    s = jnp.where(mask[..., None], rows[gather], 0)
    spec = P("expert", None, None)
    s = reshard(s, spec)
    stats["ht/mlp.expert_mlp.w_up"] = s
    stats["ht/mlp.expert_mlp.w_down"] = jnp.square(jax.nn.relu(s @ reshard(up, spec)))
    stats["ht/count"] = reshard(jnp.minimum(counts, 64).astype(jnp.float32), P("expert"))


def mm(x, y):
    return jnp.matmul(x, y, precision=HP)


def sym(x):
    return (x + x.swapaxes(-1, -2)) * 0.5


def factor(cov, full):
    """Coupled inverse p-th root iteration using only batched GEMMs.

    Maintain Y=A X^p. The eigenvalues of Y start in (0,1] by Frobenius
    scaling and converge to 1 under y -> y (1+(1-y)/p)^p.
    """
    n = cov.shape[-1]
    eye = jnp.eye(n, dtype=jnp.float32)
    trace = jnp.sum(cov * eye, axis=(-2, -1), keepdims=True)
    a = cov * (n / jnp.maximum(trace, 1e-30)) + 1e-3 * eye
    size = jnp.sqrt(jnp.sum(a * a, axis=(-2, -1), keepdims=True))
    p = 8 if full else 4

    def body(_, pair):
        x, y = pair
        h = eye + (eye - y) / p
        h2 = mm(h, h)
        h4 = mm(h2, h2)
        hp = mm(h4, h4) if full else h4
        return sym(mm(x, h)), sym(mm(y, hp))

    x, y = jax.lax.fori_loop(0, 20, body, (reshard(jnp.broadcast_to(eye, a.shape), layout(a)), a / size))
    return x * size ** (-1.0 / p)


def norm2(x):
    return jnp.sum(x * x, axis=sphere_axes(x), keepdims=True)


def project(z, b, r2):
    """Numerically solve (I+lambda B)W=Z, ||W||^2=r2 for small AIR steps.

    Update the normal B W and intersect its line through Z with the
    sphere. Take the root continuous at lambda=0. A failed solve must
    not silently turn into isotropic projection.
    """
    c = norm2(z) - r2

    def refine(_, w):
        bw = mm(b, w)
        d = jnp.sum(z * bw, axis=sphere_axes(z), keepdims=True)
        lam = c / jnp.maximum(d + jnp.sqrt(d * d - norm2(bw) * c), 1e-30)
        return z - lam * bw

    w = jax.lax.fori_loop(0, 5, refine, z)
    residual = norm2(refine(0, w) - w) / jnp.maximum(r2, 1e-30)
    w = w * jnp.sqrt(r2 / jnp.maximum(norm2(w), 1e-30))
    return jnp.where(residual < 1e-10, w, jnp.nan)


class HTState(NamedTuple):
    momentum: object
    covariance: dict
    radius_sq: dict


def layout(x):
    return P(None, "expert", None, None) if x.ndim == 4 else P(*([None] * x.ndim))


def transformation(config, lr):
    from experiments.grug.fast_track.grugmuon_stacked import _bucketed_newton_schulz
    from experiments.grug.fast_track.optimizer import _match_named_sharding_to_params

    full = config.muonht == "full"

    def init(params):
        c, r = {}, {}
        for path, p in jax.tree_util.tree_leaves_with_path(params):
            key = leaf_name(path)
            c[key] = reshard(jnp.zeros((*p.shape[:-1], p.shape[-2]), jnp.float32), layout(p))
            r[key] = norm2(reshard(p.astype(jnp.float32), layout(p)))
        return HTState(jax.tree.map(jnp.zeros_like, params), c, r)

    def update(grads, state, params, *, ht_inputs, **kwargs):
        buf = jax.tree.map(lambda m, g: config.momentum * m + g, state.momentum, grads)
        momentum = jax.tree.map(lambda m, g: config.momentum * m + g, buf, grads) if config.nesterov else buf
        cov, factors = {}, {}

        def before(path, m):
            key = leaf_name(path)
            x = ht_inputs[key].astype(jnp.float32)
            count = ht_inputs[key.split("mlp.expert_mlp")[0] + "count"][..., None, None] if m.ndim == 4 else x.shape[-2]
            obs = mm(x.swapaxes(-1, -2), x) / jnp.maximum(1.0, count)
            old = state.covariance[key]
            cov[key] = jnp.where(count > 0, 0.938 * old + 0.062 * obs, old)
            f = factors[key] = factor(cov[key], full)
            m = reshard(m, layout(m))
            if not full:
                return m
            b = mm(f, f)
            return mm(mm(b, b), m)

        pre = jax.tree_util.tree_map_with_path(before, momentum)
        dirs = _bucketed_newton_schulz(
            pre,
            params,
            jax.sharding.get_abstract_mesh(),
            config.backend_steps,
            config.muon_epsilon,
            config.coefficient_type,
        )

        def finish(path, p, d):
            key = leaf_name(path)
            f = factors[key]
            b = mm(f, f) if full else f
            p = reshard(p, layout(p)).astype(jnp.float32)
            d = reshard(d, layout(d)).astype(jnp.float32)
            if full:
                d = mm(f, d)
            r2 = state.radius_sq[key]
            z = p - lr * d * jnp.sqrt(r2 / jnp.maximum(norm2(d), 1e-20))
            return project(z, b, r2) - p

        delta = jax.tree_util.tree_map_with_path(finish, params, dirs)
        return _match_named_sharding_to_params(delta, params), HTState(buf, cov, state.radius_sq)

    return optax.GradientTransformationExtraArgs(init, update)
