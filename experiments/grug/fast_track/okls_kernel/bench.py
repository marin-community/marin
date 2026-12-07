# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Standalone OKLS benchmark (JAX + optax only): the time of one OKLS direction update over a set of matrix leaves,
a per-leaf baseline against this package's batched, device-spread transform.

    python -m okls_kernel.bench --shapes d512 --iters 20            # on every local GPU
    python -m okls_kernel.bench --shapes 2x384x256x384,30@512x512     # count@shape; 4D = expert bank

Modes:
- ``per_leaf``: the straightforward structure: every leaf on its own, every device computing every leaf (expert
  banks excepted: they are sharded over the devices, as any multi-GPU port must). Same math as ``bucketed``.
- ``bucketed``: ``okls_directions`` (shape buckets, replicated buckets spread over the devices).
Each mode is timed after 3 warm-up calls; ``--mm`` and ``--refresh-every`` pass through to the bucketed mode.
"""

from __future__ import annotations

import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import shard_map
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

from .cans import cans_inv_sqrt
from .core import Factors, okls_update
from .transform import okls_directions

# The hidden matrix leaves of a 6-layer mixture-of-experts language model with width 512 (2 MLA + 4 KDA attention
# layers, 384 experts of 256 x 384): the README's benchmark. The leading 4D leaves are expert banks (layer, expert, m, n).
D512 = (
    [(2, 384, 256, 384), (2, 384, 384, 256), (4, 384, 256, 384), (4, 384, 384, 256)]
    + [(2, 512, 512)] * 5 + [(4, 512, 512)] * 5
    + [(2, 512, 384), (2, 384, 512)] * 2 + [(4, 512, 384), (4, 384, 512)] * 2
    + [(2, 512, 256), (2, 256, 512), (4, 512, 256), (4, 256, 512)]
    + [(2, 512, 128), (2, 128, 512)] * 2 + [(4, 512, 128), (4, 128, 512)] * 3 + [(512, 128), (128, 512)] * 2
)
SHAPES = {"d512": D512}


def parse_shapes(arg: str) -> list[tuple]:
    if arg in SHAPES:
        return SHAPES[arg]
    out = []
    for item in arg.split(","):
        count, _, shape = item.partition("@") if "@" in item else ("1", "", item)
        out += [tuple(int(d) for d in shape.split("x"))] * int(count)
    return out


def per_leaf(*, beta1, beta2, eps, expert_axis="expert") -> optax.GradientTransformation:
    """The per-leaf baseline (see module docstring)."""

    def init(params):
        def one(p):
            *b, m, n = p.shape
            z = lambda d: jnp.zeros((*b, d, d), jnp.float32)  # noqa: E731
            return jnp.zeros(p.shape, jnp.float32), Factors(z(m), z(n), z(m), z(n))

        return jnp.zeros([], jnp.int32), [one(p) for p in jax.tree.leaves(params)]

    def update(updates, state, params=None):
        count, leaves = state
        count = count + 1
        mesh = jax.sharding.get_abstract_mesh()
        out, new = [], []
        for g, (mom, f) in zip(jax.tree.leaves(updates), leaves, strict=True):
            def run(c, gg, mm, ff):
                shape = gg.shape
                flat = lambda x: x.reshape((-1, *x.shape[-2:]))  # noqa: E731
                d, mo, fo = okls_update(c, flat(gg), flat(mm), Factors(*(flat(x) for x in ff)), beta1=beta1,
                                        beta2=beta2, eps=eps, root=cans_inv_sqrt)
                return (d.reshape(shape), mo.reshape(shape),
                        Factors(*(x.reshape(y.shape) for x, y in zip(fo, ff, strict=True))))

            if g.ndim == 4 and not mesh.empty and expert_axis in mesh.shape:
                spec = PartitionSpec(None, expert_axis, None, None)
                # inputs may arrive in any sharding (e.g. replicated after a jit); shard_map needs exactly ``spec``
                g, mom, f = jax.tree.map(lambda x: jax.sharding.reshard(x, spec), (g, mom, f))
                d, mo, fo = shard_map(run, mesh=mesh, in_specs=(PartitionSpec(), spec, spec, Factors(*[spec] * 4)),
                                      out_specs=(spec, spec, Factors(*[spec] * 4)), check_vma=False)(count, g, mom, f)
            else:
                d, mo, fo = run(count, g, mom, f)
            out.append(d)
            new.append((mo, fo))
        return jax.tree.unflatten(jax.tree.structure(updates), out), (count, new)

    return optax.GradientTransformation(init, update)


def bench(shapes, mode: str, iters: int, **kw) -> dict:
    devices = np.asarray(jax.devices())
    mesh = Mesh(devices.reshape((len(devices),)), ("expert",), axis_types=(AxisType.Explicit,))
    with jax.set_mesh(mesh):
        def put(x):
            spec = PartitionSpec(None, "expert", None, None) if x.ndim == 4 else PartitionSpec(*[None] * x.ndim)
            return jax.device_put(x, NamedSharding(mesh, spec))

        keys = jax.random.split(jax.random.key(0), len(shapes))
        grads = [put(1e-3 * jax.random.normal(k, s, jnp.float32)) for k, s in zip(keys, shapes, strict=True)]
        if mode == "per_leaf":
            tx = per_leaf(beta1=kw["beta1"], beta2=kw["beta2"], eps=kw["eps"])
        else:
            tx = okls_directions(beta1=kw["beta1"], beta2=kw["beta2"], eps=kw["eps"], mm=kw["mm"],
                                 refresh_every=kw["refresh_every"], expert_axis="expert", exclude_axes=())
        state = jax.jit(tx.init)(grads)
        update = jax.jit(tx.update)
        t0 = time.perf_counter()
        out, state = update(grads, state, grads)
        jax.block_until_ready(out)
        first = time.perf_counter() - t0
        for _ in range(2):
            out, state = update(grads, state, grads)
        jax.block_until_ready((out, state))
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            out, state = update(grads, state, grads)
            jax.block_until_ready((out, state))
            times.append(time.perf_counter() - t0)
        finite = all(bool(jnp.all(jnp.isfinite(x))) for x in out)
    times.sort()
    return {"mode": mode, "devices": len(devices), "device_kind": devices[0].device_kind, "matrices": int(
        sum(np.prod(s[:-2]) for s in shapes)), "first_call_s": first, "ms_median": 1e3 * times[len(times) // 2],
        "ms_min": 1e3 * times[0], "finite": finite, **{k: v for k, v in kw.items() if k in ("mm", "refresh_every")}}


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--shapes", default="d512")
    p.add_argument("--modes", default="per_leaf,bucketed")
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--mm", default="highest")
    p.add_argument("--refresh-every", type=int, default=1)
    a = p.parse_args(argv)
    kw = dict(beta1=0.9684, beta2=0.9482, eps=1e-9, mm=a.mm, refresh_every=a.refresh_every)
    for mode in a.modes.split(","):
        print(json.dumps(bench(parse_shapes(a.shapes), mode, a.iters, **kw)), flush=True)


if __name__ == "__main__":
    main()
