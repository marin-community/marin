# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Compare one local MXFP8 forward and backward on SM100.

Run with one visible GPU. Set --experts to time a grouped ReLU² MLP.
The pack benchmark reports useful bytes per second for the two orientations
of a single operand. Its IO bound excludes cache reuse and instruction costs.

    python lib/levanter/scripts/bench/bench_mxfp8_sr.py --rows 131072 --k 512 --n 1024
    python lib/levanter/scripts/bench/bench_mxfp8_sr.py --rows 262144 --k 512 --n 768 --experts 48
"""

import argparse
import json
import os
import statistics
import subprocess
import time

import jax
import jax.numpy as jnp
import numpy as np

from levanter.grug._moe import quack_mxfp8 as mx
from levanter.grug._moe import quack_mxfp8_sr as sr
from levanter.grug.mxfp8 import MX_BLOCK
from levanter.grug.mxfp8_sr_pallas import quantize_pair


def _linear(x, w, g, key, *, stochastic):
    def project(a, b):
        if stochastic:
            return sr.mx_linear_sr(a, b, key, key + 1)
        return mx.mx_linear(a, b, fused_grad_quant=True)

    y, backward = jax.vjp(project, x, w)
    return y, *backward(g)


def _grouped(x, up, down, g, cu, key, *, stochastic):
    if stochastic:
        y, res = sr.relu2_expert_mlp_sr_fwd(x, up, down, cu, key, key + 2)
        dx, dot, args = sr.relu2_expert_mlp_sr_backward_parts(res, g)
    else:
        y, res = mx.relu2_expert_mlp_mxfp8_wgrad_fwd(x, up, down, cu)
        dx, dot, args = mx.relu2_expert_mlp_mxfp8_backward_parts(res, g)
    return y, dx, dot, *mx.expert_mlp_mxfp8_token_wgrads(*args, out_dtype=g.dtype)


def _pack(x, key, *, stochastic):
    return quantize_pair(x, key) if stochastic else mx.quantize_rows_cols(x)


def _measure(fn, args, iters, metadata):
    kernels, results = {}, {}
    args = jax.block_until_ready(args)
    for method in ("nearest", "stochastic"):
        row = dict(metadata, implementation=method, error=None, compile_time=None, steady_state_time=None)
        try:
            start = time.perf_counter()
            compiled = (
                jax.jit(fn, static_argnames=("stochastic",)).lower(*args, stochastic=method == "stochastic").compile()
            )
            row["compile_time"] = time.perf_counter() - start
            kernels[method] = compiled
            for _ in range(5):
                output = jax.block_until_ready(compiled(*args))
            y = output[0][0] if fn is _pack else output[0]
            if method == "nearest":
                baseline = np.asarray(y).view(np.uint8)
            else:
                np.testing.assert_array_equal(np.asarray(y).view(np.uint8), baseline)
        except Exception as exc:
            print(json.dumps(dict(row, error=str(exc))), flush=True)
            raise
        results[method] = row
    timings = {k: [] for k in kernels}
    for i in range(iters):
        for method in list(kernels)[:: 1 if i % 2 == 0 else -1]:
            start = time.perf_counter()
            jax.block_until_ready(kernels[method](*args))
            timings[method].append(time.perf_counter() - start)
    for method, row in results.items():
        elapsed = statistics.median(timings[method])
        row.update(steady_state_time=elapsed, samples=iters)
        if fn is _pack:
            row["useful_tb_per_second"] = args[0].size * (2 + 2 + 2 / MX_BLOCK) / elapsed / 1e12
        print(json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=131072)
    parser.add_argument("--k", type=int, default=512)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--experts", type=int, default=0)
    parser.add_argument("--iters", type=int, default=60)
    args = parser.parse_args()
    t, k, n, e = args.rows, args.k, args.n, args.experts
    (device,) = jax.devices()
    revision = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    info = dict(
        shape=[t, k, n, e],
        dtype="bfloat16",
        backend=device.platform,
        device_type=device.device_kind,
        device_count=1,
        block_sizes={"mx": MX_BLOCK},
        git_sha=revision.stdout.strip() or None,
        xla_flags=os.getenv("XLA_FLAGS", ""),
        backend_env={"jax": jax.__version__},
    )

    def sample(seed, shape, scale=1.0):
        return jax.random.normal(jax.random.key(seed), shape, jnp.bfloat16) * scale

    with jax.set_mesh(jax.make_mesh((1,), ("data",), axis_types=(jax.sharding.AxisType.Explicit,))):
        key = jnp.uint32(815)
        x = sample(0, (t, k))
        _measure(_pack, (x, key), args.iters, dict(info, kernel="pack", shape=[t, k]))
        if e:
            cu = jnp.asarray(np.linspace(0, t, e + 1, dtype=np.int32))
            grouped = (x, sample(1, (e, k, n), k**-0.5), sample(2, (e, n, k), n**-0.5), sample(3, (t, k)), cu, key)
            _measure(_grouped, grouped, args.iters, dict(info, kernel="grouped"))
        else:
            dense = (x, sample(1, (k, n), k**-0.5), sample(2, (t, n)), key)
            _measure(_linear, dense, args.iters, dict(info, kernel="linear"))


if __name__ == "__main__":
    main()
