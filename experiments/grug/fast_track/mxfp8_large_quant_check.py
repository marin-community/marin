"""Bit-identity (every row, on dirty memory) and timing of the Pallas MXFP8 quantizers against XLA's at the run 6
receive-buffer shape (over 2^31 elements), on one GPU."""

import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from levanter.grug import mxfp8_pallas as mp
from levanter.grug._moe.quack_mxfp8 import token_scale_blocks
from levanter.grug.mxfp8 import mx_dequantize_rows, mx_quantize_row_blocks, mx_quantize_rows

T, K, E = (int(v) for v in (sys.argv[1:4] if len(sys.argv) > 3 else (1808896, 2048, 7)))


def dirty_memory():
    """Leave NaN-filled freed buffers in the allocator so outputs land on leftover memory, as in training."""
    junk = [jnp.full((T, K), jnp.nan, jnp.bfloat16) for _ in range(3)]
    jax.block_until_ready(junk)
    del junk


def timed(name, fn, *args):
    dirty_memory()
    out = jax.block_until_ready(fn(*args))
    t0 = time.perf_counter()
    for _ in range(5):
        out = jax.block_until_ready(fn(*args))
    print(f"{name}: {(time.perf_counter() - t0) / 5 * 1e3:.2f} ms", flush=True)
    return out


def same(name, a, b, rows):
    a, b = np.asarray(jax.device_get(a)), np.asarray(jax.device_get(b))
    if rows is not None:
        a, b = a[:rows], b[:rows]
    a = a.view(np.uint8) if a.dtype.itemsize == 1 else a
    b = b.view(np.uint8) if b.dtype.itemsize == 1 else b
    bad = int((a != b).sum())
    print(f"  {name}: {'IDENTICAL' if bad == 0 else f'{bad} MISMATCHES of {a.size}'}", flush=True)
    return bad == 0


key = jax.random.PRNGKey(0)
x = (jax.random.normal(key, (T, K), jnp.float32) * jnp.exp(jax.random.normal(jax.random.PRNGKey(1), (T, 1)))).astype(
    jnp.bfloat16
)
sizes = np.random.default_rng(0).multinomial(int(T * 0.95), np.ones(E) / E)
cu = jnp.asarray(np.concatenate([[0], np.cumsum(sizes)]), jnp.int32)
used = int(cu[-1])
starts, counts = jax.jit(token_scale_blocks, static_argnums=1)(cu, T)
print(f"x {x.shape} {x.size / 2**31:.2f}x 2^31 elements, used rows {used}, blocks {starts.shape[0]}", flush=True)
ok = True

ref_rows = timed("xla rows", jax.jit(mx_quantize_rows), x)
pal_rows = timed("pallas rows", jax.jit(mp.mx_quantize_rows_pallas), x)
ok &= same("rows values", ref_rows[0], pal_rows[0], None) & same("rows exponents", ref_rows[1], pal_rows[1], None)

ref_blocks = timed("xla row_blocks", jax.jit(mx_quantize_row_blocks), x, starts, counts)
pal_both = timed("pallas rows+row_blocks", jax.jit(mp.mx_quantize_rows_and_row_blocks_pallas), x, starts, counts)
ok &= same("row_blocks values (all rows)", ref_blocks[0], pal_both[1][0], None)
ok &= same("row_blocks exponents", ref_blocks[1], pal_both[1][1], None)
ok &= same("fused rows values", ref_rows[0], pal_both[0][0], used)
ok &= same("fused rows exponents", ref_rows[1], pal_both[0][1], used)

requant_ref = timed(
    "xla requantize",
    jax.jit(lambda v, e, s, c: mx_quantize_row_blocks(mx_dequantize_rows(v, e, jnp.float32), s, c)),
    ref_rows[0],
    ref_rows[1],
    starts,
    counts,
)
requant_pal = timed(
    "pallas requantize", jax.jit(mp.mx_requantize_row_blocks_pallas), ref_rows[0], ref_rows[1], starts, counts
)
ok &= same("requant values (all rows)", requant_ref[0], requant_pal[0], None) & same(
    "requant exponents", requant_ref[1], requant_pal[1], None
)
print("ALL IDENTICAL" if ok else "SOME MISMATCH", flush=True)
