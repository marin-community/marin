"""Run the MXFP8 ReLU^2 expert MLP forward, backward and weight gradients at the run 6 receive-buffer shape with the
Pallas quantizers and with XLA's, on one GPU, and compare the results bit for bit."""

import jax
import jax.numpy as jnp
import numpy as np
from levanter.grug import mxfp8_pallas as mp
from levanter.grug._moe import quack_mxfp8 as qm
from levanter.grug.mxfp8 import mx_quantize_row_blocks, mx_quantize_rows

T, D, F, E = 1808896, 2048, 768, 8
USED = int(T * 0.95)


def dirty_memory():
    """Leave NaN-filled freed buffers in the allocator so outputs land on leftover memory, as in training."""
    junk = [jnp.full((T, D), jnp.nan, jnp.bfloat16) for _ in range(4)]
    jax.block_until_ready(junk)
    del junk


def run(x, w_up, w_down, cu, dy):
    y, res = qm.relu2_expert_mlp_mxfp8_wgrad_fwd(x, w_up, w_down, cu)
    dx, output_dot, wgrad_args = qm.relu2_expert_mlp_mxfp8_backward_parts(res, dy)
    dw_up, dw_down = qm.expert_mlp_mxfp8_token_wgrads(*wgrad_args, out_dtype=dy.dtype)
    return {"y": y, "dx": dx, "dw_up": dw_up, "dw_down": dw_down, "output_dot": output_dot}


def xla_quantizers():
    qm.quantize_rows = mx_quantize_rows
    qm.quantize_rows_and_row_blocks = lambda x, s, c: (mx_quantize_rows(x), mx_quantize_row_blocks(x, s, c))
    qm.quantize_row_blocks = mx_quantize_row_blocks
    qm.requantize_row_blocks = lambda v, e, s, c: mx_quantize_row_blocks(qm.mx_dequantize_rows(v, e, jnp.float32), s, c)


keys = jax.random.split(jax.random.PRNGKey(0), 4)
x = jax.random.normal(keys[0], (T, D), jnp.bfloat16)
dy = jax.random.normal(keys[1], (T, D), jnp.bfloat16)
w_up = (jax.random.normal(keys[2], (E, D, F), jnp.float32) * D**-0.5).astype(jnp.bfloat16)
w_down = (jax.random.normal(keys[3], (E, F, D), jnp.float32) * F**-0.5).astype(jnp.bfloat16)
sizes = np.random.default_rng(0).multinomial(USED, np.ones(E) / E)
cu = jnp.asarray(np.concatenate([[0], np.cumsum(sizes)]), jnp.int32)
print("mp._packed", mp._packed(T, D), "fits", mp._row_blocks_fit(x), flush=True)

dirty_memory()
pallas = jax.device_get(jax.jit(run)(x, w_up, w_down, cu, dy))
xla_quantizers()
dirty_memory()
xla = jax.device_get(jax.jit(run)(x, w_up, w_down, cu, dy))
for name in pallas:
    a, b = np.asarray(pallas[name], np.float32), np.asarray(xla[name], np.float32)
    if name in ("y", "dx"):
        a, b = a[:USED], b[:USED]
    diff = np.abs(a - b)
    print(
        f"{name} {a.shape}: max|diff| {diff.max():.4g}, differing {int((diff > 0).sum())} of {a.size}, "
        f"max|ref| {np.abs(b).max():.4g}",
        flush=True,
    )
