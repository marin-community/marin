# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Local Triton kernels for the SM100 MXFP8 projections.

An activation tile owns 32 rows of one token block. A weight tile owns
32 rows of one contraction block. The counter always uses the element's
index in the unpadded matrix, independent of the launch grid.
"""

import functools

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plt

from levanter.grug import mxfp8 as mx
from levanter.grug.mxfp8_sr import Operand, RowBlocks, _reference, _supports_triton, _validate_blocks, _validate_seed
from levanter.kernels.pallas.cost_estimate_utils import with_io_bytes_accessed

# Four signed codes arrive in two registers. The next four inputs are
# logical indices. The last four are copies of a scalar seed. A code in
# [-272, 7] can need a draw. Below -272 the 32-bit cutoff is zero.
#
# Compare two pairs at once. Each nonzero byte of 'need' marks one code.
# The loop clears one byte per pass. prmt extracts the corresponding
# 16-bit code and bfi replaces just its byte in the packed output.
# Unsigned PTX shift counts saturate at 32. Of left and right, only the
# shift with the nonnegative count contributes (both agree at d == 32).
_ROUND_FOUR = """
{
    .reg .b32 u0,u1,raw0,raw1,zero,bias,limit,sat0,sat1,fast0,fast1,need,y;
    .reg .u32 idx,flag,pos,selector,a,temp,d,sig,down,left,right,cut,r,s,r0,r1,seed;
    .reg .pred go,high,odd;
    mov.u32 raw0,$1;
    mov.u32 raw1,$2;
    mov.u32 bias,0x01100110;
    mov.u32 limit,0x01180118;
    mov.u32 zero,0;
    add.s16x2 u0,raw0,bias;
    add.s16x2 u1,raw1,bias;
    max.s16x2 fast0,raw0,zero;
    max.s16x2 fast1,raw1,zero;
    min.u16x2 sat0,u0,limit;
    min.u16x2 sat1,u1,limit;
    sub.s16x2 sat0,sat0,limit;
    sub.s16x2 sat1,sat1,limit;
    prmt.b32 y,fast0,fast1,0x6420;
    prmt.b32 need,sat0,sat1,0x7531;
    setp.eq.u32 go,need,0;
    @go bra MX_RETURN;
    mov.u32 seed,$7;
    add.u32 s,seed,0x9e3779b9;
MX_SELECT:
    clz.b32 temp,need;
    shr.u32 pos,temp,3;
    sub.u32 idx,3,pos;
    mad.lo.u32 selector,idx,0x22,0x10;
    prmt.b32 a,raw0,raw1,selector;
    bfe.s32 a,a,0,16;
    and.b32 flag,idx,1;
    setp.ne.u32 odd,flag,0;
    setp.ge.u32 high,idx,2;
    selp.u32 r0,$4,$3,odd;
    selp.u32 r1,$6,$5,odd;
    selp.u32 r,r1,r0,high;
    xor.b32 r,r,seed;
    shr.s32 temp,a,3;
    sub.s32 d,1,temp;
    and.b32 sig,a,7;
    add.s32 sig,sig,8;
    shr.u32 down,sig,d;
    sub.s32 temp,32,d;
    shl.b32 left,sig,temp;
    sub.s32 temp,d,32;
    shr.u32 right,sig,temp;
    or.b32 cut,left,right;

    shr.u32 temp, r, 16;
    xor.b32 r, r, temp;
    mul.lo.u32 r, r, 0x7feb352d;
    shr.u32 temp, r, 15;
    xor.b32 r, r, temp;
    mul.lo.u32 r, r, 0x846ca68b;
    shr.u32 temp, r, 16;
    xor.b32 r, r, temp;
    xor.b32 r,r,s;

    shr.u32 temp, r, 16;
    xor.b32 r, r, temp;
    mul.lo.u32 r, r, 0x7feb352d;
    shr.u32 temp, r, 15;
    xor.b32 r, r, temp;
    mul.lo.u32 r, r, 0x846ca68b;
    shr.u32 temp, r, 16;
    xor.b32 r, r, temp;

    set.lt.u32.u32 temp,r,cut;
    sub.s32 down,down,temp;
    shl.b32 flag,idx,3;
    bfi.b32 y,down,y,flag,8;
    bfi.b32 need,zero,need,flag,8;
    setp.ne.u32 go,need,0;
    @go bra MX_SELECT;
MX_RETURN:
    mov.b32 $0,y;
}
"""


def _reorient(raw, old, index, seed, axis):
    # Every nonzero finite E4M3FN payload is normal in binary16. Reading
    # its exponent and top three fraction bits normalizes subnormals too.
    half = jax.lax.bitcast_convert_type(raw, jnp.float8_e4m3fn).astype(jnp.float16)
    magnitude = (jax.lax.bitcast_convert_type(half, jnp.uint16).astype(jnp.int32) >> 7) & 255
    # 64 accounts for the difference in exponent biases. A power-of-two
    # rescaling moves the extended E4M3 code by eight per exponent.
    code = jnp.where((raw & 127) == 0, -4096, magnitude - 64 + (old << 3))
    maximum = jnp.max(code, axis=axis, keepdims=True)
    # 126 is the last finite code. 127 would require the next exponent.
    scale = jnp.where(maximum == -4096, 127, jnp.maximum(((maximum + 1) >> 3) - 15, 1))
    shifted = (code - (scale << 3)).astype(jnp.int16)
    (packed,) = plt.elementwise_inline_asm(
        _ROUND_FOUR,
        args=[shifted, index.astype(jnp.uint32), jnp.broadcast_to(seed, raw.shape)],
        constraints="=r," + ",".join(["r"] * 10),
        pack=4,
        result_shape_dtypes=[jax.ShapeDtypeStruct(raw.shape, jnp.int8)],
    )
    return (raw & 128) | packed.astype(jnp.uint8), scale.astype(jnp.uint8)


def _quantize(x, axis):
    # 448 = (1 + 96/128) * 2**8. The first BF16 mantissa that
    # requires a larger scale is 97, hence the carry after adding 31.
    magnitude = jax.lax.bitcast_convert_type(x, jnp.uint16).astype(jnp.int32) & 32767
    high = jnp.max(magnitude, axis=axis, keepdims=True)
    scale = jnp.where(high == 0, 127, jnp.maximum(((high + 31) >> 7) - 8, 1))
    inverse = jax.lax.bitcast_convert_type((254 - scale) << 23, jnp.float32)
    values = (x.astype(jnp.float32) * inverse).astype(jnp.float8_e4m3fn)
    return jax.lax.bitcast_convert_type(values, jnp.uint8), scale


def _repeat(scales, n):
    return jnp.broadcast_to(scales.reshape(32, n // 32, 1), (32, n // 32, 32)).reshape(32, n)


def _tile_size(width: int, target: int) -> int:
    while width % target:
        target //= 2
    return target


def _spec(a, b):
    return pl.BlockSpec((a, b), lambda i, j: (i, j))


def _cost(body, inputs, outputs):
    args = jax.tree.map(lambda t: jax.ShapeDtypeStruct(t.shape, t.dtype), inputs)
    return with_io_bytes_accessed(
        pl.estimate_cost(body, *args), kernel_inputs_specs=inputs, kernel_outputs_specs=outputs
    )


def _require_gpu():
    if not _supports_triton():
        raise ValueError("MXFP8 SR Triton kernels require an SM100 or newer NVIDIA GPU")


def _as_e4m3(x):
    return jax.lax.bitcast_convert_type(x, jnp.float8_e4m3fn)


def _reorient_kernel(
    values, scales, key, starts, counts, result, exponents, *, width, tile, weight, ragged, blocked, sr
):
    b, c = pl.program_id(0), pl.program_id(1)
    col = c * tile
    if ragged:
        first = starts[b]
        valid = (jnp.arange(32) < counts[b])[:, None]
        row = first + jnp.arange(32)
        address = (row[:, None], col + jnp.arange(tile)[None, :])
        raw = plt.load(values.at[address], mask=valid, other=jnp.uint8(0))
        sf = col // 32 + jnp.arange(tile // 32)
        if blocked:
            # The token-block id already accounts for expert padding.
            loc = (0, b // 4, sf[None, :] // 4, jnp.arange(32)[:, None], b % 4, sf[None, :] % 4)
        else:
            loc = (row[:, None], sf[None, :])
        old = plt.load(scales.at[loc], mask=valid, other=jnp.uint8(127))
    else:
        row = b * 32 + jnp.arange(32)
        raw, old = values[...], scales[...]
    old = old.astype(jnp.int32) if weight else _repeat(old.astype(jnp.int32), tile)
    if sr:
        index = row[:, None] * width + col + jnp.arange(tile)[None, :]
        quantized, scale = _reorient(raw, old, index, key[0], 1 if weight else 0)
    else:
        # The upstream gradient retains QuACK's deterministic RNE rule.
        x = _as_e4m3(raw).astype(jnp.float32) * jax.lax.bitcast_convert_type(old << 23, jnp.float32)
        scale = mx._e8m0_exponent(jnp.max(jnp.abs(x), axis=0, keepdims=True))
        factor = jax.lax.bitcast_convert_type(scale << 23, jnp.float32)
        quantized = jax.lax.bitcast_convert_type((x / factor).astype(jnp.float8_e4m3fn), jnp.uint8)
    if ragged:
        plt.store(result.at[address], quantized, mask=valid)
    else:
        result[...] = quantized
    exponents[...] = scale.astype(jnp.uint8)


def reorient_local(
    values: jax.Array,
    scales: jax.Array,
    seed: jax.Array | None,
    *,
    weight: bool = False,
    blocks: RowBlocks | None = None,
) -> Operand:
    """Reorient a local operand. The grouped epilogues can supply blocked scale atoms directly.

    A missing seed is reserved for deterministic requantization of the grouped dReLU² gradient.
    """
    _require_gpu()
    rows, width = values.size // values.shape[-1], values.shape[-1]
    blocked = scales.dtype == jnp.float8_e8m0fnu
    ragged = blocks is not None
    sr = seed is not None
    if not sr and not (blocked and ragged):
        raise ValueError("deterministic gradient requantization requires grouped scales")
    if sr:
        _validate_seed(seed)
    tile = _tile_size(width, 32 if weight else (64 if sr else 128))
    warps = 1 if weight else (2 if sr or tile == 128 else 1)
    num_blocks = rows // 32 if blocks is None else blocks[0].size
    if blocked and (
        not ragged or num_blocks % 4 or scales.shape != (1, num_blocks // 4, (width + 127) // 128, 32, 4, 4)
    ):
        raise ValueError(f"wrong blocked scale layout {scales.shape}")
    if blocks is not None:
        _validate_blocks(blocks)
        starts, counts = blocks
        if not num_blocks:
            return jnp.zeros_like(values), jnp.empty((0, width), jnp.uint8)
        v_spec = s_spec = pl.no_block_spec
    else:
        starts = counts = jnp.zeros((1,), jnp.int32)
        v_spec = _spec(32, tile)
        s_spec = _spec(1, tile) if weight else _spec(32, tile // 32)
    raw = jax.lax.bitcast_convert_type(values, jnp.uint8).reshape(rows, width)
    old = jax.lax.bitcast_convert_type(scales, jnp.uint8) if blocked else scales.reshape(-1, scales.shape[-1])
    inputs = [raw, old, jnp.reshape(seed if sr else jnp.uint32(0), (1,)), starts, counts]
    outputs = [
        jax.ShapeDtypeStruct((rows, width), jnp.uint8),
        jax.ShapeDtypeStruct((rows, width // 32) if weight else (num_blocks, width), jnp.uint8),
    ]

    def cost_body(v, s, key, offsets, lengths):
        if blocked:
            # Invert the grouped epilogue's 128-by-4 scale tiles.
            grid = s[0].transpose(0, 3, 2, 1, 4).reshape(num_blocks, 32, -1)
            lane = jnp.arange(32)
            dest = jnp.where(lane < lengths[:, None], offsets[:, None] + lane, rows)
            s = jnp.zeros((rows, width // 32), jnp.uint8).at[dest].set(grid[:, :, : width // 32], mode="drop")
        if not sr:
            return mx.mx_quantize_row_blocks(mx.mx_dequantize_rows(_as_e4m3(v), s, jnp.float32), offsets, lengths)
        return _reference(_as_e4m3(v), s, key[0], weight=weight, blocks=(offsets, lengths) if ragged else None)

    payload, exponents = pl.pallas_call(
        functools.partial(
            _reorient_kernel, width=width, tile=tile, weight=weight, ragged=ragged, blocked=blocked, sr=sr
        ),
        grid=(num_blocks, width // tile),
        in_specs=[v_spec, s_spec, pl.no_block_spec, pl.no_block_spec, pl.no_block_spec],
        out_specs=[v_spec, _spec(32, 1) if weight else _spec(1, tile)],
        out_shape=outputs,
        compiler_params=plt.CompilerParams(num_warps=warps, num_stages=1),
        cost_estimate=_cost(cost_body, inputs, outputs),
        name="mx_reorient_sr" if sr else "mx_reorient_dpre",
    )(*inputs)
    if weight:
        exponents = exponents.reshape(*values.shape[:-1], width // 32)
    return _as_e4m3(payload.reshape(values.shape)), exponents


def _pair_kernel(x, key, starts, counts, fv, fe, bv, be, *, width, tile, weight, ragged, sr):
    b, c = pl.program_id(0), pl.program_id(1)
    col = c * tile + jnp.arange(tile)
    if ragged:
        row = starts[b] + jnp.arange(32)
        valid = (jnp.arange(32) < counts[b])[:, None]
        address = (row[:, None], col[None, :])
        data = plt.load(x.at[address], mask=valid, other=jnp.bfloat16(0))
    else:
        row = b * 32 + jnp.arange(32)
        data = x[...]
    if weight:
        raw, old = _quantize(data, 0)
    else:
        raw, old = _quantize(data.reshape(32, tile // 32, 32), 2)
        raw, old = raw.reshape(32, tile), old.reshape(32, tile // 32)
    if ragged:
        plt.store(fv.at[address], raw, mask=valid)
        # A token block owns one 32-row slice of the grouped GEMM's 128-row atom.
        sf = (c * (tile // 32) + jnp.arange(tile // 32))[None, :]
        loc = (0, b // 4, sf // 4, jnp.arange(32)[:, None], b % 4, sf % 4)
        plt.store(fe.at[loc], jnp.where(valid, old, 0).astype(jnp.uint8))
    else:
        fv[...] = raw
        fe[...] = old.astype(jnp.uint8)
    if sr:
        index = row[:, None] * width + col[None, :]
        if weight:
            shape = (32, tile // 32, 32)
            second, exponents = _reorient(
                raw.reshape(shape), old.reshape(1, tile // 32, 32), index.reshape(shape), key[0], 2
            )
            second, exponents = second.reshape(32, tile), exponents.reshape(32, tile // 32)
        else:
            second, exponents = _reorient(raw, _repeat(old, tile), index, key[0], 0)
    else:
        # The cotangent has no forward encoding. Both projections round
        # directly from the same BF16 input, as in the existing VJP.
        second, exponents = _quantize(data, 0)
    if ragged:
        plt.store(bv.at[address], second, mask=valid)
    else:
        bv[...] = second
    be[...] = exponents.astype(jnp.uint8)


def quantize_pair(
    x: jax.Array,
    seed: jax.Array | None,
    *,
    weight: bool = False,
    blocks: RowBlocks | None = None,
) -> tuple[Operand, Operand]:
    """Read a local BF16 matrix once and emit both contraction orders.

    For a forward operand, re-block its exact quantized bytes in registers.
    Pass None only for an incoming gradient, which uses RNE along both axes.
    Ragged matrices use QuACK's padded token blocks and blocked forward scales.
    """
    _require_gpu()
    ragged = blocks is not None
    sr = seed is not None
    if sr:
        _validate_seed(seed)
    if weight and (ragged or not sr):
        raise ValueError("weight pairs require a seed and a dense matrix")
    if x.ndim != 2 or x.dtype != jnp.bfloat16 or not 0 < x.size < 2**31:
        raise ValueError(f"expected a BF16 matrix with int32 local indices, got {x.shape} {x.dtype}")
    rows, width = x.shape
    if width % 32 or (not ragged and rows % 32):
        raise ValueError(f"expected whole 32-element blocks, got {x.shape}")
    tile = _tile_size(width, 64 if weight else (128 if sr else 256))
    warps = 2 if weight or tile < 128 or (ragged and not sr and tile < 256) else 4
    num_blocks = rows // 32 if blocks is None else blocks[0].size
    v_spec = _spec(32, tile)
    f_spec, b_spec = _spec(32, tile // 32), _spec(1, tile)
    fshape, bshape = (rows, width // 32), (num_blocks, width)
    if weight:
        f_spec, b_spec = b_spec, f_spec
        fshape, bshape = bshape, fshape
    if blocks is None:
        starts = counts = jnp.zeros((1,), jnp.int32)
    else:
        _validate_blocks(blocks)
        if num_blocks == 0 or num_blocks % 4:
            raise ValueError("expected four token blocks per padded scale tile")
        starts, counts = blocks
        v_spec = f_spec = pl.no_block_spec
        fshape = (1, num_blocks // 4, (width + 127) // 128, 32, 4, 4)

    def cost_body(data, key, offsets, lengths):
        first = mx.mx_quantize_cols(data) if weight else mx.mx_quantize_rows(data)
        if sr:
            second = _reference(*first, key[0], weight=weight, blocks=(offsets, lengths) if ragged else None)
        elif ragged:
            second = mx.mx_quantize_row_blocks(data, offsets, lengths)
        else:
            second = mx.mx_quantize_cols(data)
        return first, second

    key = jnp.reshape(seed if sr else jnp.uint32(0), (1,))
    inputs = [x, key, starts, counts]
    outputs = [jax.ShapeDtypeStruct(s, jnp.uint8) for s in (x.shape, fshape, x.shape, bshape)]
    f, s, v, e = pl.pallas_call(
        functools.partial(_pair_kernel, width=width, tile=tile, weight=weight, ragged=ragged, sr=sr),
        grid=(num_blocks, width // tile),
        in_specs=[v_spec, pl.no_block_spec, pl.no_block_spec, pl.no_block_spec],
        out_specs=[v_spec, f_spec, v_spec, b_spec],
        out_shape=outputs,
        compiler_params=plt.CompilerParams(num_warps=warps, num_stages=1),
        cost_estimate=_cost(cost_body, inputs, outputs),
        name="mx_pair_sr" if sr else "mx_pair_grad",
    )(*inputs)
    if ragged:
        if width % 128:
            sf = jnp.arange(s.shape[2])[:, None] * 4 + jnp.arange(4)[None, :]
            s = jnp.where((sf < width // 32)[None, None, :, None, None, :], s, 0)
        s = jax.lax.bitcast_convert_type(s, jnp.float8_e8m0fnu)
    return (_as_e4m3(f), s), (_as_e4m3(v), e)
