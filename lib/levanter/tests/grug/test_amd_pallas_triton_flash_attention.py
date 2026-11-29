# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from haliax.jax_utils import gpu_family
from jax import lax
from jax.sharding import AbstractMesh, AxisType, Mesh, NamedSharding, reshard, use_abstract_mesh
from jax.sharding import PartitionSpec as P

from levanter.grug.attention import (
    AttentionMask,
    _amd_pallas_triton_flash,
    attention,
    fa4_cute_segment_bounds,
    reference_attention,
)
from levanter.grug.attention._amd_pallas_triton_flash import (
    TritonFlashBlockSizes,
    pallas_triton_flash_attention,
    pallas_triton_flash_supported,
)
from levanter.testing.devices import use_test_devices

# On a GPU the kernels compile through Triton; elsewhere they run in the Pallas interpreter.
INTERPRET = jax.default_backend() != "gpu"
SEQ_LEN = 256
# Small tiles so the short test sequence still crosses masked, unmasked and skipped key blocks.
SMALL_BLOCKS = TritonFlashBlockSizes(
    block_q=32, block_k=16, block_q_dq=32, block_k_dq=16, block_q_dkv=16, block_k_dkv=32
)
# Rows 0-89 are one document, 90-199 another, 200-255 padding (segment -1, its own run).
SEGMENTS = jnp.concatenate([jnp.zeros(90), jnp.ones(110), -jnp.ones(56)]).astype(jnp.int32)

MASKS = {
    "causal": AttentionMask.causal(),
    "window": AttentionMask.causal(sliding_window=40),
    "window_segments": AttentionMask.causal(sliding_window=40).with_segment_ids(
        jnp.stack([SEGMENTS, jnp.roll(SEGMENTS, 37).at[:37].set(0)])
    ),
}


def _qkv(dtype, num_q_heads=8, num_kv_heads=2):
    """Two sequences of query heads sharing KV heads, head_dim 64."""
    kq, kk, kv = jax.random.split(jax.random.key(0), 3)
    q = jax.random.normal(kq, (2, SEQ_LEN, num_q_heads, 64), jnp.float32).astype(dtype)
    k = jax.random.normal(kk, (2, SEQ_LEN, num_kv_heads, 64), jnp.float32).astype(dtype)
    v = jax.random.normal(kv, (2, SEQ_LEN, num_kv_heads, 64), jnp.float32).astype(dtype)
    return q, k, v


@pytest.fixture(autouse=True)
def _interpreter_matmul_precision():
    """Run interpreted kernels at full f32 precision; TPU's default runs f32 matmuls in bf16 passes."""
    if not INTERPRET:
        yield
        return
    with jax.default_matmul_precision("highest"):
        yield


def _reference(q, k, v, mask):
    """f32 reference on the same (possibly bf16-rounded) inputs."""
    with jax.default_matmul_precision("highest"):
        f32 = [x.astype(jnp.float32) for x in (q, k, v)]
        return reference_attention(*f32, mask, logits_dtype=jnp.float32)


def _flash(q, k, v, mask):
    return pallas_triton_flash_attention(q, k, v, mask, block_sizes=SMALL_BLOCKS, interpret=INTERPRET)


def _f32_dots_use_tf32() -> bool:
    """Whether Triton runs the kernels' default-precision f32 dots in TF32: on NVIDIA GPUs and gfx942 (MI300X, MI325X)."""
    device = jax.devices()[0]
    if device.platform != "gpu":
        return False
    # ROCm reports the gfx architecture name as the compute capability, CUDA a version number.
    return device.compute_capability == "gfx942" or not str(device.compute_capability).startswith("gfx")


# Worst cases measured on MI350X and in the CPU interpreter: 9e-7 in f32, and 3.5e-3 in bf16, where P and dS are
# rounded to bf16 before their matmuls as in every flash kernel.
TOLERANCE = {jnp.float32: 1e-4, jnp.bfloat16: 1e-2}


def _assert_gradients_match(actual, expected, *, tol):
    for name, want, got in zip("qkv", expected, actual, strict=True):
        want = np.asarray(want, np.float32)
        got = np.asarray(got, np.float32)
        # Gradients of K/V sum over a GQA group and many queries, so compare relative to their scale.
        scale = max(1.0, float(np.max(np.abs(want))))
        np.testing.assert_allclose(got / scale, want / scale, atol=tol, rtol=tol, err_msg=f"d{name}")


# Every mask at 8 query heads per 2 KV heads, then GQA ratios 1, 2, 3, 6 and 8 under the causal and windowed masks.
# The dK/dV kernel accumulates each KV head over its whole query-head group, whatever the group size.
CASES = [
    *((dtype, mask_name, 8, 2) for dtype in (jnp.float32, jnp.bfloat16) for mask_name in MASKS),
    *(
        (jnp.bfloat16, mask_name, num_q_heads, num_kv_heads)
        for mask_name in ("causal", "window")
        for num_q_heads, num_kv_heads in ((2, 2), (4, 2), (6, 2), (6, 1), (8, 1))
    ),
]


@pytest.mark.parametrize("dtype,mask_name,num_q_heads,num_kv_heads", CASES)
def test_flash_attention_forward_matches_reference(dtype, mask_name, num_q_heads, num_kv_heads):
    if dtype == jnp.float32 and _f32_dots_use_tf32():
        # About 2.7e-3 off on MI300X.
        pytest.skip("f32 Triton dots use TF32 on NVIDIA and gfx942")
    q, k, v = _qkv(dtype, num_q_heads, num_kv_heads)
    mask = MASKS[mask_name]
    actual = _flash(q, k, v, mask)
    expected = _reference(q, k, v, mask)
    assert actual.dtype == dtype
    tol = TOLERANCE[dtype]
    np.testing.assert_allclose(np.asarray(actual, np.float32), np.asarray(expected), atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype,mask_name,num_q_heads,num_kv_heads", CASES)
def test_flash_attention_gradients_match_reference(dtype, mask_name, num_q_heads, num_kv_heads):
    if dtype == jnp.float32 and _f32_dots_use_tf32():
        # About 2.7e-3 off on MI300X.
        pytest.skip("f32 Triton dots use TF32 on NVIDIA and gfx942")
    q, k, v = _qkv(dtype, num_q_heads, num_kv_heads)
    mask = MASKS[mask_name]
    cotangent = jax.random.normal(jax.random.key(1), q.shape, jnp.float32)

    def loss(attend, q, k, v):
        return jnp.sum(attend(q, k, v, mask).astype(jnp.float32) * cotangent)

    expected = jax.grad(lambda *a: loss(_reference, *a), argnums=(0, 1, 2))(q, k, v)
    actual = jax.grad(lambda *a: loss(_flash, *a), argnums=(0, 1, 2))(q, k, v)
    _assert_gradients_match(actual, expected, tol=TOLERANCE[dtype])


def test_flash_attention_batch_sharded_mesh_keeps_output_and_gradient_sharding():
    mesh = AbstractMesh(axis_sizes=(2,), axis_names=("data",), axis_types=(AxisType.Explicit,))
    sharding = NamedSharding(mesh, P("data", None, None, None))
    q = jax.ShapeDtypeStruct((4, SEQ_LEN, 8, 64), jnp.bfloat16, sharding=sharding)
    kv = jax.ShapeDtypeStruct((4, SEQ_LEN, 2, 64), jnp.bfloat16, sharding=sharding)
    mask = AttentionMask.causal(sliding_window=40)

    def attend(q, k, v):
        return pallas_triton_flash_attention(q, k, v, mask, block_sizes=SMALL_BLOCKS, interpret=True)

    def loss(q, k, v):
        return jnp.sum(attend(q, k, v).astype(jnp.float32))

    with use_abstract_mesh(mesh):
        output = jax.eval_shape(attend, q, kv, kv)
        grads = jax.eval_shape(jax.grad(loss, argnums=(0, 1, 2)), q, kv, kv)
    assert output.sharding == sharding
    assert [g.sharding for g in grads] == [sharding] * 3


def test_flash_attention_on_single_device_grug_mesh_matches_reference():
    # A one-device Grug mesh keeps its length-1 axes, so every spec names mesh axes that partition nothing.
    names = ("replica_dcn", "data", "expert", "context", "model")
    mesh = Mesh(np.asarray(jax.devices()[:1]).reshape((1,) * 5), names, axis_types=(AxisType.Explicit,) * 5)
    batch_axes = ("replica_dcn", "data", "expert")
    q, k, v = _qkv(jnp.bfloat16)
    mask = MASKS["window_segments"]
    cotangent = jax.random.normal(jax.random.key(1), q.shape, jnp.float32)
    expected = _reference(q, k, v, mask)
    expected_grads = jax.grad(lambda *a: jnp.sum(_reference(*a, mask) * cotangent), argnums=(0, 1, 2))(q, k, v)

    with jax.set_mesh(mesh):
        sharding = NamedSharding(mesh, P(batch_axes, None, "model", None))
        q, k, v, cotangent = (jax.device_put(x, sharding) for x in (q, k, v, cotangent))
        ids = jax.device_put(mask.segment_ids[0], NamedSharding(mesh, P(batch_axes, None)))
        # Separate q and kv arrays, as a batch from the data loader carries them.
        sharded_mask = AttentionMask.causal(sliding_window=mask.sliding_window).with_segment_ids(ids, jnp.copy(ids))

        def loss(q, k, v):
            return jnp.sum(_flash(q, k, v, sharded_mask).astype(jnp.float32) * cotangent)

        actual = jax.jit(_flash)(q, k, v, sharded_mask)
        actual_grads = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(q, k, v)

    assert actual.sharding.spec == sharding.spec
    tol = TOLERANCE[jnp.bfloat16]
    np.testing.assert_allclose(np.asarray(actual, np.float32), np.asarray(expected), atol=tol, rtol=tol)
    _assert_gradients_match(actual_grads, expected_grads, tol=tol)


# Runs on a 2x2 data/model mesh, first through segment IDs, then as the moe_hero_ep layer scan: bounds for the full
# causal and the windowed layers are computed once outside the scan and sharded over the batch, and each layer
# selects its bounds with jnp.where on a scanned flag. Every layer attends the same q/k/v, so the reference sums each
# layer's attention under its own mask.
@pytest.mark.multidevice
def test_flash_attention_sharded_over_batch_and_heads_matches_reference():
    with use_test_devices(4) as devices:
        blocks = TritonFlashBlockSizes(
            block_q=32, block_k=16, block_q_dq=32, block_k_dq=16, block_q_dkv=16, block_k_dkv=32
        )
        window = 40
        segments = np.concatenate([np.zeros(50), np.ones(60), -np.ones(18)]).astype(np.int32)
        rolled = np.roll(segments, 20)
        # Segment IDs may repeat a document after a gap: here segment 1 also covers the first two rows.
        packed = jnp.asarray(np.stack([segments, rolled] * 2))
        # Precomputed bounds need each segment ID to be one contiguous run.
        rolled[:20] = 0
        contiguous = jnp.asarray(np.stack([segments, rolled] * 2))
        kq, kk, kv, kc = jax.random.split(jax.random.key(0), 4)
        q = jax.random.normal(kq, (4, 128, 8, 32))
        k = jax.random.normal(kk, (4, 128, 2, 32))
        v = jax.random.normal(kv, (4, 128, 2, 32))
        cotangents = jax.random.normal(kc, (3, *q.shape))

        mesh = Mesh(np.asarray(devices).reshape(2, 2), ("data", "model"), axis_types=(AxisType.Explicit,) * 2)
        sharding = NamedSharding(mesh, P("data", None, "model", None))

        def flash(q, k, v, mask):
            return pallas_triton_flash_attention(q, k, v, mask, block_sizes=blocks, interpret=True)

        def segment_id_loss(q, k, v, segment_ids, cotangents):
            # Separate q and kv arrays, as a batch from the data loader carries them.
            mask = AttentionMask.causal(sliding_window=window).with_segment_ids(segment_ids, jnp.copy(segment_ids))
            return jnp.sum(flash(q, k, v, mask) * cotangents[0])

        def scanned_bounds_loss(q, k, v, segment_ids, cotangents):
            mask = AttentionMask.causal().with_segment_ids(segment_ids, jnp.copy(segment_ids))
            long_lower, valid = fa4_cute_segment_bounds(mask, batch_size=4, seq_len=128, sliding_window=None)
            short_lower, _ = fa4_cute_segment_bounds(mask, batch_size=4, seq_len=128, sliding_window=window)
            bounds_spec = P("data", None)
            long_lower, short_lower, valid = (reshard(x, bounds_spec) for x in (long_lower, short_lower, valid))

            def layer(total, scan_inputs):
                layer_long, cotangent = scan_inputs
                layer_mask = mask.with_fa4_bounds(jnp.where(layer_long, long_lower, short_lower), valid)
                return total + jnp.sum(flash(q, k, v, layer_mask) * cotangent), None

            use_long = jnp.asarray([False, True, False])
            total, _ = lax.scan(layer, jnp.zeros((), jnp.float32), (use_long, cotangents))
            return total

        def check(flash_loss, segment_ids, layer_windows, cotangents):
            def reference_loss(q, k, v):
                total = 0.0
                for layer_window, cotangent in zip(layer_windows, cotangents):
                    mask = AttentionMask.causal(sliding_window=layer_window).with_segment_ids(segment_ids)
                    total += jnp.sum(reference_attention(q, k, v, mask, logits_dtype=jnp.float32) * cotangent)
                return total

            with jax.default_matmul_precision("highest"):
                expected_loss, expected_grads = jax.value_and_grad(reference_loss, argnums=(0, 1, 2))(q, k, v)
            with jax.set_mesh(mesh), jax.default_matmul_precision("highest"):
                args = [jax.device_put(x, sharding) for x in (q, k, v)]
                args.append(jax.device_put(segment_ids, NamedSharding(mesh, P("data", None))))
                args.append(jax.device_put(cotangents, NamedSharding(mesh, P(None, "data", None, "model", None))))
                actual_loss, grads = jax.jit(jax.value_and_grad(flash_loss, argnums=(0, 1, 2)))(*args)

            assert all(g.sharding.spec == sharding.spec for g in grads)
            np.testing.assert_allclose(np.asarray(actual_loss), np.asarray(expected_loss), atol=1e-3, rtol=1e-5)
            _assert_gradients_match(grads, expected_grads, tol=TOLERANCE[jnp.float32])

        check(segment_id_loss, packed, [window], cotangents[:1])
        # Padding queries attend only to themselves under precomputed bounds, so they get no cotangent.
        bounds_cotangents = jnp.where((contiguous >= 0)[:, :, None, None], cotangents, 0.0)
        check(scanned_bounds_loss, contiguous, [window, None, window], bounds_cotangents)


def _zero_padding_rows(x, segment_ids):
    """Zero the rows of padding queries, which attend only to themselves under precomputed bounds."""
    return jnp.where((segment_ids >= 0)[:, :, None, None], x, 0.0)


@pytest.mark.skipif(INTERPRET, reason="production tiles and shapes are too slow for the Pallas interpreter")
@pytest.mark.parametrize("num_q_heads,num_kv_heads", [(8, 2), (6, 1)])
def test_flash_attention_bf16_default_tiles_at_production_shape_matches_reference(num_q_heads, num_kv_heads):
    # The only test that compiles the default tile sizes a training run uses, at moe_hero_ep's sequence length,
    # window and head size, and with the 6:1 head grouping of the Snowball d768 ladder rung. It passes the mask as
    # moe_hero_ep does, with precomputed bounds.
    seq_len, window = 4096, 2048
    kq, kk, kv, kc = jax.random.split(jax.random.key(0), 4)
    q = jax.random.normal(kq, (2, seq_len, num_q_heads, 128), jnp.float32).astype(jnp.bfloat16)
    k = jax.random.normal(kk, (2, seq_len, num_kv_heads, 128), jnp.float32).astype(jnp.bfloat16)
    v = jax.random.normal(kv, (2, seq_len, num_kv_heads, 128), jnp.float32).astype(jnp.bfloat16)
    segments = jnp.concatenate([jnp.zeros(1500), jnp.ones(2300), -jnp.ones(296)]).astype(jnp.int32)
    segment_ids = jnp.stack([segments, jnp.roll(segments, 700).at[:700].set(0)])
    reference_mask = AttentionMask.causal(sliding_window=window).with_segment_ids(segment_ids)
    lower, valid = fa4_cute_segment_bounds(reference_mask, batch_size=2, seq_len=seq_len, sliding_window=window)
    bounds_mask = AttentionMask.causal().with_segment_ids(segment_ids).with_fa4_bounds(lower, valid)
    cotangent = _zero_padding_rows(jax.random.normal(kc, q.shape, jnp.float32), segment_ids)

    def flash(q, k, v):
        return pallas_triton_flash_attention(q, k, v, bounds_mask)

    def loss(attend, q, k, v):
        return jnp.sum(attend(q, k, v).astype(jnp.float32) * cotangent)

    def reference(q, k, v):
        return _reference(q, k, v, reference_mask)

    actual = _zero_padding_rows(jax.jit(flash)(q, k, v).astype(jnp.float32), segment_ids)
    expected = _zero_padding_rows(reference(q, k, v), segment_ids)
    tol = TOLERANCE[jnp.bfloat16]
    np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=tol, rtol=tol)
    actual_grads = jax.jit(jax.grad(lambda *a: loss(flash, *a), argnums=(0, 1, 2)))(q, k, v)
    expected_grads = jax.grad(lambda *a: loss(reference, *a), argnums=(0, 1, 2))(q, k, v)
    _assert_gradients_match(actual_grads, expected_grads, tol=tol)


def test_default_attention_selects_pallas_flash_on_amd_instinct_when_supported(monkeypatch):
    class _FakeInstinctDevice:
        platform = "gpu"
        device_kind = "AMD Instinct MI355X"

    q_ok = jnp.zeros((1, 128, 4, 64), jnp.bfloat16)
    k_ok = jnp.zeros((1, 128, 2, 64), jnp.bfloat16)
    v_ok = jnp.zeros((1, 128, 2, 64), jnp.bfloat16)

    assert pallas_triton_flash_supported(q_ok, k_ok, v_ok, AttentionMask.causal())
    assert pallas_triton_flash_supported(q_ok, k_ok, v_ok, AttentionMask.causal(sliding_window=64))
    assert not pallas_triton_flash_supported(q_ok[:, :32], k_ok[:, :32], v_ok[:, :32], AttentionMask.causal())
    assert not pallas_triton_flash_supported(q_ok, k_ok, v_ok, AttentionMask(is_causal=False))
    assert not pallas_triton_flash_supported(q_ok, k_ok, v_ok, jnp.ones((1, 128, 128), jnp.bool_))
    assert not pallas_triton_flash_supported(q_ok, k_ok, v_ok, None)

    # Sharded sequence dimension is unsupported and must fall back.
    with use_test_devices(2) as devices:
        mesh = Mesh(np.array(devices), ("context",), axis_types=(AxisType.Explicit,))
        with jax.set_mesh(mesh):
            ctx_sharding = NamedSharding(mesh, P(None, "context", None, None))
            assert not pallas_triton_flash_supported(
                jax.device_put(q_ok, ctx_sharding),
                jax.device_put(k_ok, ctx_sharding),
                jax.device_put(v_ok, ctx_sharding),
                AttentionMask.causal(),
            )

    sentinel = jnp.ones_like(q_ok)
    pallas_calls = 0

    def fake_pallas(q, k, v, mask):
        nonlocal pallas_calls
        del q, k, v, mask
        pallas_calls += 1
        return sentinel

    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    monkeypatch.setattr(jax, "devices", lambda backend=None: [_FakeInstinctDevice()])
    gpu_family.cache_clear()
    monkeypatch.setattr(_amd_pallas_triton_flash, "pallas_triton_flash_attention", fake_pallas)
    try:
        out = attention(q_ok, k_ok, v_ok, AttentionMask.causal())
        assert np.array_equal(np.asarray(out), np.asarray(sentinel))
        assert pallas_calls == 1

        # Unsupported cases run reference_attention without entering pallas_triton_flash_attention.
        q_small = jnp.ones((1, 32, 4, 64), jnp.float32)
        k_small = jnp.ones((1, 32, 2, 64), jnp.float32)
        v_small = jnp.arange(32, dtype=jnp.float32)[None, :, None, None] * jnp.ones((1, 1, 2, 64), jnp.float32)
        actual_small = attention(q_small, k_small, v_small, AttentionMask.causal())
        expected_small = reference_attention(
            q_small, k_small, v_small, AttentionMask.causal(), logits_dtype=jnp.float32
        )
        np.testing.assert_allclose(np.asarray(actual_small), np.asarray(expected_small), rtol=1e-6, atol=1e-6)
        assert pallas_calls == 1
    finally:
        gpu_family.cache_clear()
