# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses

import chex
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jrandom
import jax.tree_util
import numpy as np
import pytest
from chex import assert_trees_all_close
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P

import haliax as hax
from levanter.kernels.fp8 import compute_scale, fp8_scaled_dot_general
from haliax.nn import Linear
from levanter.gradients import accumulate_gradients, apply_updates, partition_for_grad_overwrite
from levanter.quantization import (
    Fp8DotGeneralOp,
    QuantizationConfig,
    quantize_linear_layers,
)


def test_fp8_is_reasonable():
    In = hax.Axis("In", 8)
    Out = hax.Axis("Out", 8)
    linear = Linear.init(In, Out, key=jrandom.PRNGKey(0), init_scale=0.1)

    fp8_linear = Linear.init(In, Out, key=jrandom.PRNGKey(0), dot_general=Fp8DotGeneralOp.init(), init_scale=0.1)

    input = hax.random.normal(jrandom.PRNGKey(3), In)
    output = linear(input)
    fp8_output = fp8_linear(input)

    assert output.shape == fp8_output.shape
    assert output.dtype == fp8_output.dtype

    assert_trees_all_close(output.array, fp8_output.array, atol=2e-2, rtol=5e-2)


def _all_dot_general_eqns(jaxpr):
    """Recursively collect dot_general equations, descending into nested jaxprs
    (the forward dot lives inside the custom_vjp call's call_jaxpr)."""

    def _as_jaxprs(param):
        for c in param if isinstance(param, (list, tuple)) else [param]:
            inner = getattr(c, "jaxpr", c)  # unwrap ClosedJaxpr -> Jaxpr
            if hasattr(inner, "eqns"):
                yield inner

    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "dot_general":
            yield eqn
        for param in eqn.params.values():
            for sub in _as_jaxprs(param):
                yield from _all_dot_general_eqns(sub)


def test_fp8_all_dots_contract_fp8_operands():
    # All three dot_general GEMMs (fwd + dgrad + wgrad) must contract fp8 operands
    In = hax.Axis("In", 16)
    Out = hax.Axis("Out", 8)
    fp8_linear = Linear.init(In, Out, key=jrandom.PRNGKey(0), dot_general=Fp8DotGeneralOp.init())
    x = hax.random.normal(jrandom.PRNGKey(3), In)

    def loss(model, x):
        return hax.sum(model(x) ** 2).scalar()

    jaxpr = jax.make_jaxpr(eqx.filter_grad(loss))(fp8_linear, x)
    dots = [tuple(v.aval.dtype for v in eqn.invars) for eqn in _all_dot_general_eqns(jaxpr.jaxpr)]

    fp8 = (jnp.float8_e4m3fn, jnp.float8_e5m2)
    assert len(dots) == 3, f"expected 3 dot_generals (fwd + dgrad + wgrad); found {len(dots)}: {dots}"
    assert all(dt in fp8 for operands in dots for dt in operands), f"a dot_general contracts non-fp8 operands: {dots}"
    # forward contracts e4m3 x e4m3; both grad dots contract the e5m2 output gradient
    assert (jnp.float8_e4m3fn, jnp.float8_e4m3fn) in dots, f"no e4m3 x e4m3 forward dot: {dots}"
    assert sum(jnp.float8_e5m2 in operands for operands in dots) == 2, f"expected 2 grad dots with e5m2: {dots}"


def test_fp8_quant_dtype_overrides_reach_dot_operands():
    # The forward-operand and output-gradient quantization dtypes are
    # configurable (defaulting to E4M3 / E5M2). Swap the two so each override is
    # observable, then confirm the dtype fed to each dot_general follows: the
    # forward contracts two E5M2 operands and a backward dot contracts an E4M3
    # output gradient -- the reverse of the defaults asserted elsewhere.
    In = hax.Axis("In", 16)
    Out = hax.Axis("Out", 8)
    dot_general = Fp8DotGeneralOp.init(fwd_dtype=jnp.float8_e5m2, rev_dtype=jnp.float8_e4m3fn)
    fp8_linear = Linear.init(In, Out, key=jrandom.PRNGKey(0), dot_general=dot_general)
    x = hax.random.normal(jrandom.PRNGKey(3), In)

    def loss(model, x):
        return hax.sum(model(x) ** 2).scalar()

    jaxpr = jax.make_jaxpr(eqx.filter_grad(loss))(fp8_linear, x)
    dot_eqns = list(_all_dot_general_eqns(jaxpr.jaxpr))
    assert any(
        all(v.aval.dtype == jnp.float8_e5m2 for v in eqn.invars) for eqn in dot_eqns
    ), "forward dot_general should contract operands quantized to the configured fwd_dtype (here E5M2)"
    assert any(
        any(v.aval.dtype == jnp.float8_e4m3fn for v in eqn.invars) for eqn in dot_eqns
    ), "a backward dot_general should contract the output gradient quantized to the configured rev_dtype (here E4M3)"


def _gpu_is_fp8_capable() -> bool:
    # FP8 tensor-core GEMMs need CUDA compute capability >= 8.9 (Ada/Hopper/Blackwell).
    if jax.default_backend() != "gpu":
        return False
    # compute_capability is a string like "9.0" on a CUDA device.
    major, _, minor = jax.devices()[0].compute_capability.partition(".")
    return (int(major), int(minor or 0)) >= (8, 9)


@pytest.mark.skipif(
    not _gpu_is_fp8_capable(),
    reason="needs an FP8-capable GPU (CUDA sm89+: Ada/Hopper/Blackwell)",
)
def test_fp8_emits_fp8_kernels_on_gpu():
    # The three GEMMs (forward + dgrad + wgrad) must each run as an fp8 GEMM, not a
    # bf16 fallback. Pin the GEMM backend (Triton off, cuBLASLt on) so all three lower
    # to cuBLASLt, whose $f8 kernel name self-identifies fp8; pinning both flags keeps
    # this immune to ambient XLA_FLAGS (per-compile options override the environment).
    Batch = hax.Axis("Batch", 512)
    In = hax.Axis("In", 512)
    Out = hax.Axis("Out", 512)
    fp8_linear = Linear.init(In, Out, key=jrandom.PRNGKey(0), use_bias=False, dot_general=Fp8DotGeneralOp.init())
    # Run in bf16 (the training compute dtype); FP8 state stays float32.
    fp8_linear = dataclasses.replace(fp8_linear, weight=fp8_linear.weight.astype(jnp.bfloat16))
    x = hax.random.normal(jrandom.PRNGKey(1), (Batch, In)).astype(jnp.bfloat16)

    # Partition so jax.jit sees only arrays (the static module part is closed
    # over); this also yields a real Compiled whose as_text() is the optimized HLO.
    params, static = eqx.partition(fp8_linear, eqx.is_array)

    def loss(params, x):
        # A nonlinear activation keeps the forward output and the backward FP8
        # cast separate. A squared loss lets XLA fuse the cast into the forward
        # GEMM and request an unsupported E5M2 output from cuBLASLt.
        return hax.sum(hax.tanh(eqx.combine(params, static)(x))).scalar()

    # Differentiate w.r.t. both the weight and the input so both grad GEMMs
    # (wgrad needs d/d weight, dgrad needs d/d input) stay live; the forward dot
    # is present too, since its residuals feed the backward.
    hlo = (
        jax.jit(jax.grad(loss, argnums=(0, 1)))
        .lower(params, x)
        .compile(compiler_options={"xla_gpu_enable_triton_gemm": False, "xla_gpu_enable_cublaslt": True})
        .as_text()
    )

    # Forward operands reach the matmul as e4m3, the output gradient as e5m2.
    assert "f8e4m3" in hlo and "f8e5m2" in hlo, "operands should quantize to e4m3 and the grad to e5m2"
    # All three GEMMs (fwd + dgrad + wgrad) are fp8 cuBLASLt kernels, and none fell
    # back to a bf16 __cublas$lt$matmul (which would mean the operands were dequantized).
    n_cublas = hlo.count("__cublas$lt$matmul")
    n_cublas_f8 = hlo.count("__cublas$lt$matmul$f8")
    assert n_cublas_f8 == 3, f"expected 3 fp8 cuBLASLt GEMMs (fwd + dgrad + wgrad); got {n_cublas_f8}"
    assert n_cublas == n_cublas_f8, "a GEMM fell back to a bf16 __cublas$lt$matmul"


def test_fp8_grads_match_reference():
    Batch = hax.Axis("Batch", 64)
    In = hax.Axis("In", 32)
    Out = hax.Axis("Out", 16)
    ref = Linear.init(In, Out, key=jrandom.PRNGKey(0), init_scale=1.0)
    fp8_linear = Linear.init(In, Out, key=jrandom.PRNGKey(0), dot_general=Fp8DotGeneralOp.init(), init_scale=1.0)
    x = hax.random.normal(jrandom.PRNGKey(3), (Batch, In))

    def loss(model, xx):
        return hax.sum(model(xx) ** 2).scalar()

    def grads(model):
        g_w = eqx.filter_grad(lambda m: loss(m, x))(model).weight.array
        g_x = eqx.filter_grad(lambda xx: loss(model, xx))(x).array
        return np.asarray(g_w), np.asarray(g_x)

    gw_fp8, gx_fp8 = grads(fp8_linear)
    gw_ref, gx_ref = grads(ref)

    def assert_grad_close(got, want, name):
        rms = np.sqrt(np.mean(want**2))
        np.testing.assert_allclose(got, want, rtol=0.2, atol=0.5 * rms, err_msg=f"{name}: elementwise")
        norm_diff = np.linalg.norm(got - want) / np.linalg.norm(want)
        assert norm_diff < 0.15, f"{name}: relative difference norm {norm_diff:.3f} too large"
        mag = np.linalg.norm(got) / np.linalg.norm(want)
        assert 0.97 < mag < 1.03, f"{name}: magnitude ratio {mag:.3f} (systematic scale bias)"

    assert_grad_close(gw_fp8, gw_ref, "wgrad")
    assert_grad_close(gx_fp8, gx_ref, "dgrad")


def test_fp8_exact_for_representable_inputs():
    M, K, N = 8, 12, 4
    dimension_numbers = (((1,), (0,)), ((), ()))
    rep_op = jnp.array([-3.0, -2.0, -1.5, -1.0, -0.5, 0.5, 1.0, 1.5, 2.0, 3.0])  # exact in e4m3
    rep_grad = jnp.array([-2.0, -1.0, -0.5, 0.5, 1.0, 2.0])  # exact in e5m2

    def pick(key, shape, table):
        return table[jrandom.randint(key, shape, 0, table.shape[0])]

    k_lhs, k_rhs, k_cot = jrandom.split(jrandom.PRNGKey(7), 3)
    lhs = pick(k_lhs, (M, K), rep_op)
    rhs = pick(k_rhs, (K, N), rep_op)
    cot = pick(k_cot, (M, N), rep_grad)

    zero_hist = jnp.zeros(16, jnp.float32)

    def fp8_matmul(a, b):
        return fp8_scaled_dot_general(
            a,
            b,
            dimension_numbers,
            preferred_element_type=jnp.float32,
            lhs_scale=jnp.float32(2.0),
            rhs_scale=jnp.float32(0.5),
            grad_scale=jnp.float32(4.0),
            lhs_amax_history=zero_hist,
            rhs_amax_history=zero_hist,
            grad_amax_history=zero_hist,
            quantize_compute_type=jnp.float32,
        )

    y, vjp_fn = jax.vjp(fp8_matmul, lhs, rhs)
    grad_lhs, grad_rhs = vjp_fn(cot)

    np.testing.assert_array_equal(np.asarray(y), np.asarray(lhs @ rhs))
    np.testing.assert_array_equal(np.asarray(grad_lhs), np.asarray(cot @ rhs.T))
    np.testing.assert_array_equal(np.asarray(grad_rhs), np.asarray(lhs.T @ cot))


@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("shard_contract", [False, True])
def test_explicit_fp8_dot_placement(transpose, shard_contract):
    devices = jax.local_devices()
    size = 2 if len(devices) >= 4 else 1
    mesh = Mesh(
        np.array(devices[: size**2]).reshape(size, size), ("data", "model"), axis_types=(AxisType.Explicit,) * 2
    )
    lhs = np.resize(np.array([-2, -1, 0.5, 1, 2], np.float32), (8, 16))
    rhs = np.resize(np.array([1, -1, 2, 0.5], np.float32), (16, 8))
    cotangent = np.resize(np.array([1, 2, -1], np.float32), (8, 8))
    contract, features = ("model", None) if shard_contract else (None, "model")
    lhs_spec = P("data", contract)
    rhs_spec = P(contract, features)
    result_spec = NamedSharding(mesh, P("data", features))
    dims = (((0,), (1,)), ((), ())) if transpose else (((1,), (0,)), ((), ()))

    def forward(x, w):
        return op(x, w, dims, out_sharding=result_spec)

    with jax.set_mesh(mesh):
        op = Fp8DotGeneralOp.init(amax_history_length=4)
        x = jax.device_put(
            lhs.T if transpose else lhs, NamedSharding(mesh, P(*reversed(lhs_spec)) if transpose else lhs_spec)
        )
        w = jax.device_put(
            rhs.T if transpose else rhs, NamedSharding(mesh, P(*reversed(rhs_spec)) if transpose else rhs_spec)
        )
        grad = jax.device_put(cotangent, result_spec)
        primal = jax.jit(forward)(x, w)
        output, pullback = jax.vjp(forward, x, w)
        dx, dw = pullback(grad)
        for result in (primal, output):
            assert result.sharding == result_spec
            np.testing.assert_array_equal(result, lhs @ rhs)
        assert dx.sharding == x.sharding
        assert dw.sharding == w.sharding
        np.testing.assert_array_equal(dx.T if transpose else dx, cotangent @ rhs.T)
        np.testing.assert_array_equal(dw.T if transpose else dw, lhs.T @ cotangent)


def test_fp8_backward_uses_distinct_operand_scales():
    # quantized_dot_bwd dequantizes grad_lhs with rhs_scale and grad_rhs with
    # lhs_scale. With the single-step defaults every scale is exactly 1.0, so a
    # swapped assignment would be invisible. Give the operands very different
    # magnitudes and pre-seed their amax histories so input and kernel get
    # distinct, non-unit scales (here ~32x apart), then check both gradients
    # against an fp32 reference (the gradient of the exact matmul -- an oracle
    # independent of the FP8 implementation). A swap would be off by ~32x.
    M, K, N = 8, 16, 4
    lhs = jrandom.normal(jrandom.PRNGKey(0), (M, K))
    rhs = jrandom.normal(jrandom.PRNGKey(1), (K, N)) * 32.0
    cot = jrandom.normal(jrandom.PRNGKey(2), (M, N))
    dimension_numbers = (((1,), (0,)), ((), ()))

    n = 16
    one = jnp.ones(1, jnp.float32)
    lhs_hist = jnp.zeros(n, jnp.float32).at[0].set(jnp.max(jnp.abs(lhs)))
    rhs_hist = jnp.zeros(n, jnp.float32).at[0].set(jnp.max(jnp.abs(rhs)))
    grad_hist = jnp.zeros(n, jnp.float32)

    def fp8_matmul(lhs, rhs):
        return fp8_scaled_dot_general(
            lhs,
            rhs,
            dimension_numbers,
            preferred_element_type=jnp.float32,
            lhs_scale=one,
            rhs_scale=one,
            grad_scale=one,
            lhs_amax_history=lhs_hist,
            rhs_amax_history=rhs_hist,
            grad_amax_history=grad_hist,
        )

    _, vjp_fn = jax.vjp(fp8_matmul, lhs, rhs)
    grad_lhs, grad_rhs = vjp_fn(cot)

    def rel(a, b):
        return np.linalg.norm(a - b) / np.linalg.norm(b)

    assert rel(grad_lhs, cot @ rhs.T) < 0.2, f"grad_lhs rel err {rel(grad_lhs, cot @ rhs.T)}"
    assert rel(grad_rhs, lhs.T @ cot) < 0.2, f"grad_rhs rel err {rel(grad_rhs, lhs.T @ cot)}"


def test_fp8_forward_matches_reference_under_nonunit_scales():
    # test_fp8_is_reasonable only covers the unit-scale fresh state. Here the
    # delayed-scaling state carries non-unit scales: pre-seed the amax histories
    # from operands with large, distinct magnitudes so input and kernel get
    # non-unit scales ~32x apart. The out_dq dequantize must undo lhs_scale *
    # rhs_scale so the forward output tracks the exact fp32 matmul lhs @ rhs (an
    # oracle independent of the FP8 implementation); a missing/mismatched scale
    # would be off by orders of magnitude, not just quantization noise.
    M, K, N = 8, 16, 4
    lhs = jrandom.normal(jrandom.PRNGKey(0), (M, K)) * 4.0
    rhs = jrandom.normal(jrandom.PRNGKey(1), (K, N)) * 128.0
    dimension_numbers = (((1,), (0,)), ((), ()))

    n = 16
    one = jnp.ones(1, jnp.float32)
    lhs_hist = jnp.zeros(n, jnp.float32).at[0].set(jnp.max(jnp.abs(lhs)))
    rhs_hist = jnp.zeros(n, jnp.float32).at[0].set(jnp.max(jnp.abs(rhs)))
    grad_hist = jnp.zeros(n, jnp.float32)

    y = fp8_scaled_dot_general(
        lhs,
        rhs,
        dimension_numbers,
        preferred_element_type=jnp.float32,
        lhs_scale=one,
        rhs_scale=one,
        grad_scale=one,
        lhs_amax_history=lhs_hist,
        rhs_amax_history=rhs_hist,
        grad_amax_history=grad_hist,
    )

    ref = lhs @ rhs
    rel = np.linalg.norm(np.asarray(y) - ref) / np.linalg.norm(ref)
    assert rel < 0.1, f"forward rel err {rel} too large"


def test_inactive_fp8_layers_keep_state_across_microbatches():
    op = dataclasses.replace(
        Fp8DotGeneralOp.init(amax_history_length=4),
        input_amax_history=jnp.array([2.0, 1.0, 3.0, 4.0]),
    )
    layers = jax.tree.map(lambda value: jnp.stack([value, value]), op)

    def loss(states, inputs):
        # The second projection is bypassed for both microbatches.
        first = jax.tree.map(lambda value: value[0], states)
        return jnp.sum(first(inputs, inputs, (((1,), (0,)), ((), ()))))

    active = eqx.filter_grad(loss)(layers, jnp.zeros((4, 4)))
    inactive = jax.tree.map(jnp.zeros_like, active)
    for gradient in (active, accumulate_gradients(active, inactive), accumulate_gradients(inactive, active)):
        updated = apply_updates(layers, None, gradient)
        for actual, expected in zip(jax.tree.leaves(updated), jax.tree.leaves(op), strict=True):
            np.testing.assert_array_equal(actual[1], expected)
        np.testing.assert_array_equal(updated.input_amax_history[0], [0, 3, 4, 2])
        np.testing.assert_array_equal(updated.input_scale[0], active.input_scale[0])
        assert updated.input_scale[0, 0] > 0


# https://github.com/google/flax/blob/6f2b08e024c2fd2f8cec42a6c82408cb35412319/tests/linen/linen_test.py#L1222
# Validates the delayed-scaling state update against a manual reference: each
# step rolls the amax history and recomputes the scale with the TE formula on
# the input, kernel and output-gradient amax.
def test_fp_loop():
    key, init_key, random_key = jrandom.split(jrandom.PRNGKey(seed=123), 3)
    Batch = hax.Axis("Batch", 16)
    In = hax.Axis("In", 16)
    Out = hax.Axis("Out", 32)
    linear = Linear.init(In, Out, key=init_key, dot_general=Fp8DotGeneralOp.init())

    def _roll_and_update(amax_h, update):
        return jnp.roll(amax_h, shift=-1, axis=0).at[0].set(update)

    lr = 1e-3

    def apply_gradients(model, grads):
        overwrites, grads = partition_for_grad_overwrite(grads)
        updates = jax.tree_util.tree_map(lambda g: -lr * g, grads)
        model = apply_updates(model, updates, overwrites)
        return model

    def _train_step(model, x, dy):
        def loss_fn(lin):
            y = lin(x)
            loss = y * dy.astype(y.dtype)
            return hax.sum(loss).scalar()

        grad_fn = eqx.filter_grad(loss_fn)
        grads = grad_fn(model)
        return apply_gradients(model, grads)

    train_fn = eqx.filter_jit(_train_step)

    scale_x, amax_history_x = jnp.ones(()), jnp.zeros((1024,))
    scale_k, amax_history_k = jnp.ones(()), jnp.zeros((1024,))
    scale_g, amax_history_g = jnp.ones(()), jnp.zeros((1024,))
    e4m3_max = jnp.finfo(jnp.float8_e4m3fn).max.astype(jnp.float32)
    e5m2_max = jnp.finfo(jnp.float8_e5m2).max.astype(jnp.float32)

    for _ in range(5):
        key, random_key = jrandom.split(key, 2)
        # x = jrandom.normal(random_key, (16, 16), dtype=jnp.float32)
        # g = jrandom.normal(random_key, (16, 32), dtype=jnp.float32)
        x = hax.random.normal(
            random_key,
            (
                Batch,
                In,
            ),
        )
        g = hax.random.normal(
            random_key,
            (
                Batch,
                Out,
            ),
        )

        # Manually compute the expected amax history and scaling factors.
        amax_from_history_x = jnp.max(amax_history_x, axis=0)
        amax_from_history_k = jnp.max(amax_history_k, axis=0)
        amax_from_history_g = jnp.max(amax_history_g, axis=0)
        scale_x = compute_scale(amax_from_history_x, scale_x, e4m3_max)
        scale_k = compute_scale(amax_from_history_k, scale_k, e4m3_max)
        scale_g = compute_scale(amax_from_history_g, scale_g, e5m2_max)
        amax_history_x = _roll_and_update(amax_history_x, jnp.max(jnp.abs(x.array)))
        amax_history_k = _roll_and_update(amax_history_k, jnp.max(jnp.abs(linear.weight.array)))
        amax_history_g = _roll_and_update(amax_history_g, jnp.max(jnp.abs(g.array)))

        linear = train_fn(linear, x, g)

        rtol, atol = 0.001, 0.001
        np.testing.assert_allclose(
            linear.dot_general.input_amax_history,  # type: ignore
            amax_history_x,
            rtol=rtol,
            atol=atol,
        )
        np.testing.assert_allclose(
            linear.dot_general.kernel_amax_history,  # type: ignore
            amax_history_k,
            rtol=rtol,
            atol=atol,
        )
        np.testing.assert_allclose(
            linear.dot_general.output_grad_amax_history,  # type: ignore
            amax_history_g,
            rtol=rtol,
            atol=atol,
        )

        np.testing.assert_allclose(linear.dot_general.input_scale, scale_x, rtol=rtol, atol=atol)  # type: ignore
        np.testing.assert_allclose(linear.dot_general.kernel_scale, scale_k, rtol=rtol, atol=atol)  # type: ignore
        np.testing.assert_allclose(linear.dot_general.output_grad_scale, scale_g, rtol=rtol, atol=atol)  # type: ignore


def test_layer_splicing():
    key, init_key, random_key = jrandom.split(jrandom.PRNGKey(seed=123), 3)
    Input = hax.Axis("Input", 16)
    Hidden = hax.Axis("Hidden", 64)
    Output = hax.Axis("Output", 32)
    mlp = hax.nn.MLP.init(Input, Output, Hidden, 3, key=init_key, init_scale=0.1)

    mlp_q = quantize_linear_layers(mlp, QuantizationConfig(fp8=True))
    for layer in mlp_q.layers:
        assert isinstance(layer.dot_general, Fp8DotGeneralOp)

    input = hax.random.normal(jrandom.PRNGKey(0), Input) * 10  # 10 so we don't underflow
    output = mlp(input)
    output_q = mlp_q(input)
    chex.assert_trees_all_close(output.array, output_q.array, atol=1e-3, rtol=1e-3)
    assert not jnp.allclose(output_q.array, 0)  # don't want them to all underflow

    mlp_q = quantize_linear_layers(mlp, QuantizationConfig(targets="layers.0", fp8=True))
    for i, layer in enumerate(mlp_q.layers):
        if i == 0:
            assert isinstance(layer.dot_general, Fp8DotGeneralOp)
        else:
            assert not isinstance(layer.dot_general, Fp8DotGeneralOp)

    mlp_q = quantize_linear_layers(mlp, QuantizationConfig(targets=["0", "1"], fp8=True))
    for i, layer in enumerate(mlp_q.layers):
        if i < 2:
            assert isinstance(layer.dot_general, Fp8DotGeneralOp)
        else:
            assert not isinstance(layer.dot_general, Fp8DotGeneralOp)


def test_fp8ize_stacking():
    class Block(eqx.Module):
        up_proj: hax.nn.Linear
        down_proj: hax.nn.Linear

        @staticmethod
        def init(In, Out, key):
            up_proj = hax.nn.Linear.init(In, Out, key=key)
            down_proj = hax.nn.Linear.init(Out, In, key=key)
            return Block(up_proj, down_proj)

        def __call__(self, x):
            return self.down_proj(self.up_proj(x))

    Layer = hax.Axis("Layer", 3)

    class Tformer(eqx.Module):
        blocks: hax.nn.Stacked[Block]

        @staticmethod
        def init(In, Out, key):
            blocks = hax.nn.Stacked.init(Layer, Block)(In, Out, key=jax.random.split(key, Layer.size))
            return Tformer(blocks)

        def __call__(self, x):
            return self.blocks.fold(x)

    In = hax.Axis("In", 16)
    Out = hax.Axis("Out", 32)
    tformer = Tformer.init(In, Out, key=jrandom.PRNGKey(0))
    tformer_q = quantize_linear_layers(tformer, QuantizationConfig(fp8=True))

    # want to be sure this vmaps the dot_general to the right places
    dg = tformer_q.blocks.stacked.up_proj.dot_general
    assert isinstance(dg, Fp8DotGeneralOp)
    assert dg.input_scale.shape == (Layer.size, 1)
    assert dg.input_amax_history.shape == (Layer.size, 1024)
    dg = tformer_q.blocks.stacked.down_proj.dot_general
    assert isinstance(dg, Fp8DotGeneralOp)

    # just stack the up_proj
    tformer_q = quantize_linear_layers(tformer, QuantizationConfig(targets=["up_proj"], fp8=True))
    dg = tformer_q.blocks.stacked.up_proj.dot_general
    assert isinstance(dg, Fp8DotGeneralOp)
    dg = tformer_q.blocks.stacked.down_proj.dot_general
    assert not isinstance(dg, Fp8DotGeneralOp)

    selected = quantize_linear_layers(
        {"policy": tformer, "reference": tformer},
        QuantizationConfig(targets=r"policy\.blocks\.stacked\.up_proj$", fp8=True),
    )
    assert isinstance(selected["policy"].blocks.stacked.up_proj.dot_general, Fp8DotGeneralOp)
    assert not isinstance(selected["policy"].blocks.stacked.down_proj.dot_general, Fp8DotGeneralOp)
    assert not isinstance(selected["reference"].blocks.stacked.up_proj.dot_general, Fp8DotGeneralOp)
