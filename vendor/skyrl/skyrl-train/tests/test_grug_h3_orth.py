# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from skyrl_train.models.grug_h3_orth import FINAL_CLAMP_LAYER, LATCH_LAYER, LoopProbe, SparseClamp, scale_attention_heads


def _arrays():
    rng = np.random.default_rng(18)
    arrays = {
        "f1_latch_w": rng.normal(size=(1, 6)),
        "f1_latch_b": np.array([-0.5]),
        "f1_latch_sharpness": np.array(2.0),
        "f2_L46_w": rng.normal(size=(1, 6)),
        "f2_L46_b": np.array([0.1]),
        "f2_L46_sharpness": np.array(2.0),
        "f2_L46_delta_scale": np.array([0.0, -0.25, -0.75]).reshape(1, 3, 1),
    }
    for layer in (LATCH_LAYER, FINAL_CLAMP_LAYER):
        prefix = f"f1_L{layer}_"
        arrays.update(
            {
                prefix + "w_enc": rng.normal(size=(4, 6)),
                prefix + "b_enc": rng.normal(size=4),
                prefix + "w_dec": rng.normal(size=(6, 4)),
                prefix + "b_dec": rng.normal(size=6),
                prefix + "thresh": np.array([0.25, 0.75, 0.15, 0.3]),
                prefix + "alpha": np.array([1.0, 2.0, 0.0, 0.25]),
                prefix + "unit_rms": np.array(layer == FINAL_CLAMP_LAYER),
            }
        )
    return {key: value.astype(np.float32) for key, value in arrays.items()}


def test_h3_orth_preserves_reference_math_and_latch_gradient_under_recomputation():
    arrays = _arrays()
    cpu = torch.device("cpu")
    latch = LoopProbe(arrays, "f1_latch_", cpu).bfloat16()
    f2 = LoopProbe(arrays, "f2_L46_", cpu, head_scaling=True).bfloat16()
    clamp45 = SparseClamp(arrays, LATCH_LAYER, cpu).bfloat16()
    clamp46 = SparseClamp(arrays, FINAL_CLAMP_LAYER, cpu).bfloat16()

    def layer45(residual):
        gate = latch(residual)
        return clamp45(residual, gate), gate

    def layer46(residual, gate):
        core = scale_attention_heads(residual * 0.2, f2.head_scale(residual))
        return clamp46(residual + core, gate)

    raw = {key: torch.from_numpy(value) for key, value in arrays.items()}

    def reference_clamp(residual, gate, layer):
        prefix = f"f1_L{layer}_"
        x = residual.float()
        rms = (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt() if layer == FINAL_CLAMP_LAYER else 1.0
        z = F.linear(x / rms - raw[prefix + "b_dec"], raw[prefix + "w_enc"], raw[prefix + "b_enc"])
        z = torch.where(z > raw[prefix + "thresh"], z, 0.0) * gate
        return residual - (rms * F.linear(z * raw[prefix + "alpha"], raw[prefix + "w_dec"])).to(residual.dtype)

    residual = torch.linspace(-2.0, 2.0, 24).reshape(4, 6).bfloat16().requires_grad_()
    past, gate = checkpoint(layer45, residual, use_reentrant=True)
    actual = checkpoint(layer46, past, gate, use_reentrant=True)

    expected_gate = torch.sigmoid(F.linear(residual.float(), raw["f1_latch_w"], raw["f1_latch_b"]) * 2.0)
    expected_past = reference_clamp(residual, expected_gate, LATCH_LAYER)
    probability = torch.sigmoid(F.linear(expected_past.float(), raw["f2_L46_w"], raw["f2_L46_b"]) * 2.0)
    scale = 1.0 + probability.unsqueeze(-1) * raw["f2_L46_delta_scale"]
    expected_attention = ((expected_past * 0.2).reshape(4, 3, 2) * scale.to(torch.bfloat16)).reshape(4, 6)
    expected = reference_clamp(expected_past + expected_attention, expected_gate, FINAL_CLAMP_LAYER)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    expected.float().sum().backward()
    expected_gradient = residual.grad.clone()
    residual.grad = None
    actual.float().sum().backward()
    torch.testing.assert_close(residual.grad, expected_gradient, atol=0.04, rtol=0.02)
    assert residual.grad.abs().max() > 0
    for module in (latch, f2, clamp45, clamp46):
        assert not module.state_dict()
        assert not tuple(module.parameters())
        assert all(buffer.dtype == torch.float32 for buffer in module.buffers())
