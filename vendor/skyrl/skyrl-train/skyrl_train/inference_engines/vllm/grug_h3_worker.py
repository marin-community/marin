# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Bind the fixed H3-orth hook to a vLLM worker before its first profile or graph capture."""

from types import MethodType

from loguru import logger
from marinskyrl.runtime_options import H3_ORTH_METADATA_PATH
from torch import Tensor
from vllm.model_executor.models.grugmoe import GrugMoeDecoderLayer, GrugMoeForCausalLM
from vllm.v1.worker.gpu_worker import Worker

from skyrl_train.models.grug_h3_orth import (
    F2_LAYERS,
    FINAL_CLAMP_LAYER,
    LATCH_LAYER,
    LoopProbe,
    SparseClamp,
    load_sidecar,
    scale_attention_heads,
)


def _apply_scaled_xsa(attention, hidden_states: Tensor, attention_out: Tensor, value: Tensor) -> Tensor:
    result = attention.h3_native_xsa(hidden_states, attention_out, value)
    return scale_attention_heads(result, attention.h3_head_scale)


def _bind_layer(layer: GrugMoeDecoderLayer, index: int, arrays: dict, latch: list[Tensor | None]) -> None:
    native_forward = layer.forward
    device = next(layer.parameters()).device
    layer.h3_head_probe = (
        LoopProbe(arrays, f"f2_L{index}_", device, head_scaling=True) if index in F2_LAYERS else None
    )
    if layer.h3_head_probe is not None:
        layer.self_attn.h3_native_xsa = layer.self_attn.apply_xsa
        layer.self_attn.apply_xsa = MethodType(_apply_scaled_xsa, layer.self_attn)
    layer.h3_latch_probe = LoopProbe(arrays, "f1_latch_", device) if index == LATCH_LAYER else None
    layer.h3_clamp = SparseClamp(arrays, index, device) if index in (LATCH_LAYER, FINAL_CLAMP_LAYER) else None

    def forward(self, positions: Tensor, hidden_states: Tensor) -> Tensor:
        head_probe = self.h3_head_probe
        if head_probe is None:
            output = native_forward(positions, hidden_states)
        else:
            self.self_attn.h3_head_scale = head_probe.head_scale(hidden_states)
            try:
                output = native_forward(positions, hidden_states)
            finally:
                self.self_attn.h3_head_scale = None
        if self.h3_latch_probe is not None:
            latch[0] = self.h3_latch_probe(output)
        if self.h3_clamp is not None:
            gate = latch[0]
            if gate is None:
                raise RuntimeError("H3-orth's layer 46 received no layer-45 gate")
            output = self.h3_clamp(output, gate)
            if index == FINAL_CLAMP_LAYER:
                latch[0] = None
        return output

    layer.forward = MethodType(forward, layer)


class H3OrthWorker(Worker):
    """Run the same frozen residual intervention as the Megatron policy."""

    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        parallel = self.vllm_config.parallel_config
        if parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1:
            raise ValueError("H3-orth rollout serving requires TP1 and PP1")
        arrays = load_sidecar(self.vllm_config.additional_config[H3_ORTH_METADATA_PATH])
        super().load_model(load_dummy_weights=load_dummy_weights)
        model = self.model_runner.get_model()
        if not isinstance(model, GrugMoeForCausalLM):
            raise TypeError("H3-orth requires the native vLLM Grug MoE model")
        latch: list[Tensor | None] = [None]
        for index in sorted({*F2_LAYERS, LATCH_LAYER}):
            layer = model.model.layers[index]
            if not isinstance(layer, GrugMoeDecoderLayer):
                raise TypeError(f"H3-orth could not bind Grug layer {index}")
            _bind_layer(layer, index, arrays, latch)
        logger.info("Loaded frozen H3-orth probes and L45/L46 clamps")
