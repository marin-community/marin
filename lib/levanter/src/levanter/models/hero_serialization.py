# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Schema-v2 Hero weights in the native and per-expert Hugging Face layouts."""

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from haliax.state_dict import StateDict, with_prefix
from jax.sharding import NamedSharding, PartitionSpec as P, get_mesh, reshard

from levanter.models.hero_model import HeroBlock, HeroTransformer
from levanter.sharding import partition_spec_of


_EXPERT_BANK_PREFIX = ".mlp.experts."
_LAYER_PARAMETER_KEY = "model.layers.{layer}.{name}"


class _Parameter(NamedTuple):
    name: str
    value: jax.Array
    transpose: bool = False


def _global_parameters(model: HeroTransformer) -> tuple[_Parameter, ...]:
    return (
        _Parameter("model.embed_tokens.weight", model.token_embed),
        _Parameter("model.embed_norm.weight", model.embed_norm.weight),
        _Parameter("model.embed_gated_norm.down_proj.weight", model.embed_gated_norm.w_down, True),
        _Parameter("model.embed_gated_norm.up_proj.weight", model.embed_gated_norm.w_up, True),
        _Parameter("model.norm.weight", model.final_norm.weight),
        _Parameter("model.final_gated_norm.down_proj.weight", model.final_gated_norm.w_down, True),
        _Parameter("model.final_gated_norm.up_proj.weight", model.final_gated_norm.w_up, True),
        _Parameter("lm_head.weight", model.output_proj, True),
    )


def _block_parameters(block: HeroBlock) -> tuple[_Parameter, ...]:
    parameters = [
        _Parameter("input_layernorm.weight", block.rms_attn.weight),
        _Parameter("attn_gated_norm.down_proj.weight", block.attn_gated_norm.w_down, True),
        _Parameter("attn_gated_norm.up_proj.weight", block.attn_gated_norm.w_up, True),
        _Parameter("self_attn.q_proj.weight", block.attn.w_q, True),
        _Parameter("self_attn.k_proj.weight", block.attn.w_k, True),
        _Parameter("self_attn.v_proj.weight", block.attn.w_v, True),
        _Parameter("self_attn.o_proj.weight", block.attn.w_o, True),
        _Parameter("self_attn.attn_gate.weight", block.attn.attn_gate, True),
        _Parameter("post_attention_layernorm.weight", block.rms_mlp.weight),
        _Parameter("mlp_gated_norm.down_proj.weight", block.mlp_gated_norm.w_down, True),
        _Parameter("mlp_gated_norm.up_proj.weight", block.mlp_gated_norm.w_up, True),
        _Parameter("mlp.router.weight", block.mlp.router, True),
        _Parameter("mlp.router.bias", block.mlp.router_bias),
        _Parameter("mlp.experts.gate_proj.weight", block.mlp.expert_mlp.w_gate, True),
        _Parameter("mlp.experts.up_proj.weight", block.mlp.expert_mlp.w_up, True),
        _Parameter("mlp.experts.down_proj.weight", block.mlp.expert_mlp.w_down, True),
    ]
    if block.mlp.w_latent_down is not None:
        assert block.mlp.latent_norm is not None and block.mlp.w_latent_up is not None
        parameters.extend(
            (
                _Parameter("mlp.latent_down_proj.weight", block.mlp.w_latent_down, True),
                _Parameter("mlp.latent_norm.weight", block.mlp.latent_norm.weight),
                _Parameter("mlp.latent_up_proj.weight", block.mlp.w_latent_up, True),
            )
        )
    for name, conv in (
        ("self_attn.sconv_k", block.attn.sconv_k),
        ("sconv_attn", block.sconv_attn),
        ("sconv_mlp", block.sconv_mlp),
    ):
        if conv is not None:
            parameters.append(_Parameter(f"{name}.weight", conv.weight))
    if block.shared is not None:
        for i, expert in enumerate(block.shared):
            parameters.extend(
                (
                    _Parameter(f"shared_experts.{i}.gate_proj.weight", expert.w_gate, True),
                    _Parameter(f"shared_experts.{i}.up_proj.weight", expert.w_up, True),
                    _Parameter(f"shared_experts.{i}.down_proj.weight", expert.w_down, True),
                )
            )
    return tuple(parameters)


def _transpose(value: jax.Array, transpose: bool) -> jax.Array:
    return jnp.swapaxes(value, -1, -2) if transpose else value


def hero_to_state_dict(model: HeroTransformer, prefix: str | None = None) -> StateDict:
    """Export Hero with packed expert banks and canonical schema-v2 parameter names."""
    state = {with_prefix(prefix, p.name): _transpose(p.value, p.transpose) for p in _global_parameters(model)}
    for p in _block_parameters(model.stacked_blocks.stacked):
        for layer in range(model.config.num_layers):
            state[with_prefix(prefix, _LAYER_PARAMETER_KEY.format(layer=layer, name=p.name))] = _transpose(
                p.value[layer], p.transpose
            )
    return state


def _parameter_keys(state: StateDict, name: str, num_experts: int) -> tuple[str, ...]:
    if _EXPERT_BANK_PREFIX in name and name not in state:
        # Native state dicts contain [E, out, in] banks; the vLLM exporter writes one
        # [out, in] tensor per expert.
        stem, projection = name.split(_EXPERT_BANK_PREFIX)
        return tuple(f"{stem}{_EXPERT_BANK_PREFIX}{i}.{projection}" for i in range(num_experts))
    return (name,)


def _parameter_array(values: tuple[jax.Array, ...], transpose: bool) -> jax.Array:
    value = jnp.asarray(values[0]) if len(values) == 1 else jnp.stack(values)
    return _transpose(value, transpose)


def _read_parameter(state: StateDict, name: str, parameter: _Parameter, *, num_experts: int) -> jax.Array:
    values = tuple(state[key] for key in _parameter_keys(state, name, num_experts))
    return _parameter_array(values, parameter.transpose)


def _match_template(value: jax.Array, parameter: _Parameter) -> jax.Array:
    if value.shape != parameter.value.shape:
        raise ValueError(f"Hero weight {parameter.name}: expected {parameter.value.shape}, received {value.shape}")
    spec = partition_spec_of(parameter.value)
    return value if spec is None else reshard(value, spec)


def hero_from_state_dict(
    template: HeroTransformer, state_dict: StateDict, prefix: str | None = None
) -> HeroTransformer:
    """Load native banks or per-expert HF weights while preserving the template mesh."""
    globals_loaded = tuple(
        _match_template(
            _read_parameter(state_dict, with_prefix(prefix, p.name), p, num_experts=template.config.num_experts), p
        )
        for p in _global_parameters(template)
    )
    model = eqx.tree_at(lambda m: tuple(p.value for p in _global_parameters(m)), template, globals_loaded)
    stacked_loaded = []
    for p in _block_parameters(model.stacked_blocks.stacked):
        layers = [
            _read_parameter(
                state_dict,
                with_prefix(prefix, _LAYER_PARAMETER_KEY.format(layer=layer, name=p.name)),
                p,
                num_experts=model.config.num_experts,
            )
            for layer in range(model.config.num_layers)
        ]
        stacked_loaded.append(_match_template(jnp.stack(layers), p))
    return eqx.tree_at(
        lambda m: tuple(p.value for p in _block_parameters(m.stacked_blocks.stacked)), model, tuple(stacked_loaded)
    )


@eqx.filter_jit
def _place_parameter(values: tuple[jax.Array, ...], transpose: bool, spec: P | None) -> jax.Array:
    value = _parameter_array(values, transpose)
    return value if spec is None else reshard(value, spec)


def hero_from_state_dict_layerwise(
    template: HeroTransformer, state_dict: StateDict, prefix: str | None = None
) -> HeroTransformer:
    """Consume Hero checkpoint tensors and stage each stacked shard on the host before placement."""
    num_experts = template.config.num_experts

    def load(name: str, transpose: bool, spec: P | None) -> jax.Array:
        keys = _parameter_keys(state_dict, with_prefix(prefix, name), num_experts)
        weights = tuple(state_dict.pop(key) for key in keys)
        return jax.block_until_ready(_place_parameter(weights, transpose, spec))

    globals_loaded = tuple(
        _match_template(load(p.name, p.transpose, partition_spec_of(p.value)), p) for p in _global_parameters(template)
    )
    model = eqx.tree_at(lambda m: tuple(p.value for p in _global_parameters(m)), template, globals_loaded)
    stacked_loaded = []
    num_layers = model.config.num_layers
    for parameter in _block_parameters(model.stacked_blocks.stacked):
        spec = partition_spec_of(parameter.value)
        if spec is None or (len(spec) and spec[0] is not None):
            raise ValueError("Layerwise Hero restore requires an explicit template with an unsharded layer axis")
        sharding = NamedSharding(get_mesh(), spec)
        layer_spec = P(*spec[1:])
        host_shards: dict[jax.Device, np.ndarray] = {}
        # Keep just one converted layer on device while assembling the final
        # contiguous shards. The full expert bank is uploaded exactly once.
        for layer in range(num_layers):
            name = _LAYER_PARAMETER_KEY.format(layer=layer, name=parameter.name)
            value = load(name, parameter.transpose, layer_spec)
            for shard in value.addressable_shards:
                if layer == 0:
                    host_shards[shard.device] = np.empty((num_layers, *shard.data.shape), dtype=shard.data.dtype)
                host = host_shards[shard.device]
                if host.dtype != shard.data.dtype:
                    raise ValueError(f"Hero weight {name} has inconsistent dtype across layers")
                host[layer] = np.asarray(shard.data)
        shards = [jax.device_put(host_shards[device], device) for device in sharding.addressable_devices]
        weight = jax.make_array_from_single_device_arrays(parameter.value.shape, sharding, shards)
        stacked_loaded.append(jax.block_until_ready(weight))
    return eqx.tree_at(
        lambda m: tuple(p.value for p in _block_parameters(m.stacked_blocks.stacked)), model, tuple(stacked_loaded)
    )
