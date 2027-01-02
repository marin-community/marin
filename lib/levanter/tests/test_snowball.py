# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Self-contained Snowball tests (no dependency on marin ``experiments/``).

These validate the Levanter-side contract: registration/discovery, config <-> HF round-trip,
bidirectional state-dict serialization (with an explicit HF-key/shape manifest so a shared
transpose bug cannot hide), and off-recipe rejection. The Snowball-vs-experiment numerical parity
harness lives on the marin side (``tests/test_snowball_grug_parity.py``) to respect the
levanter -> experiments dependency direction.
"""

import collections
import json
import math
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import equinox as eqx
import haliax as hax
import jax
import jax.numpy as jnp
import jax.random as random
import jmp
import numpy as np
import pytest
from haliax import Axis, named_jit
from haliax.partitioning import set_mesh
from haliax.state_dict import from_torch_compatible_state_dict, to_torch_compatible_state_dict
from jax.extend import core as jax_core
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P
from safetensors.numpy import load_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from levanter.checkpoint import CheckpointerConfig, load_checkpoint
from levanter.compat.hf_checkpoints import _load_pretrained_model
from levanter.field_dtype_overrides import with_field_dtype_overrides
from levanter.data.dataset import ListAsyncDataset
from levanter.data.text.datasets import DirectDatasetComponent, LmDataConfig
from levanter.data.text.examples import LmExample
from levanter.data.text.named_examples import grug_attention_mask_from_named
from levanter.distributed import DistributedConfig
from levanter.grug.attention import AttentionMask as GrugAttentionMask
from levanter.grug.sharding import compact_grug_mesh
from levanter.inference.engine import InferenceEngine, InferenceEngineConfig, Request
from levanter.inference.jit_scheduler import SeqDecodingParams
from levanter.inference.page_table import PageBatchInfo, PageTableSpec
from levanter.layers.paged_attention import _tpu_v3_available
from levanter.layers.attention import AttentionMask
from levanter.layers.rms_norm import RmsNormImplementation
from levanter.layers.sampler import LogprobMode
from levanter.main.export_hf_to_lm import ImportHfConfig, main as import_hf
from levanter.main.train_lm import TrainLmConfig, main, preserve_hf_runtime_settings
from levanter.metrics import ReductionType, fold
from levanter.models.lm_model import LmConfig
from levanter.models.snowball import (
    GRUG_MOE_ARCHITECTURE,
    GRUG_MOE_MODEL_TYPE,
    DenseMLP,
    GatedNorm,
    GrugMoeHfConfig,
    SnowballConfig,
    SnowballLMHeadModel,
    SnowballMoEMLP,
    SnowballTransformer,
    _activation_spec,
    snowball_to_state_dict,
    snowball_from_state_dict,
    validate_single_name_config,
)
from levanter.optim.config import AdamConfig
from levanter.testing.devices import use_cpu_devices, use_test_devices
from levanter.tracker.json_file import JsonFileTrackerConfig
from levanter.trainer import TrainerConfig
from levanter.trainer_state import TrainerState
from levanter.utils.mesh import local_cpu_mesh
from levanter.utils.mesh import MeshConfig


_PAGED_GENERATION_PROMPTS = ([2, 7, 4, 9, 6], [18, 7, 3])
_PAGED_GENERATION_TOKENS = 4
_DROPPED_ASSIGNMENT_FRACTION = "moe/dropped_assignment_fraction"


def _tiny_config(**overrides) -> SnowballConfig:
    base = dict(
        vocab_size=48,
        hidden_dim=32,
        intermediate_dim=64,
        shared_expert_intermediate_dim=48,
        num_experts=8,
        num_experts_per_token=2,
        num_layers=5,  # layer 3 => i%4==3 long; layer 4 => last long; 0..2 short
        num_heads=4,
        num_kv_heads=2,
        head_dim=12,  # 4*12=48 != hidden(32): q_proj is non-square, catches transpose bugs
        max_seq_len=32,
        sliding_window=4,
        qk_mult=1.37,
        layer_norm_eps=1e-5,
        initializer_std=0.02,
        # These are model-graph correctness tests at tiny seq lengths (8-10). Force the portable,
        # numerically-exact reference kernel so they run identically on CPU/GPU/TPU; the platform
        # default would pick TPU Splash, which requires the KV length to be a multiple of 128.
        attention_implementation="reference",
    )
    base.update(overrides)
    return SnowballConfig(**base)


def _device_batched_ids(vocab_size: int, pos_len: int) -> hax.NamedArray:
    """One identical sequence per device: a ``(batch=device_count, position)`` token grid.

    The grug forward data-parallelizes over the batch axis, so the batch must divide the mesh's
    ``data`` axis. A single unbatched sequence (batch=1) only lowers on one device; on a multi-device
    mesh (e.g. the multi-chip TPU CI) it cannot shard. Batching to the device count matches how the
    real model is scored (one prompt per device) and keeps these tests valid on any device count.
    """
    Batch = Axis("batch", jax.device_count())
    Pos = Axis("position", pos_len)
    row = jnp.arange(pos_len, dtype=jnp.int32) % vocab_size
    return hax.named(jnp.broadcast_to(row, (Batch.size, Pos.size)), (Batch, Pos))


def test_snowball_registered_and_no_arg_constructible():
    choices = LmConfig.get_known_choices()
    assert "snowball" in choices
    assert choices["snowball"] is SnowballConfig
    # HF discovery constructs the config with no args.
    cfg = SnowballConfig()
    assert cfg.vocab_size == 128256 and cfg.num_experts == 256 and cfg.num_experts_per_token == 4


def test_snowball_config_hf_roundtrip():
    cfg = _tiny_config()
    hf = cfg.to_hf_config(cfg.vocab_size)
    assert hf.model_type == GRUG_MOE_MODEL_TYPE
    assert hf.architectures == [GRUG_MOE_ARCHITECTURE]
    back = SnowballConfig.from_hf_config(hf)
    for field in (
        "vocab_size",
        "hidden_dim",
        "intermediate_dim",
        "shared_expert_intermediate_dim",
        "num_experts",
        "num_experts_per_token",
        "num_layers",
        "num_heads",
        "num_kv_heads",
        "max_seq_len",
        "sliding_window",
        "qk_mult",
    ):
        assert getattr(back, field) == getattr(cfg, field), field
    assert back.inferred_head_dim == cfg.inferred_head_dim

    # The serialized config carries one canonical name per field and no dropped alias, while
    # from_hf_config still round-trips it (above) through its tolerant fallback tuples.
    validate_single_name_config(hf.to_dict(), cfg)


def test_snowball_hf_config_does_not_initialize_jax_backend():
    script = textwrap.dedent(
        """
        from jax._src import xla_bridge
        from levanter.models.snowball import SnowballConfig

        cfg = SnowballConfig()
        SnowballConfig.from_hf_config(cfg.to_hf_config(cfg.vocab_size))
        assert not xla_bridge.backends_are_initialized()
        """
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"


def test_snowball_hf_converter_matches_config_class():
    # This is exactly the match HfLmCheckpointConverter.from_hf performs (by HfConfigClass name).
    converter = SnowballConfig().hf_checkpoint_converter()
    assert converter.HfConfigClass is GrugMoeHfConfig


def _expected_state_dict_manifest(cfg: SnowballConfig) -> dict[str, tuple[int, ...]]:
    """Canonical HF keys -> shapes, written out independently of the model's own to_state_dict.

    All Linear weights are stored transposed as HF ``(out, in)``; experts are stacked ``(E, out, in)``.
    """
    d = cfg.hidden_dim
    v = cfg.vocab_size
    n, m, h = cfg.num_heads, cfg.num_kv_heads, cfg.inferred_head_dim
    e = cfg.num_experts
    i_moe = cfg.intermediate_dim
    i_sh = cfg.shared_expert_intermediate_dim
    r = 128  # gated-norm rank
    manifest: dict[str, tuple[int, ...]] = {
        "model.embed_tokens.weight": (v, d),
        "model.embed_norm.weight": (d,),
        "model.embed_gated_norm.down_proj.weight": (r, d),
        "model.embed_gated_norm.up_proj.weight": (d, r),
        "model.norm.weight": (d,),
        "model.final_gated_norm.down_proj.weight": (r, d),
        "model.final_gated_norm.up_proj.weight": (d, r),
        "lm_head.weight": (v, d),
    }
    for li in range(cfg.num_layers):
        p = f"model.layers.{li}"
        manifest.update(
            {
                f"{p}.input_layernorm.weight": (d,),
                f"{p}.attn_gated_norm.down_proj.weight": (r, d),
                f"{p}.attn_gated_norm.up_proj.weight": (d, r),
                f"{p}.self_attn.q_proj.weight": (n * h, d),
                f"{p}.self_attn.k_proj.weight": (m * h, d),
                f"{p}.self_attn.v_proj.weight": (m * h, d),
                f"{p}.self_attn.o_proj.weight": (d, n * h),
                f"{p}.self_attn.attn_gate.weight": (n, d),
                f"{p}.post_attention_layernorm.weight": (d,),
                f"{p}.mlp_gated_norm.down_proj.weight": (r, d),
                f"{p}.mlp_gated_norm.up_proj.weight": (d, r),
                f"{p}.mlp.router.weight": (e, d),
                f"{p}.mlp.router.bias": (e,),
                f"{p}.mlp.experts.gate_proj.weight": (e, i_moe, d),
                f"{p}.mlp.experts.up_proj.weight": (e, i_moe, d),
                f"{p}.mlp.experts.down_proj.weight": (e, d, i_moe),
                f"{p}.shared_expert.gate_proj.weight": (i_sh, d),
                f"{p}.shared_expert.up_proj.weight": (i_sh, d),
                f"{p}.shared_expert.down_proj.weight": (d, i_sh),
            }
        )
    return manifest


def test_snowball_state_dict_key_and_shape_manifest():
    cfg = _tiny_config()
    with jax.set_mesh(compact_grug_mesh(expert_axis_size=1)):
        model = SnowballLMHeadModel.init(Axis("vocab", cfg.vocab_size), cfg, key=jax.random.key(0))
        sd = model.to_state_dict()
    expected = _expected_state_dict_manifest(cfg)
    assert set(sd.keys()) == set(
        expected.keys()
    ), f"missing={set(expected) - set(sd)} unexpected={set(sd) - set(expected)}"
    for key, shape in expected.items():
        assert tuple(sd[key].shape) == shape, f"{key}: {tuple(sd[key].shape)} != {shape}"


def test_snowball_state_dict_roundtrip_is_exact():
    cfg = _tiny_config()
    with jax.set_mesh(compact_grug_mesh(expert_axis_size=1)):
        src = SnowballLMHeadModel.init(Axis("vocab", cfg.vocab_size), cfg, key=jax.random.key(1))
        dst = SnowballLMHeadModel.init(Axis("vocab", cfg.vocab_size), cfg, key=jax.random.key(2))
        sd = src.to_state_dict()
        dst = dst.from_state_dict(sd)

        ids = _device_batched_ids(cfg.vocab_size, 10)
        run = hax.named_jit(lambda m, x: m(x))
        src_logits = np.asarray(run(src, ids).array)
        dst_logits = np.asarray(run(dst, ids).array)
    assert np.array_equal(src_logits, dst_logits), "state-dict round-trip changed logits"


def test_snowball_torch_compatible_state_dict_roundtrip():
    """Exercise the exact serialization path load_pretrained uses (to/from_torch_compatible_state_dict)."""
    cfg = _tiny_config()
    with jax.set_mesh(compact_grug_mesh(expert_axis_size=1)):
        model = SnowballLMHeadModel.init(Axis("vocab", cfg.vocab_size), cfg, key=jax.random.key(4))
        sd = to_torch_compatible_state_dict(model)
        loaded = from_torch_compatible_state_dict(model, sd)
        loaded_sd = to_torch_compatible_state_dict(loaded)
    assert sd.keys() == loaded_sd.keys()
    for key, value in sd.items():
        np.testing.assert_array_equal(np.asarray(loaded_sd[key]), np.asarray(value))


def test_snowball_export_preserves_banked_weights_and_overwrites_existing_output(tmp_path):
    cfg = _tiny_config(num_layers=2, num_experts=4)
    converter = cfg.hf_checkpoint_converter()
    with jax.set_mesh(compact_grug_mesh(expert_axis_size=1)):
        model = SnowballLMHeadModel.init(Axis("vocab", cfg.vocab_size), cfg, key=jax.random.key(4))
        expected = to_torch_compatible_state_dict(model)
        options = dict(save_tokenizer=False, save_reference_code=False, max_shard_size=4096, dtype=jnp.bfloat16)
        converter.save_pretrained(model, str(tmp_path), **options)
        index = json.loads((tmp_path / "model.safetensors.index.json").read_text())
        tensors = {}
        for filename in set(index["weight_map"].values()):
            shard = load_file(tmp_path / filename)
            assert all(index["weight_map"][name] == filename for name in shard)
            assert not tensors.keys() & shard.keys()
            tensors.update(shard)
        assert tensors.keys() == expected.keys() == index["weight_map"].keys()
        for name, value in expected.items():
            wanted = np.asarray(jnp.asarray(value, dtype=jnp.bfloat16))
            actual = tensors[name]
            assert actual.shape == wanted.shape and actual.dtype == wanted.dtype, name
            assert actual.tobytes() == wanted.tobytes(), name
        assert index["metadata"]["total_size"] == sum(value.nbytes for value in tensors.values())
        assert json.loads((tmp_path / "config.json").read_text()) == json.loads(
            json.dumps(cfg.to_hf_config(cfg.vocab_size).to_dict())
        )

        # Ordinary converter callers can intentionally overwrite a completed destination.
        filename = next(iter(index["weight_map"].values()))
        original = (tmp_path / filename).read_bytes()
        (tmp_path / filename).write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        converter.save_pretrained(model, str(tmp_path), **options)
        assert (tmp_path / filename).read_bytes() == original


def test_snowball_requires_explicit_mesh_axes():
    # Snowball reshards with out_sharding= over named specs, which only lower under an explicit
    # mesh; the marin-serve backend reads this to set TrainerConfig.use_explicit_mesh_axes.
    assert SnowballConfig().requires_explicit_mesh_axes is True


def test_snowball_load_pretrained_machinery_is_exact():
    """Snowball initialization and state-dict restore preserve exact logits inside JIT."""
    cfg = _tiny_config()
    Vocab = Axis("vocab", cfg.vocab_size)
    with jax.set_mesh(compact_grug_mesh(expert_axis_size=1)):
        src = SnowballLMHeadModel.init(Vocab, cfg, key=jax.random.key(5))
        state_dict = to_torch_compatible_state_dict(src, prefix="model")
        # Restore donates its input buffers, so keep the source model's weights out of the state dict.
        host_state_dict = jax.device_get(state_dict)
        converter = SimpleNamespace(ignore_prefix="model", load_state_dict=lambda _ref, _dtype: host_state_dict)
        loaded = _load_pretrained_model(
            converter,
            lambda: SnowballLMHeadModel.init(Vocab, cfg, key=jax.random.key(0)),
            ref=None,
            axis_mapping=None,
            dtype=None,
        )

        ids = _device_batched_ids(cfg.vocab_size, 8)
        run = hax.named_jit(lambda m, x: m(x))
        src_logits = np.asarray(run(src, ids).array)
        loaded_logits = np.asarray(run(loaded, ids).array)
    assert np.array_equal(src_logits, loaded_logits), "load_pretrained machinery changed logits"


def test_snowball_moe_runtime_settings_survive_hf_reload():
    cfg = _tiny_config(moe_capacity_factor=4.0, decode_moe_implementation="ring")
    with jax.set_mesh(compact_grug_mesh(expert_axis_size=1)):
        model = SnowballLMHeadModel.init(Axis("vocab", cfg.vocab_size), cfg, key=jax.random.key(3))
    assert {block.mlp.expert_mlp.capacity_factor for block in model.transformer.blocks} == {4.0}
    hf = cfg.to_hf_config(cfg.vocab_size).to_dict()
    assert "moe_capacity_factor" not in hf and "capacity_factor" not in hf and "decode_moe_implementation" not in hf
    reloaded = SnowballConfig.from_hf_config(cfg.to_hf_config(cfg.vocab_size))
    restored = preserve_hf_runtime_settings(reloaded, cfg)
    assert restored.moe_capacity_factor == 4.0
    assert restored.decode_moe_implementation == "ring"


@pytest.mark.multidevice
@pytest.mark.parametrize("packed_experts", [False, True])
def test_snowball_decode_can_force_grouped_ring(packed_experts):
    with use_test_devices(2) as devices:
        # Compare vector and grouped products at the same FP32 precision on GPUs.
        with jax.set_mesh(_two_expert_mesh(devices)), jax.default_matmul_precision("highest"):
            cfg = _tiny_config(moe_implementation="ring", moe_capacity_factor=1.0)
            inputs = jnp.arange(2 * cfg.hidden_dim, dtype=jnp.float32).reshape(2, 1, cfg.hidden_dim)
            valid = jnp.ones(2, dtype=jnp.bool_)
            decode = jax.jit(lambda mlp, x, valid: mlp.decode(x, valid, return_routes=True))

            def run(config):
                mlp = SnowballMoEMLP.init(config, key=random.key(17))
                if packed_experts:
                    mlp = replace(mlp, expert_mlp=mlp.expert_mlp.with_packed_gate_up())
                # The two kernels agree numerically. Only selected dispatch slices a single down projection.
                hlo = decode.lower(mlp, inputs, valid).as_text()
                matrix = f"tensor<1x{cfg.intermediate_dim}x{cfg.hidden_dim}xf32>"
                selected = any("stablehlo.dynamic_slice" in line and matrix in line for line in hlo.splitlines())
                return decode(mlp, inputs, valid), selected

            automatic, selected = run(cfg)
            grouped, forced_selected = run(replace(cfg, decode_moe_implementation="ring"))
            assert selected and not forced_selected
            assert automatic.routes is not None and grouped.routes is not None
            np.testing.assert_array_equal(automatic.routes, grouped.routes)
            np.testing.assert_allclose(automatic.output, grouped.output, rtol=1e-5, atol=1e-5)


def _two_expert_mesh(devices: list[jax.Device]) -> Mesh:
    return Mesh(
        np.asarray(devices).reshape(1, 1, 2, 1, 1),
        ("replica_dcn", "data", "expert", "context", "model"),
        axis_types=(AxisType.Explicit,) * 5,
    )


def test_snowball_training_reports_capacity_drops():
    cfg = _tiny_config(num_layers=2, num_experts_per_token=1, moe_implementation="ring", moe_capacity_factor=1.0)
    with use_test_devices(2) as devices:
        with jax.set_mesh(_two_expert_mesh(devices)):
            model = SnowballLMHeadModel.init(Axis("vocab", cfg.vocab_size), cfg, key=jax.random.key(3))
            biases = tuple(jnp.arange(cfg.num_experts, dtype=jnp.float32) * 100 for _ in range(cfg.num_layers))
            model = eqx.tree_at(
                lambda m: tuple(block.mlp.router_bias for block in m.transformer.blocks), model, biases
            )
            tokens = jnp.arange(16, dtype=jnp.int32).reshape(2, 8)

            def microbatch(length: int) -> LmExample:
                segments = jnp.where(jnp.arange(tokens.shape[-1]) < length, 0, -1)
                mask = GrugAttentionMask.causal().with_segment_ids(segments)
                return LmExample(tokens, jnp.ones(tokens.shape), mask)

            example = microbatch(8)
            loss_kwargs = dict(reduction=None, logsumexp_weight=1e-4, logit_soft_cap=2.0)
            measure = hax.named_jit(lambda m, e: m.next_token_loss_and_metrics(e, **loss_kwargs))
            loss, metrics = measure(model, example)
            plain = hax.named_jit(lambda m, e: m.compute_next_token_loss(e, **loss_kwargs))(model, example)
            np.testing.assert_allclose(loss, plain, rtol=1e-6)
            # All assignments target the same shard. It has half of the configured capacity.
            metric = metrics[_DROPPED_ASSIGNMENT_FRACTION]
            assert metric.reduction is ReductionType.MEAN
            assert float(metric) == 0.5

            # Each layer drops 8 of 16 assignments in the full batch and none of 4 in the short one.
            _, short = measure(model, microbatch(2))
            _, padding = measure(model, microbatch(0))
            combined = fold(metric, short[_DROPPED_ASSIGNMENT_FRACTION])
            assert float(combined) == pytest.approx(8 / 20)
            assert float(fold(combined, padding[_DROPPED_ASSIGNMENT_FRACTION])) == pytest.approx(8 / 20)


def test_snowball_drop_fraction_supports_large_batches():
    # The 32-node SFT batch has 6,979,321,856 possible assignments across the layers.
    config = _tiny_config(num_layers=26, num_experts_per_token=4)

    @jax.jit
    def fraction(dropped):
        shape = (256, 262_144)
        example = LmExample(jnp.zeros(shape, dtype=jnp.int32), jnp.ones(shape))
        # Stub the activation and loss helpers to isolate the large-batch metric.
        model = SimpleNamespace(
            config=config,
            Pos=config.max_Pos,
            _activations=lambda *args, **kwargs: (None, None, SimpleNamespace(dropped=dropped)),
            _loss_from_activations=lambda *args, **kwargs: jnp.float32(0),
        )
        _, metrics = SnowballLMHeadModel.next_token_loss_and_metrics(model, example)
        return metrics[_DROPPED_ASSIGNMENT_FRACTION]

    assert float(fraction(jnp.array([1_744_830_464, 1_744_830_464], dtype=jnp.int32))) == 0.5


def test_hf_reload_keeps_router_combine_fp32():
    requested = _tiny_config(router_combine_fp32=True)
    reloaded = SnowballConfig.from_hf_config(requested.to_hf_config(requested.vocab_size))
    assert not reloaded.router_combine_fp32
    assert preserve_hf_runtime_settings(reloaded, requested).router_combine_fp32


def test_snowball_fp32_activations_is_a_runtime_setting():
    """The runtime flag stays out of HF metadata and rejects the BF16-only fused backend."""
    cfg = _tiny_config(fp32_activations=True)
    hf = cfg.to_hf_config(cfg.vocab_size).to_dict()
    assert "fp32_activations" not in hf
    with pytest.raises(ValueError, match="fp32_activations"):
        _tiny_config(fp32_activations=True, moe_implementation="sonic_cute")


def _bf16(key, shape, scale):
    return (scale * jax.random.normal(key, shape)).astype(jnp.bfloat16)


def _walk_eqns(jaxpr, path: tuple = ()):
    """Yield (enclosing primitive names, eqn) for every eqn, walking nested jaxprs (pjit, custom_jvp, scan, remat,
    cond, shard_map)."""
    for eqn in jaxpr.eqns:
        yield path, eqn
        for value in eqn.params.values():
            for sub in value if isinstance(value, (list, tuple)) else (value,):
                inner = sub.jaxpr if isinstance(sub, jax_core.ClosedJaxpr) else sub
                if isinstance(inner, jax_core.Jaxpr):
                    yield from _walk_eqns(inner, (*path, eqn.primitive.name))


def test_snowball_fp32_activations_round_once():
    """On, GatedNorm and the shared MLP equal their activations computed in FP32 by hand and cast to BF16 once; off,
    they equal the BF16 activations, with no FP32 cast in the program."""
    k = iter(jax.random.split(jax.random.key(0), 8))
    x = _bf16(next(k), (3, 5, 32), 2.0)
    w_down, w_up = _bf16(next(k), (32, 16), 0.5), _bf16(next(k), (16, 32), 0.5)
    w_gate, w_up2, w_down2 = (
        _bf16(next(k), (32, 24), 0.5),
        _bf16(next(k), (32, 24), 0.5),
        _bf16(next(k), (24, 32), 0.5),
    )

    def by_hand(fp32):
        def act(fn, h):
            return fn(h.astype(jnp.float32)).astype(h.dtype) if fp32 else fn(h)

        hidden = act(jax.nn.silu, jnp.einsum("...d,dr->...r", x, w_down))
        gated = x * act(jax.nn.sigmoid, jnp.einsum("...r,rd->...d", hidden, w_up))
        flat = x.reshape(15, 32)
        mlp = jnp.einsum("tm,md->td", act(jax.nn.silu, flat @ w_gate) * (flat @ w_up2), w_down2)
        return gated, mlp.reshape(3, 5, 32)

    with jax.set_mesh(compact_grug_mesh(expert_axis_size=1)):
        outputs = {}
        for flag in (False, True):
            norm = GatedNorm(w_down=w_down, w_up=w_up, fp32_activations=flag)
            mlp = DenseMLP(w_gate=w_gate, w_up=w_up2, w_down=w_down2, fp32_activations=flag)
            outputs[flag] = (norm(x), mlp(x))
            for got, want in zip(outputs[flag], by_hand(flag)):
                assert got.dtype == jnp.bfloat16
                assert np.array_equal(np.asarray(got, np.float32), np.asarray(want, np.float32))
            program = [eqn for _, eqn in _walk_eqns(jax.make_jaxpr(lambda v: norm(v))(x).jaxpr)]
            assert any(e.primitive.name == "convert_element_type" for e in program) == flag
    assert not np.array_equal(np.asarray(outputs[False][0], np.float32), np.asarray(outputs[True][0], np.float32))


def _logistic_sites(jaxpr) -> collections.Counter:
    """Count ``logistic`` eqns (sigmoid; SiLU is ``x * logistic(x)``) by (enclosing primitives, input dtype)."""
    return collections.Counter(
        (path, eqn.invars[0].aval.dtype.name) for path, eqn in _walk_eqns(jaxpr) if eqn.primitive.name == "logistic"
    )


def test_snowball_fp32_activations_cover_every_sigmoid():
    """Traced BF16 forward: with the flag on, every sigmoid and SiLU takes an FP32 input -- the embed/final and block
    GatedNorms, the attention head gate (both ``cond`` branches), the shared MLP and the routed experts
    (``shard_map``). Off, all of them take BF16 and only the router combine (always FP32) does not."""
    sites = {}
    for flag in (False, True):
        cfg = _tiny_config(fp32_activations=flag)
        with jax.set_mesh(compact_grug_mesh(expert_axis_size=1)):
            model = SnowballLMHeadModel.init(Axis("vocab", cfg.vocab_size), cfg, key=jax.random.key(3))
            model = jax.tree.map(lambda a: a.astype(jnp.bfloat16) if a.dtype == jnp.float32 else a, model)
            ids = _device_batched_ids(cfg.vocab_size, 8)
            jaxpr = jax.make_jaxpr(lambda m, i: m(i).array)(model, ids)
        found = _logistic_sites(jaxpr.jaxpr)
        sites[flag] = {
            "top": sum(n for (path, _), n in found.items() if "scan" not in path),
            "head_gate": sum(n for (path, _), n in found.items() if "cond" in path),
            "experts": sum(n for (path, _), n in found.items() if "shard_map" in path),
            "fp32": sum(n for (_, dtype), n in found.items() if dtype == "float32"),
            "total": sum(found.values()),
            "dtypes_by_path": found,
        }
    on, off = sites[True], sites[False]
    # Embed + final GatedNorm (2 SiLU, 2 sigmoid); one scanned block: 2 GatedNorms (4), the head gate in both
    # branches (2), the shared MLP (1), the routed experts (1) and the router combine (1).
    assert (off["top"], off["head_gate"], off["experts"], off["total"]) == (4, 2, 1, 13)
    assert {k: on[k] for k in ("top", "head_gate", "experts", "total")} == {
        k: off[k] for k in ("top", "head_gate", "experts", "total")
    }
    assert on["fp32"] == on["total"]
    assert off["fp32"] == 1, "flag off: only the router combine sigmoid is FP32"
    router = [(path, dtype) for (path, dtype) in off["dtypes_by_path"] if dtype == "float32"]
    assert router and all("scan" in path and "cond" not in path and "shard_map" not in path for path, _ in router)


def _paged_generation_requests(n_generations: int, *, params: SeqDecodingParams | None = None) -> list[Request]:
    if params is None:
        params = SeqDecodingParams.default()
    return [
        Request(
            prompt_tokens=prompt,
            request_id=i,
            decode_params=replace(
                params,
                max_num_tokens=jnp.asarray(len(prompt) + _PAGED_GENERATION_TOKENS, dtype=jnp.int32),
            ),
            n_generations=n_generations,
        )
        for i, prompt in enumerate(_PAGED_GENERATION_PROMPTS)
    ]


@pytest.mark.multidevice
@pytest.mark.timeout(120)
@pytest.mark.parametrize("unroll", [False, True])
def test_snowball_padded_expert_kv_matches_replicated_heads(unroll):
    cfg = _tiny_config(num_layers=2, num_heads=6, num_kv_heads=3)
    serving = InferenceEngineConfig(
        max_seq_len=16,
        max_pages=16,
        max_seqs=4,
        page_size=2,
        max_rounds=2,
        max_queued_tokens=8,
        max_seqs_in_prefill=4,
        max_prefill_size=12,
        compute_dtype=jnp.float32,
        logprob_mode=LogprobMode.POLICY if unroll else LogprobMode.BEHAVIOR,
    )
    with use_cpu_devices(4), jax.set_mesh(compact_grug_mesh(expert_axis_size=4)):
        model = SnowballLMHeadModel.init(Axis("vocab", cfg.vocab_size), cfg, key=random.key(17)).with_paged_attention(
            "reference"
        )
        if unroll:
            model = model.with_unrolled_decode()
        params = replace(SeqDecodingParams.default(), temperature=jnp.float32(0.7), top_p=jnp.float32(0.8))
        requests = _paged_generation_requests(n_generations=1, params=params)
        replicated = InferenceEngine.from_model_with_config(model, tokenizer=None, config=serving, axis_resources={})
        sharded = InferenceEngine.from_model_with_config(
            model.with_expert_sharded_kv(), tokenizer=None, config=serving, axis_resources={}
        )
        for pages in jax.tree.leaves(sharded.gen_state.cache):
            assert pages.sharding.spec[3] == "expert"
            assert pages.shape[3] == 8  # Four padded heads, each containing K and V.
        expected = replicated.generate(requests)
        actual = sharded.generate(requests)
        assert actual.tokens == expected.tokens
        np.testing.assert_allclose(actual.logprobs, expected.logprobs, atol=1e-6, rtol=0)


@pytest.mark.multidevice
def test_snowball_default_kv_heads_follow_model_axis():
    cfg = _tiny_config(num_layers=2)
    with use_cpu_devices(2), jax.set_mesh(compact_grug_mesh(model_axis_size=2)):
        model = SnowballLMHeadModel.init(Axis("vocab", cfg.vocab_size), cfg, key=random.key(17))
        engine = InferenceEngine.from_model_with_config(
            model,
            tokenizer=None,
            config=InferenceEngineConfig(max_seq_len=16, max_pages=8, max_seqs=2, page_size=2),
            axis_resources={},
        )
        for pages in jax.tree.leaves(engine.gen_state.cache):
            assert pages.sharding.spec[3] == "model"


@pytest.mark.timeout(120)
@pytest.mark.parametrize("model_axis_size,expert_axis_size", [(1, 1), (2, 1), (1, 2)])
@pytest.mark.parametrize(
    "max_tokens_per_round,n_generations,configure_decode,window_pages,packed_experts",
    [
        # On two expert shards, widths 2 and 4 exercise selected and grouped dispatch respectively.
        pytest.param(2, 1, None, None, False, id="scan"),
        pytest.param(4, 2, None, None, True, id="scan-clone-packed"),
        pytest.param(4, 1, SnowballLMHeadModel.with_unrolled_decode, None, False, id="unroll"),
        pytest.param(2, 1, SnowballLMHeadModel.with_unrolled_decode, None, True, id="unroll-packed"),
        pytest.param(4, 1, SnowballLMHeadModel.with_split_decode_cache, None, False, id="split_cache"),
        pytest.param(2, 2, SnowballLMHeadModel.with_split_decode_cache, None, True, id="split_cache-clone-packed"),
        pytest.param(2, 1, None, 22, True, id="compact_window-packed"),
    ],
)
def test_snowball_paged_generation_matches_full_forward(
    model_axis_size,
    expert_axis_size,
    max_tokens_per_round,
    n_generations,
    configure_decode,
    window_pages,
    packed_experts,
):
    cfg = _tiny_config(num_layers=2, sliding_window=3)
    with use_test_devices(model_axis_size * expert_axis_size) as devices:
        mesh = Mesh(
            np.asarray(devices).reshape(1, 1, expert_axis_size, 1, model_axis_size),
            ("replica_dcn", "data", "expert", "context", "model"),
            axis_types=(AxisType.Explicit,) * 5,
        )
        with jax.set_mesh(mesh):
            reference = SnowballLMHeadModel.init(Axis("vocab", cfg.vocab_size), cfg, key=random.key(17))
            model = reference
            if packed_experts:
                state = reference.to_state_dict()
                model = reference.with_packed_experts().from_state_dict(state)
                assert all(block.mlp.expert_mlp.w_up is None for block in model.transformer.blocks)
                exported = model.to_state_dict()
                assert exported.keys() == state.keys()
                for name, value in exported.items():
                    np.testing.assert_array_equal(value, state[name])
            if configure_decode is not None:
                model = configure_decode(model)
            if window_pages is not None and expert_axis_size > 1:
                model = model.with_expert_sharded_kv()
            engine = InferenceEngine.from_model_with_config(
                model,
                tokenizer=None,
                config=InferenceEngineConfig(
                    max_seq_len=16,
                    max_pages=32 if window_pages else 16,
                    window_cache_max_pages=window_pages,
                    max_rounds=2,
                    max_tokens_per_round=max_tokens_per_round,
                    page_size=2,
                    compute_dtype=jnp.float32,
                    max_seqs=4,
                    max_queued_tokens=8,
                    max_seqs_in_prefill=2,
                    max_prefill_size=12,
                ),
            )
            requests = _paged_generation_requests(n_generations)
            if window_pages is not None:
                layers = engine.gen_state.cache
                assert layers[0].kv_pages.array.shape[0] == 22
                assert layers[1].kv_pages.array.shape[0] == 32
                if expert_axis_size > 1:
                    assert all(layer.kv_pages.array.sharding.spec[2] == "expert" for layer in layers)
            result = engine.generate(requests)
            assert result.logprobs is not None
            for prompt, generated, scores in zip(
                [prompt for prompt in _PAGED_GENERATION_PROMPTS for _ in range(n_generations)],
                result.tokens,
                result.logprobs,
                strict=True,
            ):
                assert len(generated) == _PAGED_GENERATION_TOKENS
                full_tokens = prompt + generated
                # The teacher-forced forward uses one copy per batch shard.
                token_rows = jnp.broadcast_to(jnp.asarray(full_tokens), (expert_axis_size, len(full_tokens)))
                logits = reference(hax.named(token_rows, ("batch", "position"))).array
                next_logits = logits[0, len(prompt) - 1 : -1]
                expected = jnp.argmax(next_logits, axis=-1)
                np.testing.assert_array_equal(generated, expected)
                logprobs = jax.nn.log_softmax(next_logits, axis=-1)
                np.testing.assert_allclose(
                    scores, logprobs[jnp.arange(_PAGED_GENERATION_TOKENS), expected], atol=1e-5, rtol=1e-5
                )


def test_snowball_forward_shapes_and_finite():
    cfg = _tiny_config()
    with jax.set_mesh(compact_grug_mesh(expert_axis_size=1)):
        model = SnowballLMHeadModel.init(Axis("vocab", cfg.vocab_size), cfg, key=jax.random.key(3))
        ids = _device_batched_ids(cfg.vocab_size, 8)
        logits = hax.named_jit(lambda m, x: m(x))(model, ids)
    assert logits.axes[-1].name == "vocab" and logits.axes[-1].size == cfg.vocab_size
    assert bool(jnp.all(jnp.isfinite(logits.array)))


def test_snowball_route_observer_is_output_identical():
    cfg = _tiny_config()
    with jax.set_mesh(compact_grug_mesh(expert_axis_size=1)):
        model = SnowballLMHeadModel.init(Axis("vocab", cfg.vocab_size), cfg, key=jax.random.key(3))
        ids = _device_batched_ids(cfg.vocab_size, 8)
        plain = hax.named_jit(lambda m, x: m.activations(x))(model, ids)
        observed, routes = hax.named_jit(lambda m, x: m.activations_with_routes(x))(model, ids)

        # Layer 0's routes, recomputed by hand from the block's own pieces.
        tf = model.transformer
        tokens = ids.array
        hidden = tf.embed_gated_norm(tf.embed_norm(tf.token_embed.at[tokens].get(out_sharding=_activation_spec())))
        block = tf.blocks[0]
        short_mask = GrugAttentionMask(is_causal=True, sliding_window=cfg.sliding_window)
        x = hidden + block.attn(block.attn_gated_norm(block.rms_attn(hidden)), short_mask, disable_rope=False)
        mlp_in = block.mlp_gated_norm(block.rms_mlp(x))
        logits = jnp.einsum("bsd,de->bse", mlp_in, block.mlp.router).astype(jnp.float32) + block.mlp.router_bias
        expected = jax.lax.top_k(logits, cfg.num_experts_per_token + 1)[1][..., :-1]

    routes, expected = np.asarray(jax.device_get(routes)), np.asarray(jax.device_get(expected))
    assert np.array_equal(np.asarray(jax.device_get(plain.array)), np.asarray(jax.device_get(observed.array)))
    assert routes.shape == (cfg.num_layers, tokens.shape[0], tokens.shape[1], cfg.num_experts_per_token)
    assert ((routes >= 0) & (routes < cfg.num_experts)).all()
    np.testing.assert_array_equal(routes[0], expected)


def test_fp32_router_dot_preserves_a_route_lost_to_bfloat16_rounding():
    cfg = _tiny_config(router_dot_fp32=True, num_experts=4, num_experts_per_token=1)
    with jax.set_mesh(compact_grug_mesh(expert_axis_size=1)):
        model = SnowballMoEMLP.init(cfg, key=jax.random.key(23))
        # BF16 rounds 1 + 1/256 to 1 before bias is added. Native FP32
        # router bias then makes expert 1 win; the FP32 dot must retain expert 0.
        router = jnp.zeros((cfg.hidden_dim, cfg.num_experts), jnp.float32)
        router = router.at[0, :2].set(1).at[1, 0].set(1 / 256)
        model = replace(model, router=router, router_bias=jnp.array([0, 0.001, -10, -10], jnp.float32))
        compute = with_field_dtype_overrides(
            jmp.get_policy("p=f32,c=bf16"), {"router_bias": jnp.dtype("float32")}
        ).cast_to_compute(model)
        inputs = jnp.zeros((1, 1, cfg.hidden_dim), jnp.bfloat16).at[0, 0, :2].set(1)
        # Keep primitive boundaries explicit: XLA may fuse the BF16 dot's
        # following FP32 conversion into a CPU dot with an FP32 accumulator.
        routes = lambda value: value.with_routes(inputs)[1]
        high = routes(compute)
        low = routes(replace(compute, cfg=replace(cfg, router_dot_fp32=False)))
    np.testing.assert_array_equal(high, [[[0]]])
    np.testing.assert_array_equal(low, [[[1]]])


def test_snowball_router_combine_fp32_rounds_the_weighted_sum_once():
    cfg = _tiny_config(num_experts=4, num_experts_per_token=2, moe_implementation="scatter")
    mesh = Mesh(
        np.asarray(jax.devices()[:1]).reshape(1, 1, 1, 1, 1),
        ("replica_dcn", "data", "expert", "context", "model"),
        axis_types=(AxisType.Explicit,) * 5,
    )
    with jax.set_mesh(mesh):
        inputs = jnp.zeros((1, 1, cfg.hidden_dim), jnp.bfloat16).at[0, 0, 0].set(1)
        router = jnp.zeros((cfg.hidden_dim, cfg.num_experts)).at[0].set(jnp.array([0.25, 0, -4, -4]))
        compute = jmp.get_policy("p=f32,c=bf16")
        outputs = []
        for flag in (True, False):
            model = SnowballMoEMLP.init(replace(cfg, router_combine_fp32=flag), key=jax.random.key(0))
            experts = model.expert_mlp
            # SiLU(16) rounds to 16 in BF16. With up=1, the down projection
            # gives exact expert outputs +1 and -1 in the first coordinate.
            experts = replace(
                experts,
                w_gate=jnp.zeros(experts.w_gate.shape).at[:2, 0, 0].set(16),
                w_up=jnp.zeros(experts.w_up.shape).at[:2, 0, 0].set(1),
                w_down=jnp.zeros(experts.w_down.shape).at[:2, 0, 0].set(jnp.array([1 / 16, -1 / 16])),
            )
            model = compute.cast_to_compute(replace(model, router=router, expert_mlp=experts))
            outputs.append(model(inputs)[0, 0, 0])

    # The two selected logits are 1/4 and 0. Their normalized sigmoid
    # weights multiply +1 and -1, so the combine is their difference.
    sigmoid = 1 / (1 + math.exp(-0.25))
    reference = 2.5 * (sigmoid - 0.5) / (sigmoid + 0.5)
    high, low = outputs
    assert high.dtype == low.dtype == jnp.bfloat16
    assert high.item() == jnp.asarray(reference, dtype=jnp.bfloat16).item()
    assert abs(high.item() - reference) < abs(low.item() - reference)


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"model_type": "llama"}, "model_type"),
        ({"grugmoe_attention_mode": "experimental"}, "grugmoe_attention_mode"),
        ({"grugmoe_artifact_schema_version": 999}, "schema"),
        ({"disable_pko": False}, "disable_pko"),
        ({"disable_long_rope": False}, "disable_long_rope"),
    ],
)
def test_snowball_rejects_off_recipe(overrides, message):
    cfg = _tiny_config()
    hf = cfg.to_hf_config(cfg.vocab_size)
    for k, val in overrides.items():
        setattr(hf, k, val)
    with pytest.raises(ValueError, match=message):
        SnowballConfig.from_hf_config(hf)


@pytest.mark.multidevice
def test_snowball_load_path_multidevice_sharding():
    """The load-path forward must survive a data-sharded mesh (regression for the 67B router_bias).

    ``g()``-loaded leaves (norm weights, router_bias) inherit the sharding of the incoming state
    dict, and a safetensors load auto-shards ``[E]``/``[D]`` tensors over ``data`` when the size
    divides the axis. On a single device this is invisible; with multiple devices,
    ``router_logits + router_bias`` was illegally sharded. Force-shards the state dict like
    safetensors on a data-parallel mesh to reproduce the condition.
    """
    with use_test_devices(4) as devices:
        # Four data shards are enough to reproduce the sharded router_bias placement (E=16).
        cfg = SnowballConfig(
            vocab_size=128,
            hidden_dim=64,
            intermediate_dim=64,
            shared_expert_intermediate_dim=64,
            num_experts=16,
            num_experts_per_token=4,
            num_layers=3,
            num_heads=8,
            num_kv_heads=4,
            head_dim=16,
            max_seq_len=32,
            sliding_window=4,
            qk_mult=1.37,
            layer_norm_eps=1e-5,
            initializer_std=0.02,
            attention_implementation="reference",
        )
        Vocab = Axis("vocab", cfg.vocab_size)
        mesh = Mesh(
            np.asarray(devices).reshape(1, 4, 1, 1, 1),
            ("replica_dcn", "data", "expert", "context", "model"),
            axis_types=(AxisType.Explicit,) * 5,
        )
        Batch = Axis("batch", len(devices))
        Pos = Axis("position", 8)
        ids = hax.named(
            (jnp.arange(Batch.size * Pos.size, dtype=jnp.int32) % cfg.vocab_size).reshape(Batch.size, Pos.size),
            (Batch, Pos),
        )

        def like_safetensors(v):
            # Auto-shard the leading axis on data when it divides 4, else replicate (mimics the
            # placement of freshly-read safetensors that broke the 67B).
            v = jnp.asarray(v)
            spec = P("data") if v.ndim >= 1 and v.shape[0] % len(devices) == 0 else P()
            return jax.device_put(v, NamedSharding(mesh, spec))

        with set_mesh(mesh):
            src = SnowballLMHeadModel.init(Vocab, cfg, key=jax.random.PRNGKey(1))
            sd = {k: like_safetensors(v) for k, v in to_torch_compatible_state_dict(src).items()}
            ref = np.asarray(hax.named_jit(lambda m, x: m(x))(src, ids).array)
            template = eqx.filter_eval_shape(SnowballLMHeadModel.init, Vocab, cfg, key=jax.random.PRNGKey(0))
            loaded = hax.named_jit(lambda t, s: from_torch_compatible_state_dict(t, s))(template, sd)
            got = np.asarray(hax.named_jit(lambda m, x: m(x))(loaded, ids).array)
        assert np.array_equal(ref, got), "data-sharded load-path logits differ from the reference"


def test_snowball_hf_config_loading_allows_distributed_initialization(tmp_path):
    """HF config loading must leave the JAX backend uninitialized for distributed setup."""
    cfg = _tiny_config()
    hf = cfg.to_hf_config(cfg.vocab_size)
    (tmp_path / "config.json").write_text(__import__("json").dumps(hf.to_dict()))

    script = textwrap.dedent(
        """
        import socket
        import sys
        import jax
        # Deliberately do NOT import levanter.models.snowball.
        from transformers import AutoConfig
        from levanter.models.lm_model import LmConfig
        assert "levanter.models.snowball" not in sys.modules
        # from_hf triggers discovery before resolving the HF config; replicate that ordering.
        LmConfig.get_known_choices()
        assert "levanter.models.snowball" in sys.modules, "discovery did not import snowball"
        cfg = AutoConfig.from_pretrained(sys.argv[1])
        assert type(cfg).__name__ == "GrugMoeHfConfig", type(cfg).__name__
        assert cfg.model_type == "grug_moe"
        from levanter.models.snowball import SnowballConfig
        SnowballConfig.from_hf_config(cfg)
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        jax.distributed.initialize(coordinator_address=f"127.0.0.1:{port}", num_processes=1, process_id=0)
        assert jax.distributed.is_initialized()
        jax.distributed.shutdown()
        print("OK")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"stdout={result.stdout}\nstderr={result.stderr}"
    assert "OK" in result.stdout


@pytest.mark.timeout(120)
@pytest.mark.multidevice
def test_snowball_context_parallel_values_and_gradients_match_data_parallel():
    with use_test_devices(8) as devices:
        cfg = SnowballConfig(
            vocab_size=32,
            hidden_dim=16,
            intermediate_dim=16,
            shared_expert_intermediate_dim=16,
            num_experts=4,
            num_experts_per_token=2,
            num_layers=2,
            num_heads=2,
            num_kv_heads=1,
            head_dim=8,
            max_seq_len=8,
            sliding_window=4,
            attention_implementation="reference",
            moe_implementation="ring",
        )
        ids = hax.named(
            jnp.arange(32, dtype=jnp.int32).reshape(4, 8),
            (Axis("batch", 4), Axis("position", 8)),
        )
        axes = ("replica_dcn", "data", "expert", "context", "model")

        def run(shape):
            mesh = Mesh(
                np.asarray(devices[: int(np.prod(shape))]).reshape(shape),
                axes,
                axis_types=(AxisType.Explicit,) * len(axes),
            )
            with jax.set_mesh(mesh):
                model = SnowballLMHeadModel.init(Axis("vocab", 32), cfg, key=jax.random.key(0))
                activations = eqx.filter_jit(lambda m: m.activations(ids).array)(model)
                value, grad = eqx.filter_jit(eqx.filter_value_and_grad(lambda m: jnp.mean(m(ids).array)))(model)
            block = grad.transformer.blocks[0]
            return activations.sharding.spec[1], (
                np.asarray(value),
                np.asarray(grad.transformer.token_embed),
                np.asarray(block.attn.w_q),
                np.asarray(block.mlp.expert_mlp.w_gate),
                np.asarray(block.shared.w_gate),
                np.asarray(grad.transformer.output_proj),
            )

        data_axis, reference = run((1, 2, 2, 1, 1))
        assert data_axis is None
        # Four context shards make the flattened token sharding larger than the batch.
        for shape in [(1, 1, 2, 2, 1), (1, 1, 2, 4, 1)]:
            context_axis, sharded = run(shape)
            assert context_axis == "context"
            for expected, actual in zip(reference, sharded, strict=True):
                np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-4)


@pytest.mark.timeout(120)
@pytest.mark.multidevice
def test_snowball_hf_init_trains_with_context_and_expert_parallelism():
    with use_test_devices(4):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            hf_path = root / "hf"
            hf_path.mkdir()
            tokenizer = Tokenizer(
                models.WordLevel(
                    vocab={"<pad>": 0, "<eos>": 1, **{f"t{i}": i for i in range(2, 64)}},
                    unk_token="<pad>",
                )
            )
            tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
            fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="<pad>", eos_token="<eos>")
            fast.save_pretrained(hf_path)
            model_cfg = SnowballConfig(
                vocab_size=64,
                hidden_dim=32,
                intermediate_dim=32,
                shared_expert_intermediate_dim=32,
                num_experts=8,
                num_experts_per_token=2,
                num_layers=1,
                num_heads=4,
                num_kv_heads=2,
                head_dim=8,
                max_seq_len=8,
                sliding_window=4,
                attention_implementation="reference",
                tokenizer=str(hf_path),
            )
            mesh = MeshConfig(
                axes={"data": -1, "replica": 1, "model": 1, "context": 2, "expert": 2},
                compute_mapping={
                    "batch": ["replica_dcn", "data", "expert"],
                    "position": "context",
                    "vocab": "model",
                },
            )
            trainer_cfg = TrainerConfig(
                id="local-snowball-sft",
                mesh=mesh,
                use_explicit_mesh_axes=True,
                train_batch_size=max(8, jax.device_count()),
                per_device_parallelism=1,
                num_train_steps=1,
                max_eval_batches=1,
                tracker=JsonFileTrackerConfig(output_path=str(root)),
                checkpointer=CheckpointerConfig(base_path=str(root / "ckpts")),
                require_accelerator=False,
                distributed=DistributedConfig(initialize_jax_distributed=False),
                log_jaxprs=False,
                log_xla_hlo=False,
            )
            with set_mesh(trainer_cfg.device_mesh):
                model = SnowballLMHeadModel.init(Axis("vocab", 64), model_cfg, key=random.key(0))
                model_cfg.hf_checkpoint_converter().replaced(tokenizer=fast).save_pretrained(
                    model,
                    str(hf_path),
                    save_tokenizer=False,
                    save_reference_code=False,
                )
            import_hf(
                ImportHfConfig(
                    hf_checkpoint=str(hf_path),
                    output_path=str(root / "native-checkpoint"),
                    model=model_cfg,
                    use_hf_model_config=False,
                    tokenizer=str(hf_path),
                    dtype="bfloat16",
                    subpath="model",
                    emit_padded_tokenizer=True,
                )
            )
            with set_mesh(trainer_cfg.device_mesh):
                template = eqx.filter_eval_shape(
                    SnowballLMHeadModel.init, Axis("vocab", 64), model_cfg, key=random.key(0)
                )
                restored = load_checkpoint(
                    template,
                    str(root / "native-checkpoint"),
                    subpath="model",
                    mesh=trainer_cfg.device_mesh,
                )
                expert_spec = restored.transformer.blocks[0].mlp.expert_mlp.w_gate.sharding.spec
                assert expert_spec == P("expert", ("data", "context"), "model"), expert_spec
                optimizer = AdamConfig(learning_rate=5e-5).build(1)
                state = named_jit(
                    lambda model: TrainerState.init(optimizer, model, key=random.key(1)),
                    axis_resources=trainer_cfg.parameter_axis_mapping,
                    out_axis_resources=trainer_cfg.parameter_axis_mapping,
                )(restored)
                expert_shape = restored.transformer.blocks[0].mlp.expert_mlp.w_gate.shape
                moment_specs = [
                    leaf.sharding.spec
                    for leaf in jax.tree.leaves(state.opt_state)
                    if isinstance(leaf, jax.Array) and leaf.shape == expert_shape
                ]
                assert moment_specs and all(
                    "expert" in spec and ("data", "context") in spec for spec in moment_specs
                ), moment_specs
            with local_cpu_mesh():
                examples = [LmExample.causal(jnp.arange(8, dtype=jnp.int32) + 2) for _ in range(16)]
            data = LmDataConfig(
                components={
                    "direct": DirectDatasetComponent(
                        datasets={"train": ListAsyncDataset(examples), "validation": ListAsyncDataset(examples)}
                    )
                },
                tokenizer=str(hf_path),
            )
            main(
                TrainLmConfig(
                    data=data,
                    model=model_cfg,
                    initialize_from_hf=str(hf_path),
                    token_weighted_accumulation=True,
                    optimizer=AdamConfig(learning_rate=5e-5),
                    trainer=trainer_cfg,
                )
            )
            with (root / "eval_results.json").open() as handle:
                metrics = json.load(handle)
            assert math.isfinite(metrics["train/loss"])
            assert math.isfinite(metrics["eval/loss"])
            native_trainer = replace(
                trainer_cfg,
                id="local-snowball-native-sft",
                tracker=JsonFileTrackerConfig(output_path=str(root / "native")),
                checkpointer=CheckpointerConfig(base_path=str(root / "native-ckpts")),
            )
            main(
                TrainLmConfig(
                    data=data,
                    model=model_cfg,
                    initialize_model_from_checkpoint_path=str(root / "native-checkpoint"),
                    optimizer=AdamConfig(learning_rate=5e-5),
                    trainer=native_trainer,
                )
            )
            with (root / "native" / "eval_results.json").open() as handle:
                native_metrics = json.load(handle)
            assert math.isfinite(native_metrics["train/loss"])
            assert math.isfinite(native_metrics["eval/loss"])


@pytest.mark.timeout(120)
@pytest.mark.multidevice
def test_hf_config_reload_keeps_fp32_router_settings(tmp_path):
    with use_test_devices(4):
        hf_path = tmp_path / "hf"
        tokenizer = Tokenizer(
            models.WordLevel(vocab={"<pad>": 0, "<eos>": 1, **{f"t{i}": i for i in range(2, 64)}}, unk_token="<pad>")
        )
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="<pad>", eos_token="<eos>")
        fast.save_pretrained(hf_path)
        config = _tiny_config(
            vocab_size=64,
            hidden_dim=32,
            intermediate_dim=32,
            shared_expert_intermediate_dim=32,
            num_layers=1,
            head_dim=8,
            max_seq_len=128,
            router_dot_fp32=True,
            tokenizer=str(hf_path),
        )
        # HF metadata chooses the platform kernel; test reload separately from
        # context sharding, which has its unchanged reference-backend test above.
        trainer = TrainerConfig(
            id="hf-config-override-regression",
            mesh=MeshConfig(
                axes={"data": -1, "replica": 1, "model": 1, "context": 1, "expert": 2},
                compute_mapping={"batch": ["replica_dcn", "data", "expert"], "vocab": "model"},
            ),
            field_dtype_overrides={"router_bias": jnp.dtype("float32")},
            use_explicit_mesh_axes=True,
            train_batch_size=max(8, jax.device_count()),
            per_device_parallelism=1,
            num_train_steps=1,
            max_eval_batches=1,
            require_accelerator=False,
            tracker=JsonFileTrackerConfig(output_path=str(tmp_path)),
            checkpointer=CheckpointerConfig(base_path=str(tmp_path / "ckpts")),
            distributed=DistributedConfig(initialize_jax_distributed=False),
            log_jaxprs=False,
            log_xla_hlo=False,
        )
        with set_mesh(trainer.device_mesh):
            model = SnowballLMHeadModel.init(Axis("vocab", 64), config, key=random.key(0))
            config.hf_checkpoint_converter().replaced(tokenizer=fast).save_pretrained(
                model,
                str(hf_path),
                save_tokenizer=False,
                save_reference_code=False,
            )
        with local_cpu_mesh():
            examples = [LmExample.causal(jnp.arange(128, dtype=jnp.int32) % 62 + 2) for _ in range(16)]
        main(
            TrainLmConfig(
                data=LmDataConfig(
                    tokenizer=str(hf_path),
                    components={
                        "direct": DirectDatasetComponent(
                            datasets={"train": ListAsyncDataset(examples), "validation": ListAsyncDataset(examples)},
                        )
                    },
                ),
                model=config,
                initialize_from_hf=str(hf_path),
                use_hf_model_config=True,
                trainer=trainer,
                optimizer=AdamConfig(learning_rate=5e-5),
            )
        )
        metrics = json.loads((tmp_path / "eval_results.json").read_text())
        assert math.isfinite(metrics["train/loss"])
        assert 0.0 <= metrics[f"train/{_DROPPED_ASSIGNMENT_FRACTION}"] <= 1.0
        assert math.isfinite(metrics["eval/loss"])


def test_fp32_router_training_rejects_missing_fp32_bias_before_loading(tmp_path):
    config = TrainLmConfig(
        model=_tiny_config(router_dot_fp32=True),
        data=LmDataConfig(tokenizer=str(tmp_path)),
    )
    with pytest.raises(ValueError, match="field_dtype_overrides to map router_bias to float32"):
        main(config)


@pytest.mark.parametrize("separate_key_axis", [False, True])
def test_snowball_packed_conversations_are_isolated(separate_key_axis):
    cfg = _tiny_config()
    ids = _device_batched_ids(cfg.vocab_size, 8)
    segments = hax.named(jnp.broadcast_to(jnp.array([0, 0, 0, 0, 1, 1, 1, 1]), ids.array.shape), ids.axes)
    key_segments = segments.rename({"position": "key_position"}) if separate_key_axis else segments
    mask = AttentionMask.causal().with_segment_ids(segments, key_segments)
    changed = hax.named(ids.array.at[:, :4].set((ids.array[:, :4] + 13) % cfg.vocab_size), ids.axes)
    with jax.set_mesh(compact_grug_mesh(expert_axis_size=1)):
        model = SnowballLMHeadModel.init(Axis("vocab", cfg.vocab_size), cfg, key=jax.random.key(9))
        forward = eqx.filter_jit(lambda m, tokens: m.activations(tokens, mask).array)
        before = np.array(forward(model, ids))
        after = np.array(forward(model, changed))
        observe = eqx.filter_jit(lambda m, tokens: m.activations_with_routes(tokens, mask)[0].array)
        np.testing.assert_array_equal(observe(model, ids), before)
        np.testing.assert_array_equal(observe(model, changed), after)
    assert not np.allclose(before[:, :4], after[:, :4])
    np.testing.assert_allclose(before[:, 4:], after[:, 4:], atol=1e-5, rtol=1e-5)


@pytest.mark.timeout(180)
@pytest.mark.multidevice
@pytest.mark.parametrize(
    "implementation,sequence_length,head_dim",
    [
        ("reference", 48, 12),
        # 48 forces three blocks of 16, so xla_flash cannot fall back to reference attention.
        ("xla_flash", 48, 12),
        pytest.param("tpu_splash", 512, 64, marks=pytest.mark.tpu),
        ("gpu_fa4_cute", 1024, 64),
    ],
)
def test_snowball_packed_context_parallel_hidden_states_and_loss_are_isolated(
    implementation, sequence_length, head_dim
):
    if implementation == "tpu_splash" and jax.default_backend() != "tpu":
        pytest.skip("Splash requires TPU hardware")
    if implementation == "gpu_fa4_cute" and jax.default_backend() != "gpu":
        pytest.skip("FA4/CuTe requires GPU hardware")
    with use_test_devices(4) as devices:
        cfg = _tiny_config(
            num_layers=2,  # One sliding-window layer and one full-causal layer.
            head_dim=head_dim,
            max_seq_len=sequence_length,
            sliding_window=sequence_length // 2,
            attention_implementation=implementation,
            # The default capacity is dropless; drops would couple tokens independently of attention.
            moe_implementation="ring",
        )
        Batch, Pos = Axis("batch", 4), Axis("position", sequence_length)
        ids = hax.named(jnp.arange(Batch.size * Pos.size).reshape(Batch.size, Pos.size) % cfg.vocab_size, (Batch, Pos))
        # Different boundaries per row, away from CP shard and kernel tile boundaries.
        boundaries = jnp.array([sequence_length // 3 + i for i in range(Batch.size)])[:, None]
        later = jnp.arange(Pos.size)[None, :] >= boundaries
        segments = hax.named(later.astype(jnp.int32), ids.axes)
        packed = AttentionMask.causal().with_segment_ids(segments, segments.rename({"position": "key_position"}))
        single = AttentionMask.causal().with_segment_ids(hax.zeros(ids.axes, dtype=jnp.int32))
        changed = hax.named(jnp.where(later, ids.array, (ids.array + 13) % cfg.vocab_size), ids.axes)
        # Score only next-token predictions wholly inside the second document.
        weights = hax.named((later & (jnp.arange(Pos.size)[None, :] < Pos.size - 1)).astype(jnp.float32), ids.axes)
        for context in (1, 4):
            mesh = Mesh(
                np.asarray(devices[:context]).reshape(1, 1, 1, context, 1),
                ("replica_dcn", "data", "expert", "context", "model"),
                axis_types=(AxisType.Explicit,) * 5,
            )
            with jax.set_mesh(mesh):
                model = SnowballLMHeadModel.init(Axis("vocab", cfg.vocab_size), cfg, key=jax.random.key(9))
                if implementation in ("tpu_splash", "gpu_fa4_cute"):
                    model = jmp.get_policy("params=float32,compute=bfloat16,output=bfloat16").cast_to_compute(model)

                # BF16 MoE scatters can vary between identical GPU runs. Compile deterministically
                # so their rounding noise cannot masquerade as a cross-document dependency.
                @eqx.filter_jit(compiler_options={"xla_gpu_exclude_nondeterministic_ops": True})
                def forward(model, tokens, mask):
                    hidden = model.activations(tokens, mask).array
                    attn = GrugAttentionMask.causal() if mask is None else grug_attention_mask_from_named(mask)
                    loss = model.compute_next_token_loss(LmExample(tokens.array, weights.array, attn), reduction=None)
                    return hidden, loss

                before = tuple(np.asarray(x) for x in forward(model, ids, packed))
                repeated = forward(model, ids, packed)
                for expected, actual in zip(before, repeated, strict=True):
                    np.testing.assert_array_equal(expected, actual, err_msg="Identical inputs must be deterministic")
                after = tuple(np.asarray(x) for x in forward(model, changed, packed))
                assert not np.allclose(before[0][~np.asarray(later)], after[0][~np.asarray(later)])
                np.testing.assert_array_equal(before[0][np.asarray(later)], after[0][np.asarray(later)])
                np.testing.assert_array_equal(before[1], after[1])
                assert np.all(before[1][np.asarray(weights.array, dtype=bool)] > 0)

                # A single document must preserve the pre-packing causal path bit for bit.
                unpacked = forward(model, ids, None)
                one_document = forward(model, ids, single)
                for expected, actual in zip(unpacked, one_document, strict=True):
                    np.testing.assert_array_equal(expected, actual)


@pytest.mark.timeout(120)
@pytest.mark.multidevice
def test_snowball_capacity_preserves_imbalanced_outputs_and_gradients():
    with use_test_devices(2) as devices:

        def run(expert_axis, capacity):
            mesh = Mesh(
                np.asarray(devices).reshape(1, 2 // expert_axis, expert_axis, 1, 1),
                ("replica_dcn", "data", "expert", "context", "model"),
                axis_types=(AxisType.Explicit,) * 5,
            )
            with jax.set_mesh(mesh):
                cfg = SnowballConfig(
                    hidden_dim=8,
                    intermediate_dim=16,
                    num_experts=4,
                    num_experts_per_token=2,
                    initializer_std=0.2,
                    moe_implementation="ring",
                    moe_capacity_factor=capacity,
                )
                model = SnowballMoEMLP.init(cfg, key=jax.random.key(19))
                # All tokens choose experts on the same destination shard.
                model = eqx.tree_at(lambda m: m.router_bias, model, jnp.array([10.0, 9.0, -10.0, -10.0]))
                inputs = jnp.arange(256, dtype=jnp.float32).reshape(4, 8, 8) / 256
                outputs = eqx.filter_jit(lambda m: m(inputs))(model)
                packed = inputs.reshape(32, 1, 8)
                decoded = eqx.filter_jit(lambda m: m.decode(packed, jnp.ones(32, dtype=bool)))(model)
                _, grad = eqx.filter_jit(eqx.filter_value_and_grad(lambda m: jnp.sum(m(inputs) ** 2)))(model)
                training = [
                    np.asarray(outputs),
                    np.asarray(grad.router),
                    np.asarray(grad.expert_mlp.w_gate),
                    np.asarray(grad.expert_mlp.w_up),
                    np.asarray(grad.expert_mlp.w_down),
                ]
                return training, np.asarray(decoded.output).reshape(inputs.shape)

        reference, _ = run(1, None)
        for preserved, decoded in (run(2, None), run(2, 2)):
            np.testing.assert_allclose(decoded, reference[0], rtol=1e-5, atol=1e-5)
            for actual, expected in zip(preserved, reference, strict=True):
                np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
        dropped, decoded = run(2, 1)
        np.testing.assert_allclose(decoded, reference[0], rtol=1e-5, atol=1e-5)
        assert not np.allclose(dropped[0], reference[0], rtol=1e-5, atol=1e-5)
        assert not np.allclose(dropped[2], reference[2], rtol=1e-5, atol=1e-5)


@pytest.mark.multidevice
def test_snowball_init_preserves_weights_and_shardings_with_sharded_temporaries():
    with use_cpu_devices(8), jax.threefry_partitionable(True):
        # Omit `replica_dcn` so Pembed_vocab/Plm_head also exercise absent-axis dropping.
        sharded_mesh = Mesh(
            np.asarray(jax.devices()).reshape(2, 1, 2, 2),
            ("data", "context", "expert", "model"),
            axis_types=(AxisType.Explicit,) * 4,
        )
        replicated_mesh = Mesh(
            np.asarray(jax.devices()[:1]).reshape(1, 1, 1, 1),
            ("data", "context", "expert", "model"),
            axis_types=(AxisType.Explicit,) * 4,
        )
        cfg = SnowballConfig(
            vocab_size=1024,
            hidden_dim=128,
            intermediate_dim=32,
            shared_expert_intermediate_dim=128,
            num_experts=4,
            num_experts_per_token=2,
            num_layers=1,
            num_heads=4,
            num_kv_heads=2,
            head_dim=32,
            max_seq_len=32,
            sliding_window=8,
            initializer_std=0.02,
            attention_implementation="reference",
            moe_implementation="ring",
        )
        fsdp = ("data", "context")
        key = jax.random.key(7)

        with jax.set_mesh(sharded_mesh):
            initialized = jax.jit(lambda k: SnowballTransformer.init(cfg, key=k)).lower(key).compile()
            actual = initialized(key)
        with jax.set_mesh(replicated_mesh):
            replicated = jax.jit(lambda k: SnowballTransformer.init(cfg, key=k)).lower(key).compile()
            expected = replicated(key)

        block = actual.blocks[0]
        expected_block = expected.blocks[0]
        # Representative weights (embedding, attention, expert) match replicated init bit-for-bit
        # without coupling the test to the internal key-split order of SnowballTransformer.init.
        for name, weight, replicated_weight in (
            ("token_embed", actual.token_embed, expected.token_embed),
            ("w_q", block.attn.w_q, expected_block.attn.w_q),
            ("e_gate", block.mlp.expert_mlp.w_gate, expected_block.mlp.expert_mlp.w_gate),
        ):
            np.testing.assert_array_equal(np.asarray(weight), np.asarray(replicated_weight), err_msg=name)

        expected_shardings = (
            ("token_embed", actual.token_embed, P("model", "data")),
            ("output_proj", actual.output_proj, P("data", "model")),
            ("embed_gn.w_down", actual.embed_gated_norm.w_down, P(None, None)),
            ("embed_gn.w_up", actual.embed_gated_norm.w_up, P(None, None)),
            ("final_gn.w_down", actual.final_gated_norm.w_down, P(None, None)),
            ("final_gn.w_up", actual.final_gated_norm.w_up, P(None, None)),
            ("attn_gn.w_down", block.attn_gated_norm.w_down, P(None, None)),
            ("attn_gn.w_up", block.attn_gated_norm.w_up, P(None, None)),
            ("mlp_gn.w_down", block.mlp_gated_norm.w_down, P(None, None)),
            ("mlp_gn.w_up", block.mlp_gated_norm.w_up, P(None, None)),
            ("w_q", block.attn.w_q, P(fsdp, "model")),
            ("w_k", block.attn.w_k, P(fsdp, "model")),
            ("w_v", block.attn.w_v, P(fsdp, "model")),
            ("w_o", block.attn.w_o, P("model", fsdp)),
            ("router", block.mlp.router, P(None, None)),
            ("e_gate", block.mlp.expert_mlp.w_gate, P("expert", fsdp, "model")),
            ("e_up", block.mlp.expert_mlp.w_up, P("expert", fsdp, "model")),
            ("e_down", block.mlp.expert_mlp.w_down, P("expert", "model", fsdp)),
            ("s_gate", block.shared.w_gate, P(fsdp, "model")),
            ("s_up", block.shared.w_up, P(fsdp, "model")),
            ("s_down", block.shared.w_down, P("model", fsdp)),
        )
        for name, weight, spec in expected_shardings:
            want = NamedSharding(sharded_mesh, spec)
            assert weight.sharding == want, (name, weight.sharding, want)

        assert initialized.memory_analysis().temp_size_in_bytes < replicated.memory_analysis().temp_size_in_bytes / 3


def test_snowball_learner_replays_response_routes_with_unrecorded_prompt():
    cfg = _tiny_config(num_layers=2, initializer_std=0.1)
    with use_cpu_devices(1), jax.set_mesh(compact_grug_mesh()):
        model = SnowballLMHeadModel.init(Axis("vocab", cfg.vocab_size), cfg, key=random.key(19))
        tokens = hax.named(jnp.asarray([[3, 13, 7, 20, 21, 6, 0]], dtype=jnp.int32), ("batch", "position"))
        token_valid = hax.named(jnp.asarray([[True, True, True, True, True, True, False]]), tokens.axes)
        replayed = hax.named(jnp.asarray([[False, False, True, True, True, False, False]]), tokens.axes)
        example = LmExample(tokens.array, replayed.array.astype(jnp.float32))
        _, stats = model.activations_with_stats(tokens, token_valid)
        recorded = replayed.array[None, ..., None]
        expert_ids = jnp.where(recorded, stats.routes, -1)
        capture = model.prepare_route_replay(expert_ids, replayed)
        switched_ids = jnp.where(recorded, (expert_ids + 1) % cfg.num_experts, expert_ids)
        switched = model.prepare_route_replay(switched_ids, replayed)

        def score(replay):
            loss, _ = model.next_token_loss_and_metrics(
                example, route_replay=replay, token_valid=token_valid, reduction=None
            )
            return loss

        compiled = jax.jit(score)
        expected = compiled(None)
        replayed_loss = compiled(capture)
        other = compiled(switched)

    np.testing.assert_allclose(replayed_loss, expected, atol=1e-6, rtol=0)
    assert np.max(np.abs(np.asarray(other - replayed_loss))) > 1e-3


def test_snowball_replay_drop_fraction_folds_by_valid_assignments():
    cfg = _tiny_config(num_layers=1, num_experts_per_token=1, moe_implementation="ring", moe_capacity_factor=1.0)
    with use_test_devices(2) as devices, jax.set_mesh(_two_expert_mesh(devices)):
        model = SnowballLMHeadModel.init(Axis("vocab", cfg.vocab_size), cfg, key=jax.random.key(3))
        bias = jnp.arange(cfg.num_experts, dtype=jnp.float32) * 100
        model = eqx.tree_at(lambda m: m.transformer.blocks[0].mlp.router_bias, model, bias)
        axes = (Axis("batch", 2), Axis("position", 8))
        tokens = jnp.arange(16, dtype=jnp.int32).reshape(2, 8)
        example = LmExample(tokens, jnp.ones(tokens.shape))
        replayed = (hax.arange(axes[1]) == 1).broadcast_to(axes)
        expert_ids = jnp.full((1, 2, 8, 1), cfg.num_experts - 1, dtype=jnp.int32)
        replay = model.prepare_route_replay(expert_ids, replayed)

        @eqx.filter_jit
        def measure(token_valid):
            _, metrics = model.next_token_loss_and_metrics(example, route_replay=replay, token_valid=token_valid)
            return metrics[_DROPPED_ASSIGNMENT_FRACTION]

        short = measure((hax.arange(axes[1]) < 2).broadcast_to(axes))
        full = measure(hax.ones(axes, dtype=jnp.bool_))

    # The overloaded shard can dispatch 8 assignments. The two batches have 4 and 16 valid assignments.
    assert float(short) == 0.0
    assert float(full) == 0.5
    assert float(fold(short, full)) == pytest.approx(8 / 20)


@pytest.mark.multidevice
@pytest.mark.parametrize(
    "is_abstract,has_placement,packed_experts",
    [(False, True, False), (True, True, False), (True, False, False), (True, True, True)],
    ids=["concrete", "abstract-placed", "abstract-unplaced", "abstract-placed-packed"],
)
def test_expert_weight_import_uses_template_placement_or_default(is_abstract, has_placement, packed_experts):
    with use_test_devices(8) as devices:
        mesh = Mesh(
            np.asarray(devices).reshape(1, 2, 1, 4, 1),
            ("replica_dcn", "data", "expert", "context", "model"),
            axis_types=(AxisType.Explicit,) * 5,
        )
        config = _tiny_config(hidden_dim=32, intermediate_dim=16, num_experts=8)
        with jax.set_mesh(mesh):
            model = SnowballLMHeadModel.init(Axis("vocab", config.vocab_size), config, key=random.key(31))
            template = model.transformer
            gate_up_spec = P("context", "data", "model")
            for index in range(len(template.blocks)):
                for field, spec in (
                    ("w_gate", gate_up_spec),
                    ("w_up", gate_up_spec),
                    ("w_down", P("context", "model", "data")),
                ):
                    weight = getattr(template.blocks[index].mlp.expert_mlp, field)
                    template = eqx.tree_at(
                        lambda transformer: getattr(transformer.blocks[index].mlp.expert_mlp, field),
                        template,
                        jax.reshard(weight, spec),
                    )
            state_dict = snowball_to_state_dict(template)
            if packed_experts:
                template = eqx.tree_at(
                    lambda t: t.blocks, template, tuple(block.with_packed_experts() for block in template.blocks)
                )
            import_template = template
            if is_abstract:
                import_template = jax.tree.map(
                    lambda array: jax.ShapeDtypeStruct(
                        array.shape,
                        array.dtype,
                        sharding=array.sharding if has_placement else None,
                    ),
                    template,
                )
            restored = snowball_from_state_dict(import_template, state_dict)
            for original, loaded in zip(template.blocks, restored.blocks, strict=True):
                for field in ("w_gate", "w_up", "w_down"):
                    expected = getattr(original.mlp.expert_mlp, field)
                    actual = getattr(loaded.mlp.expert_mlp, field)
                    if expected is None:
                        assert actual is None
                        continue
                    if has_placement:
                        assert actual.sharding.spec == expected.sharding.spec
                        assert actual.sharding.shard_shape(actual.shape) == expected.sharding.shard_shape(
                            expected.shape
                        )
                    else:
                        expected_shape = (8, 16, 4) if field == "w_down" else (8, 4, 16)
                        assert actual.sharding.shard_shape(actual.shape) == expected_shape
                    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


@pytest.mark.tpu
@pytest.mark.skipif(not _tpu_v3_available(), reason="BF16 RPA v3 requires v5p or v6e")
@pytest.mark.parametrize(
    "prefill_width,n_generations,shard_kv_on_experts", [(32, 2, False), (64, 1, False), (32, 1, True)]
)
def test_snowball_bf16_tpu_paged_generation_matches_reference(prefill_width, n_generations, shard_kv_on_experts):
    devices = jax.device_count()
    model_shards = 1 if shard_kv_on_experts else devices
    expert_shards = devices if shard_kv_on_experts else 1
    kv_heads = max(1, expert_shards - 1) if shard_kv_on_experts else devices
    cfg = _tiny_config(
        num_layers=2,
        max_seq_len=256,
        sliding_window=8,
        num_heads=4 * kv_heads,
        num_kv_heads=kv_heads,
        head_dim=128,
    )
    with jax.set_mesh(compact_grug_mesh(model_axis_size=model_shards, expert_axis_size=expert_shards)):
        model = SnowballLMHeadModel.init(Axis("vocab", cfg.vocab_size), cfg, key=random.key(17))
        model = jmp.get_policy("p=bf16,c=bf16").cast_to_compute(model)
        config = InferenceEngineConfig(
            max_seq_len=256,
            max_pages=8,
            max_rounds=2,
            page_size=128,
            compute_dtype=jnp.bfloat16,
            max_seqs=max(4, expert_shards),
            max_queued_tokens=max(8, 2 * expert_shards),
            max_seqs_in_prefill=max(4, expert_shards),
            max_prefill_size=max(prefill_width, 3 * expert_shards),
        )
        requests = _paged_generation_requests(n_generations)
        expected = InferenceEngine.from_model_with_config(
            model.with_paged_attention("reference"), tokenizer=None, config=config
        ).generate(requests)
        if shard_kv_on_experts:
            model = model.with_expert_sharded_kv()
        actual = InferenceEngine.from_model_with_config(model, tokenizer=None, config=config).generate(requests)
        explicit = InferenceEngine.from_model_with_config(
            model.with_paged_attention("tpu_rpa_v3"), tokenizer=None, config=config
        ).generate(requests)
        assert explicit.tokens == actual.tokens
        np.testing.assert_array_equal(explicit.logprobs, actual.logprobs)
    assert actual.tokens == expected.tokens
    assert actual.total_generated == 8 * n_generations
    np.testing.assert_allclose(actual.logprobs, expected.logprobs, atol=2e-2, rtol=0)


@pytest.mark.parametrize("split_cache", [False, True], ids=["stacked", "split"])
def test_snowball_paged_routes_match_full_forward(split_cache):
    cfg = _tiny_config(num_layers=2, initializer_std=0.1)
    position = Axis("position", 6)
    with use_cpu_devices(1), jax.set_mesh(compact_grug_mesh()):
        prompt = hax.named(jnp.asarray([3, 13, 7, 20, 21, 0], dtype=jnp.int32), position)
        model = SnowballLMHeadModel.init(Axis("vocab", cfg.vocab_size), cfg, key=random.key(19))
        if split_cache:
            model = model.with_split_decode_cache()
        batch = PageBatchInfo(
            slot_ids=hax.named(jnp.asarray([0]), "seq"),
            page_indices=hax.named(jnp.asarray([[0, 1]]), ("seq", "page")),
            seq_lens=hax.named(jnp.asarray([5]), "seq"),
            cu_q_lens=hax.named(jnp.asarray([0, 5]), "seq"),
            num_seqs=jnp.asarray(1),
            new_token_dests=hax.named(jnp.asarray([0, 1, 2, 3, 4, -1]), position),
            page_size=4,
        )
        cache = model.initial_cache(
            PageTableSpec(num_pages=2, page_size=batch.page_size, max_seqs=1), dtype=jnp.float32
        )
        positions = hax.arange(position, dtype=jnp.int32)
        plain = eqx.filter_jit(model.decode)(prompt, cache, batch, positions)
        capturing = replace(model, return_routed_experts=True)
        decode = eqx.filter_jit(capturing.decode)
        full = decode(prompt, cache, batch, positions)
        rows = hax.named(jnp.array([4, 1]), "sample")
        selected = decode(prompt, cache, batch, positions, logit_positions=rows)
        routes = full.routed_experts
        selected_routes = selected.routed_experts
        assert routes is not None and selected_routes is not None
        token_valid = hax.named(routes.token_valid, position)
        prepared = model.prepare_route_replay(routes.expert_ids, token_valid)
        features, stats = model.activations_with_stats(prompt, token_valid)
        expected_logits = hax.dot(features, model.get_lm_head(), axis=model.Embed)

        # Extend the five-token prefill into the previously padded position.
        step = replace(
            batch,
            is_decode=True,
            seq_lens=hax.named(jnp.asarray([6]), "seq"),
            cu_q_lens=hax.named(jnp.asarray([0, 1]), "seq"),
            new_token_dests=hax.named(jnp.asarray([5]), "position"),
        )
        unrolled = decode if split_cache else eqx.filter_jit(capturing.with_unrolled_decode().decode)
        last = unrolled(prompt["position", 5:], full.cache, step, positions["position", 5:])
        _, expected_routes = model.activations_with_routes(prompt)

    assert last.routed_experts is not None
    np.testing.assert_array_equal(last.routed_experts.expert_ids, expected_routes[:, 0, 5:])
    assert plain.routed_experts is None
    for pages, expected in zip(jax.tree.leaves(plain.cache), jax.tree.leaves(full.cache), strict=True):
        np.testing.assert_array_equal(pages, expected)
    np.testing.assert_allclose(plain.logits.array, full.logits.array, atol=2e-5, rtol=2e-5)
    valid = np.asarray(routes.token_valid)
    np.testing.assert_array_equal(valid, [True, True, True, True, True, False])
    np.testing.assert_array_equal(np.asarray(prepared.expert_ids)[:, valid], np.asarray(stats.routes)[:, 0, valid])
    np.testing.assert_allclose(
        np.asarray(full.logits.array)[valid], np.asarray(expected_logits.array)[valid], atol=2e-5, rtol=2e-5
    )
    np.testing.assert_array_equal(selected_routes.token_valid, valid)
    np.testing.assert_array_equal(
        np.asarray(selected_routes.expert_ids)[:, valid], np.asarray(routes.expert_ids)[:, valid]
    )
    for pages, expected in zip(jax.tree.leaves(selected.cache), jax.tree.leaves(full.cache), strict=True):
        np.testing.assert_array_equal(pages, expected)
    np.testing.assert_allclose(
        selected.logits.array, np.asarray(expected_logits.array)[rows.array], atol=2e-5, rtol=2e-5
    )


@pytest.mark.parametrize("expert_axis_size", [1, pytest.param(2, marks=pytest.mark.multidevice)])
def test_snowball_engine_capture_preserves_samples_and_predictor_routes(expert_axis_size):
    cfg = _tiny_config(num_layers=2)
    with use_cpu_devices(expert_axis_size), jax.set_mesh(compact_grug_mesh(expert_axis_size=expert_axis_size)):
        model = SnowballLMHeadModel.init(Axis("vocab", cfg.vocab_size), cfg, key=random.key(21))
        if expert_axis_size > 1:
            model = model.with_expert_sharded_kv()
        config = InferenceEngineConfig(
            max_seq_len=16,
            max_pages=6,
            max_rounds=2,
            page_size=2,
            compute_dtype=jnp.float32,
            max_seqs=4,
            max_queued_tokens=8,
            max_seqs_in_prefill=4,
            max_prefill_size=12,
        )
        prompt = [2, 7, 4, 9, 6]
        pending_prompt = [18, 7, 3, 5, 12]
        params = replace(SeqDecodingParams.default(), max_num_tokens=jnp.asarray(len(prompt) + 4))
        # The first request reserves all six KV pages while leaving two slots free.
        requests = [
            Request(prompt, request_id=10, decode_params=params, n_generations=2),
            Request(pending_prompt, request_id=11, decode_params=params, n_generations=1),
        ]
        capture_engine = InferenceEngine.from_model_with_config(
            model, tokenizer=None, config=replace(config, enable_return_routed_experts=True)
        )
        plain_engine = InferenceEngine.from_model_with_config(model, tokenizer=None, config=config)
        captured = capture_engine.generate(requests)
        plain = plain_engine.generate(requests)
        assert plain.routed_experts is None
        assert captured.routed_experts is not None
        assert captured.tokens == plain.tokens
        np.testing.assert_allclose(captured.logprobs, plain.logprobs, atol=1e-5, rtol=0)
        choice_prompts = [prompt, prompt, pending_prompt]
        for prefix, generated, routes in zip(choice_prompts, captured.tokens, captured.routed_experts, strict=True):
            # Give the full forward one sequence per expert shard.
            tokens = hax.named(jnp.asarray([prefix + generated] * expert_axis_size), ("batch", "position"))
            num_predictors = tokens.axis_size("position") - 1
            _, expected_routes = model.activations_with_routes(tokens)
            np.testing.assert_array_equal(routes.valid, [True] * num_predictors + [False])
            np.testing.assert_array_equal(
                routes.expert_ids[:, :num_predictors], np.asarray(expected_routes)[:, 0, :num_predictors]
            )


@pytest.mark.tpu
@pytest.mark.timeout(240)
def test_snowball_64k_compact_kv_allocates_expert_sharded_layers_on_v5p():
    if jax.device_count() != 4 or jax.devices()[0].device_kind != "TPU v5":
        pytest.skip("The 64K cache geometry requires one v5p-8")
    cfg = _tiny_config(
        num_layers=26, num_heads=20, num_kv_heads=5, head_dim=128, max_seq_len=65536, sliding_window=2048
    )
    mesh = compact_grug_mesh(expert_axis_size=4)
    with jax.set_mesh(mesh):
        model = SnowballLMHeadModel.init(Axis("vocab", cfg.vocab_size), cfg, key=random.key(52))
        model = model.with_expert_sharded_kv()
        engine = InferenceEngine.from_model_with_config(
            model,
            tokenizer=None,
            axis_resources={"batch": "expert"},
            config=InferenceEngineConfig(
                max_seq_len=65536,
                max_pages=49152,
                max_seqs=128,
                window_cache_max_pages=5120,
                max_seqs_in_prefill=4,
                max_tokens_per_round=32,
                max_queued_tokens=128,
                page_size=128,
            ),
        )
        buffers = jax.tree.leaves(engine.gen_state.cache)
        jax.block_until_ready(buffers)
    assert len(buffers) == 26
    assert {buffer.shape[0] for buffer in buffers} == {49152, 5120}
    assert all(buffer.addressable_data(0).shape[2] == 4 for buffer in buffers)


@pytest.mark.parametrize(
    "implementation",
    ["reference", pytest.param("batch_invariant_pallas_tpu", marks=pytest.mark.tpu)],
)
def test_snowball_rmsnorm_matches_batch_invariant_reference(implementation: RmsNormImplementation):
    if implementation == "batch_invariant_pallas_tpu" and jax.default_backend() != "tpu":
        pytest.skip("requires TPU RMSNorm")
    cfg = _tiny_config(hidden_dim=128, num_layers=2)
    with jax.set_mesh(compact_grug_mesh()):
        model = SnowballLMHeadModel.init(Axis("vocab", cfg.vocab_size), cfg, key=random.key(19))
        tokens = _device_batched_ids(cfg.vocab_size, 8)
        forward = eqx.filter_jit(lambda model, tokens: model(tokens))
        invariant = model.with_rmsnorm("batch_invariant_reference")
        reference = forward(invariant, tokens)
        actual = forward(invariant.with_rmsnorm(implementation), tokens)

    np.testing.assert_allclose(actual.array, reference.array, atol=2e-6, rtol=2e-6)
