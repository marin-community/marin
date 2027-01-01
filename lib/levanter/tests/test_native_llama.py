# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import json

import equinox as eqx
import haliax as hax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import optax
from jax.sharding import AxisType, Mesh, PartitionSpec as P

from levanter.layers.attention import AttentionBackend
from levanter.layers.rotary import DefaultRotaryEmbeddingsConfig
from levanter.main.model_init import prepare_model_init_context
from levanter.models.llama import LlamaConfig, LlamaLMHeadModel
from levanter.models.llama_native_lm import NativeLlamaLmConfig
from levanter.checkpoint import CheckpointerConfig, discover_latest_checkpoint
from levanter.data.dataset import ListAsyncDataset
from levanter.data.text.examples import LmExample
from levanter.data.text.named_examples import named_lm_inputs
from levanter.eval import TaggedEvaluator, lm_eval_loss
from levanter.testing.devices import use_test_devices
from levanter.model_loading import load_hf_checkpoint, load_levanter_checkpoint
from levanter.testing.tokenizer import llama3_style_chat_tokenizer
from levanter.trainer import ExplicitTrainingLayout, Trainer, TrainerConfig
from levanter.tracker import NoopTracker, current_tracker
from levanter.utils.mesh import MeshConfig


pytestmark = pytest.mark.tpu


def test_native_keyed_rematerialized_gqa_raw_and_public_match_named_values_and_gradients():
    config = LlamaConfig(
        hidden_dim=24,
        intermediate_dim=40,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        max_seq_len=6,
        attn_backend=AttentionBackend.VANILLA,
        scan_layers=True,
        gradient_checkpointing=True,
    )
    native_config = NativeLlamaLmConfig(
        **{field.name: getattr(config, field.name) for field in dataclasses.fields(config)}
    )
    Vocab, Batch, Pos = hax.Axis("vocab", 48), hax.Axis("batch", 2), config.max_Pos
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("data",), axis_types=(AxisType.Explicit,))
    with jax.set_mesh(mesh), hax.axis_mapping({}):
        tokens = jnp.array([[3, 13, 27, 6, 1, 19], [4, 1, 9, 25, 3, 17]], dtype=jnp.int32)
        raw_example = jax.vmap(lambda row: LmExample.causal(row, eos_id=1))(tokens)
        named_tokens, mask = named_lm_inputs(raw_example, Pos, batch_axis=Batch)
        named = LlamaLMHeadModel.init(Vocab, config, key=jax.random.PRNGKey(127))
        source = named.to_state_dict()
        native = native_config.build(Vocab, key=jax.random.PRNGKey(131)).from_state_dict(source)
        for name, value in native.to_state_dict().items():
            np.testing.assert_array_equal(value, source[name].reshape(value.shape))
        forward_key = jax.random.PRNGKey(137)
        named_logits = eqx.filter_jit(lambda model: model(named_tokens, mask, key=forward_key))(named)
        native_logits = eqx.filter_jit(lambda model: model(named_tokens, mask, key=forward_key))(native)
        raw_logits = eqx.filter_jit(lambda model: model(tokens, raw_example.attn_mask, key=forward_key))(native.native)
        np.testing.assert_allclose(native_logits.array, named_logits.array, atol=1e-5, rtol=1e-4)
        np.testing.assert_allclose(raw_logits, named_logits.array, atol=1e-5, rtol=1e-4)

        def public_loss(model):
            return model.compute_next_token_loss(raw_example, key=forward_key, logsumexp_weight=0.0)

        def raw_loss(model):
            return model.next_token_loss(
                tokens,
                raw_example.loss_weight,
                mask=raw_example.attn_mask,
                key=forward_key,
                logsumexp_weight=0.0,
            )

        reference_loss, reference_grad = eqx.filter_jit(eqx.filter_value_and_grad(public_loss))(named)
        reference_gradients = reference_grad.to_state_dict()
        for model, loss_fn in ((native, public_loss), (native.native, raw_loss)):
            loss, gradient = eqx.filter_jit(eqx.filter_value_and_grad(loss_fn))(model)
            np.testing.assert_allclose(loss, reference_loss, atol=1e-5, rtol=1e-4)
            gradients = gradient.to_state_dict()
            assert gradients.keys() == reference_gradients.keys()
            for name, value in gradients.items():
                np.testing.assert_allclose(
                    value, reference_gradients[name].reshape(value.shape), atol=1e-5, rtol=1e-4, err_msg=name
                )


@pytest.mark.multidevice
@pytest.mark.parametrize("mapping", [{"batch": ("replica_dcn", "replica", "data")}, {"batch": ()}])
def test_native_tagged_eval_applies_fractional_weights_once(mapping):
    config = NativeLlamaLmConfig(
        hidden_dim=16,
        intermediate_dim=24,
        num_layers=1,
        num_heads=4,
        num_kv_heads=2,
        max_seq_len=4,
        gradient_checkpointing=False,
        attn_backend=AttentionBackend.VANILLA,
    )
    batch_axis = hax.Axis("batch", 4)
    with use_test_devices(4) as devices:
        mesh = Mesh(
            np.asarray(devices).reshape(1, 1, 2, 2),
            ("replica_dcn", "replica", "data", "model"),
            axis_types=(AxisType.Explicit,) * 4,
        )
        with jax.set_mesh(mesh), hax.axis_mapping(mapping), current_tracker(NoopTracker()):
            model = config.build(hax.Axis("vocab", 16), key=jax.random.PRNGKey(42))
            examples = [
                LmExample.causal((jnp.arange(4) + i) % 5, loss_weight=jnp.array([0.25, 0.75, 1.0, 0.0]))
                for i in range(batch_axis.size)
            ]
            batch = jax.tree.map(lambda *rows: jnp.stack(rows), *examples)
            expected = eqx.filter_jit(lambda m, b: m.compute_next_token_loss(b))(model, batch)
            evaluator = TaggedEvaluator(
                batch_axis,
                [(ListAsyncDataset(examples), ["held"])],
                lambda m, b: lm_eval_loss(m, b, EvalBatch=batch_axis, mp=None),
                tokenizer=llama3_style_chat_tokenizer(),
                device_mesh=mesh,
                axis_mapping=mapping,
            )
            result = evaluator.evaluate(model)
            np.testing.assert_allclose(result.micro_avg_loss, expected, rtol=1e-5)


def test_native_public_trainer_eval_step_checkpoint_resume_preserves_explicit_state(tmp_path):
    if len(jax.devices()) < 4:
        pytest.skip("Requires four devices for DP2/TP2 placement")
    config = NativeLlamaLmConfig(
        hidden_dim=16,
        intermediate_dim=24,
        num_layers=1,
        num_heads=4,
        num_kv_heads=2,
        max_seq_len=8,
        gradient_checkpointing=False,
        attn_backend=AttentionBackend.VANILLA,
    )
    mesh = Mesh(
        np.asarray(jax.devices()[:4]).reshape(2, 2),
        ("data", "model"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),
    )
    mapping = {"batch": "data", "mlp": "model", "heads": "model", "kv_head": "model", "vocab": "model"}
    trainer_config = TrainerConfig(
        id="native-explicit",
        train_batch_size=4,
        num_train_steps=1,
        per_device_parallelism=-1,
        require_accelerator=False,
        load_checkpoint=False,
        mesh=MeshConfig(
            axes={"data": 2, "model": 2},
            param_mapping={k: v for k, v in mapping.items() if k != "batch"},
            compute_mapping=mapping,
        ),
        checkpointer=CheckpointerConfig(
            base_path=str(tmp_path / "checkpoints"), append_run_id_to_base_path=False, save_interval=None, keep=None
        ),
        log_dir=tmp_path / "logs",
        log_jaxprs=False,
        log_xla_hlo=False,
    )
    layout = ExplicitTrainingLayout(mesh, P("data", None))
    examples = []
    with jax.set_mesh(mesh), hax.axis_mapping({}):
        for row in range(4):
            tokens = (jnp.arange(8) + row * 3) % 19
            segments = jnp.array([0, 0, 0, 0, 1, 1, 1, 1])
            examples.append(LmExample.causal(tokens, segment_ids=segments))
    dataset = ListAsyncDataset(examples)

    def loss(model, batch, *, key=None):
        return model.compute_next_token_loss(batch, key=key)

    def eval_loss(model, batch):
        return lm_eval_loss(model, batch, EvalBatch=hax.Axis("batch", 4), mp=None)

    evaluator = TaggedEvaluator(
        hax.Axis("batch", 4),
        [(dataset, ["held"])],
        eval_loss,
        tokenizer=None,
        device_mesh=mesh,
        axis_mapping={"batch": "data"},
        shuffle=False,
    )
    with (
        current_tracker(NoopTracker()),
        Trainer(
            trainer_config,
            optax.adam(1e-3),
            loss,
            layout=layout,
        ) as trainer,
    ):
        initial = trainer.initial_state(
            jax.random.PRNGKey(2),
            model_init=lambda: config.build(hax.Axis("vocab", 32), key=jax.random.PRNGKey(1)),
        )
        initial_loss = evaluator.evaluate(initial.model).micro_avg_loss
        initial_key = np.array(initial.training_key)
        info = trainer.train(initial, trainer.data_loader(dataset))
        after_loss = evaluator.evaluate(info.state.model).micro_avg_loss
        expected_arrays = [np.array(x) for x in jax.tree.leaves(eqx.filter(info.state, eqx.is_array))]
        assert int(info.state.step) == 1
        assert int(info.state.opt_state[0].count) == 1
        assert not np.array_equal(initial_key, np.asarray(info.state.training_key))
        assert np.isfinite(initial_loss) and np.isfinite(after_loss)
        assert initial_loss != after_loss
        for leaf in jax.tree.leaves(info.state.model):
            if eqx.is_array(leaf):
                assert leaf.sharding.mesh == mesh

    checkpoint = discover_latest_checkpoint(str(tmp_path / "checkpoints"))
    assert checkpoint is not None
    restored_config = dataclasses.replace(trainer_config, load_checkpoint=True, load_checkpoint_path=checkpoint)
    with (
        current_tracker(NoopTracker()),
        Trainer(
            restored_config,
            optax.adam(1e-3),
            loss,
            layout=layout,
            add_default_hooks=False,
        ) as trainer,
    ):
        vocab_size = config.checkpoint_vocab_size(trainer.checkpoint_to_load.metadata)
        assert vocab_size == 32
        restored = trainer.initial_state(
            jax.random.PRNGKey(99),
            model_init=lambda: config.build(hax.Axis("vocab", vocab_size), key=jax.random.PRNGKey(98)),
        )
        actual_arrays = jax.tree.leaves(eqx.filter(restored, eqx.is_array))
        assert len(actual_arrays) == len(expected_arrays)
        for actual, expected in zip(actual_arrays, expected_arrays, strict=True):
            np.testing.assert_array_equal(actual, expected)
        assert evaluator.evaluate(restored.model).micro_avg_loss == after_loss
        # The checkpoint's full vocabulary survives a smaller tokenizer vocabulary.
        loaded = load_levanter_checkpoint(
            config,
            checkpoint,
            Vocab=hax.Axis("vocab", 19),
            axis_mapping={},
            key=jax.random.PRNGKey(3),
        )
        assert loaded.Vocab.size == 32
        assert evaluator.evaluate(loaded).micro_avg_loss == after_loss

        batch = next(iter(trainer.data_loader(dataset)))
        uninterrupted = trainer.train_step(info.state, batch)
        resumed = trainer.train_step(restored, batch)
        np.testing.assert_allclose(resumed.loss, uninterrupted.loss, atol=1e-5, rtol=1e-4)
        assert int(resumed.state.step) == int(uninterrupted.state.step) == 2
        assert int(resumed.state.opt_state[0].count) == int(uninterrupted.state.opt_state[0].count) == 2
        np.testing.assert_array_equal(resumed.state.training_key, uninterrupted.state.training_key)
        for actual, expected in zip(
            jax.tree.leaves(eqx.filter(resumed.state, eqx.is_array)),
            jax.tree.leaves(eqx.filter(uninterrupted.state, eqx.is_array)),
            strict=True,
        ):
            assert actual.sharding == expected.sharding
            assert actual.dtype == expected.dtype
            np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-4)


def test_native_local_hf_shards_roundtrip_preserves_gqa_rope_weights_and_loss(tmp_path, local_gpt2_marin_tokenizer):
    tokenizer = local_gpt2_marin_tokenizer
    config = NativeLlamaLmConfig(
        reference_checkpoint=str(tmp_path / "no-reference-checkpoint"),
        hidden_dim=16,
        intermediate_dim=24,
        num_layers=1,
        num_heads=4,
        num_kv_heads=2,
        max_seq_len=8,
        rope=DefaultRotaryEmbeddingsConfig(theta=10000, factor=2),
        gradient_checkpointing=False,
    )
    mesh = Mesh(np.asarray(jax.devices()[:1]), ("data",), axis_types=(AxisType.Explicit,))
    with jax.set_mesh(mesh), hax.axis_mapping({}):
        context = prepare_model_init_context(
            config, tokenizer=tokenizer, initialize_from_hf=False, use_hf_model_config=False
        )
        assert context.converter is not None
        model = config.build(hax.Axis("vocab", len(tokenizer)), key=jax.random.PRNGKey(12))
        tokens = jnp.arange(config.max_seq_len)[None, :]
        segments = jnp.array([[0, 0, 0, 0, 1, 1, 1, 1]])
        example = jax.vmap(LmExample.causal)(tokens, segment_ids=segments)
        loss = eqx.filter_jit(lambda m: m.compute_next_token_loss(example))
        expected_loss = loss(model)
        converter = context.converter.for_export(reference_checkpoint=None)
        converter.save_pretrained(model, str(tmp_path), max_shard_size=65536)
        loaded = load_hf_checkpoint(
            config,
            str(tmp_path),
            axis_mapping={},
            tokenizer=tokenizer,
            compute_dtype=jnp.float32,
        )
        expected, actual = model.to_state_dict(), loaded.to_state_dict()
        assert actual.keys() == expected.keys()
        for name, value in expected.items():
            np.testing.assert_array_equal(actual[name], value)
        np.testing.assert_array_equal(loss(loaded), expected_loss)
    metadata = json.loads((tmp_path / "config.json").read_text())
    assert metadata["num_key_value_heads"] == 2
    assert metadata["rope_scaling"]["factor"] == 2
    index = json.loads((tmp_path / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"]) == set(expected)
    assert len(set(index["weight_map"].values())) > 1
    assert (tmp_path / "tokenizer.json").is_file()


@pytest.mark.multidevice
def test_native_hf_restore_preserves_padded_vocabulary_and_parameter_sharding(tmp_path):
    if len(jax.devices()) < 4:
        pytest.skip("Requires four devices for DP2/TP2 placement")

    tokenizer = llama3_style_chat_tokenizer()
    config = NativeLlamaLmConfig(
        hidden_dim=16, intermediate_dim=24, num_layers=1, num_heads=4, num_kv_heads=2, max_seq_len=8
    )
    mesh = Mesh(
        np.asarray(jax.devices()[:4]).reshape(2, 2),
        ("data", "model"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),
    )
    with jax.set_mesh(mesh), hax.axis_mapping({}):
        vocab = hax.Axis("vocab", (len(tokenizer) // 2 + 1) * 2)
        original = config.build(vocab, key=jax.random.PRNGKey(37))
        converter = config.hf_checkpoint_converter(tokenizer=tokenizer)
        converter.save_pretrained(original, str(tmp_path), save_reference_code=False)
        restored = load_hf_checkpoint(
            config, str(tmp_path), axis_mapping={}, tokenizer=tokenizer, compute_dtype=jnp.bfloat16
        )
        assert restored.Vocab == vocab
        for actual, expected in zip(jax.tree.leaves(restored), jax.tree.leaves(original), strict=True):
            assert actual.sharding == expected.sharding
            assert actual.dtype == expected.dtype
            np.testing.assert_array_equal(actual, expected)
