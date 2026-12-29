# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import datetime
import json
import math
import os
import tempfile
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jrandom
import pytest
from transformers import AutoTokenizer
from chex import assert_trees_all_close

from haliax import Axis
from levanter.quantization import QuantizationConfig

import levanter.main.eval_lm as eval_lm
import levanter.main.train_lm as train_lm
from levanter.testing import tiny_corpus
from levanter.adaptor import LoraAdaptorConfig
from levanter.checkpoint import CheckpointerConfig, latest_checkpoint_path, load_checkpoint, load_checkpoint_metadata
from levanter.data.dataset import ListAsyncDataset
from levanter.data.text.datasets import DirectDatasetComponent, LmDataConfig
from levanter.data.text.examples import GrugLmExample
from levanter.distributed import DistributedConfig
from levanter.layers.attention import AttentionBackend
from levanter.models.llama_native_lm import NativeLlamaLmConfig
from levanter.models.qwen import Qwen3Config
from levanter.optim.config import AdamConfig
from levanter.tracker.json_file import JsonFileTrackerConfig
from levanter.trainer_state import TrainerState, trainables_only
from levanter.testing.helpers import arrays_only
from levanter.utils.mesh import MeshConfig


def _array_leaves(tree):
    return jax.tree_util.tree_leaves(arrays_only(tree))


def _assert_training_recorded(output_path: str) -> dict:
    """Load the JsonFileTracker record and assert training produced finite metrics.

    The smoke tests run ``train_lm.main`` end to end; the only stable observable
    effect is the metrics persisted by the tracker on ``finish()``. Asserting on
    them catches silent no-ops (no step ever logged) and NaN/inf loss blowups.
    """
    with open(os.path.join(output_path, "eval_results.json")) as f:
        metrics = json.load(f)
    assert metrics["parameter_count"] > 0
    assert "train/loss" in metrics, "per-step logging hook never fired"
    assert math.isfinite(metrics["train/loss"])
    return metrics


@pytest.mark.tpu
@pytest.mark.timeout(240)
def test_train_lm(local_gpt2_tokenizer_path):
    with tempfile.TemporaryDirectory() as tmpdir:
        data_config, _ = tiny_corpus.construct_small_data_cache(tmpdir, tokenizer=local_gpt2_tokenizer_path)
        config = train_lm.TrainLmConfig(
            data=data_config,
            hf_save_path=os.path.join(tmpdir, "hf"),
            hf_save_steps=3,
            hf_save_chat_template="{% for m in messages %}{{ m['role'] }}:{{ m['content'] }};{% endfor %}",
            model=train_lm.LlamaConfig(
                reference_checkpoint=local_gpt2_tokenizer_path,
                num_layers=2,
                num_heads=2,
                num_kv_heads=2,
                max_seq_len=64,
                hidden_dim=32,
                attn_backend=None,  # use default for platform
            ),
            trainer=train_lm.TrainerConfig(
                id="template-export",
                num_train_steps=2,
                train_batch_size=len(jax.devices()),
                max_eval_batches=1,
                tracker=JsonFileTrackerConfig(output_path=tmpdir),
                checkpointer=CheckpointerConfig(base_path=os.path.join(tmpdir, "checkpoints")),
                require_accelerator=False,
                distributed=DistributedConfig(initialize_jax_distributed=False),
            ),
        )
        train_lm.main(config)
        _assert_training_recorded(tmpdir)
        tokenizer = AutoTokenizer.from_pretrained(os.path.join(tmpdir, "hf", "template-export", "step-1"))
        assert tokenizer.apply_chat_template([{"role": "user", "content": "hello"}], tokenize=False) == "user:hello;"


def test_train_lm_exact_continuation_preserves_optimizer_schedule_and_state(local_gpt2_tokenizer_path):
    with tempfile.TemporaryDirectory() as tmpdir:
        data_config, _ = tiny_corpus.construct_small_data_cache(tmpdir, tokenizer=local_gpt2_tokenizer_path)
        model_config = train_lm.LlamaConfig(
            num_layers=2,
            num_heads=2,
            num_kv_heads=2,
            max_seq_len=64,
            hidden_dim=32,
            attn_backend=None,
        )
        optimizer_config = AdamConfig(learning_rate=1e-3, warmup=1, decay=3)
        parent_checkpoints = os.path.join(tmpdir, "parent_checkpoints")
        fork_checkpoints = os.path.join(tmpdir, "fork_checkpoints")

        def config(
            output_path: str,
            checkpoint_path: str,
            *,
            initialize_from: str | None = None,
        ) -> train_lm.TrainLmConfig:
            return train_lm.TrainLmConfig(
                data=data_config,
                data_seed=0,
                model=model_config,
                optimizer=optimizer_config,
                optimizer_schedule_num_train_steps=5 if initialize_from is not None else None,
                trainer=train_lm.TrainerConfig(
                    num_train_steps=5,
                    train_batch_size=len(jax.devices()),
                    max_eval_batches=1,
                    seed=0,
                    tracker=JsonFileTrackerConfig(output_path=output_path),
                    checkpointer=CheckpointerConfig(
                        base_path=checkpoint_path,
                        append_run_id_to_base_path=False,
                        save_interval=None,
                        keep=[{"every": 2, "until": 2}, {"every": 4, "until": None}],
                    ),
                    load_checkpoint=False if initialize_from is not None else None,
                    initialize_from=initialize_from,
                    require_accelerator=False,
                    distributed=DistributedConfig(initialize_jax_distributed=False),
                ),
            )

        train_lm.main(config(os.path.join(tmpdir, "parent"), parent_checkpoints))
        source_checkpoint = os.path.join(parent_checkpoints, "step-2")
        train_lm.main(
            config(
                os.path.join(tmpdir, "fork"),
                fork_checkpoints,
                initialize_from=source_checkpoint,
            )
        )

        trainer_config = config(os.path.join(tmpdir, "template"), os.path.join(tmpdir, "unused"))
        _, _, model_key, training_key = jrandom.split(jrandom.PRNGKey(trainer_config.trainer.seed), 4)
        template = TrainerState.init(
            optimizer_config.build(5),
            model_config.build(Axis("vocab", len(data_config.the_tokenizer)), key=model_key),
            key=training_key,
            mp=trainer_config.trainer.mp,
        )
        mesh = trainer_config.trainer.device_mesh
        with trainer_config.trainer.use_device_mesh():
            parent_state = load_checkpoint(
                template,
                os.path.join(parent_checkpoints, "step-4"),
                axis_mapping=trainer_config.trainer.parameter_axis_mapping,
                mesh=mesh,
            )
            fork_state = load_checkpoint(
                template,
                os.path.join(fork_checkpoints, "step-4"),
                axis_mapping=trainer_config.trainer.parameter_axis_mapping,
                mesh=mesh,
            )
        assert int(parent_state.step) == int(fork_state.step) == 5
        for parent_leaf, fork_leaf in zip(_array_leaves(parent_state), _array_leaves(fork_state), strict=True):
            assert jnp.array_equal(parent_leaf, fork_leaf)


def test_optimizer_schedule_can_extend_past_execution_horizon():
    config = train_lm.TrainLmConfig(
        trainer=train_lm.TrainerConfig(num_train_steps=2400),
        optimizer_schedule_num_train_steps=3007,
    )

    assert train_lm._optimizer_schedule_steps(config) == 3007


def test_optimizer_schedule_cannot_end_before_execution():
    config = train_lm.TrainLmConfig(
        trainer=train_lm.TrainerConfig(num_train_steps=2400),
        optimizer_schedule_num_train_steps=2399,
    )

    with pytest.raises(ValueError, match="must be at least"):
        train_lm._optimizer_schedule_steps(config)


def test_minimum_initial_step_rejects_incomplete_restore() -> None:
    train_lm._validate_minimum_initial_step(initial_step=2400, minimum_initial_step=2400)

    with pytest.raises(ValueError, match="Initial trainer step 2399 is below required minimum 2400"):
        train_lm._validate_minimum_initial_step(initial_step=2399, minimum_initial_step=2400)


def test_train_lm_scratch_hf_model_uses_resolved_data_tokenizer(monkeypatch, local_gpt2_tokenizer_path):
    with tempfile.TemporaryDirectory() as tmpdir:
        data_config, _ = tiny_corpus.construct_small_data_cache(tmpdir, tokenizer=local_gpt2_tokenizer_path)

        def fail_remote_tokenizer_load(*args, **kwargs):
            raise AssertionError("scratch training must not load the model's remote reference tokenizer")

        monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", fail_remote_tokenizer_load)
        config = train_lm.TrainLmConfig(
            data=data_config,
            model=Qwen3Config(
                num_layers=2,
                num_heads=2,
                num_kv_heads=2,
                max_seq_len=64,
                hidden_dim=32,
                intermediate_dim=64,
                attn_backend=None,
            ),
            trainer=train_lm.TrainerConfig(
                num_train_steps=1,
                train_batch_size=len(jax.devices()),
                max_eval_batches=1,
                tracker=JsonFileTrackerConfig(output_path=tmpdir),
                checkpointer=CheckpointerConfig(base_path=os.path.join(tmpdir, "checkpoints")),
                require_accelerator=False,
                distributed=DistributedConfig(initialize_jax_distributed=False),
            ),
        )
        train_lm.main(config)
        _assert_training_recorded(tmpdir)


def test_train_lm_fp8(local_gpt2_tokenizer_path):
    with tempfile.TemporaryDirectory() as tmpdir:
        data_config, _ = tiny_corpus.construct_small_data_cache(tmpdir, tokenizer=local_gpt2_tokenizer_path)
        config = train_lm.TrainLmConfig(
            data=data_config,
            model=train_lm.LlamaConfig(
                reference_checkpoint=None,
                num_layers=2,
                num_heads=2,
                num_kv_heads=2,
                max_seq_len=64,
                hidden_dim=32,
                attn_backend=None,  # use default for platform
            ),
            trainer=train_lm.TrainerConfig(
                quantization=QuantizationConfig(fp8=True),
                num_train_steps=2,
                train_batch_size=len(jax.devices()),
                max_eval_batches=1,
                tracker=JsonFileTrackerConfig(output_path=tmpdir),
                checkpointer=CheckpointerConfig(base_path=os.path.join(tmpdir, "checkpoints")),
                require_accelerator=False,
                distributed=DistributedConfig(initialize_jax_distributed=False),
            ),
        )
        train_lm.main(config)
        _assert_training_recorded(tmpdir)


def test_train_lm_with_lora_adapter(local_gpt2_tokenizer_path):
    with tempfile.TemporaryDirectory() as tmpdir:
        data_config, _ = tiny_corpus.construct_small_data_cache(tmpdir, tokenizer=local_gpt2_tokenizer_path)
        config = train_lm.TrainLmConfig(
            data=data_config,
            model=train_lm.LlamaConfig(
                reference_checkpoint=None,
                num_layers=2,
                num_heads=2,
                num_kv_heads=2,
                max_seq_len=64,
                hidden_dim=32,
                attn_backend=None,
            ),
            trainer=train_lm.TrainerConfig(
                num_train_steps=2,
                train_batch_size=len(jax.devices()),
                max_eval_batches=1,
                tracker=JsonFileTrackerConfig(output_path=tmpdir),
                checkpointer=CheckpointerConfig(base_path=os.path.join(tmpdir, "checkpoints")),
                require_accelerator=False,
                distributed=DistributedConfig(initialize_jax_distributed=False),
            ),
            adapter=LoraAdaptorConfig(r=4),
        )
        train_lm.main(config)
        _assert_training_recorded(tmpdir)


def test_restore_lm_model_from_partial_checkpoint_recovers_base_model():
    config = train_lm.LlamaConfig(
        num_layers=1,
        num_heads=2,
        num_kv_heads=2,
        max_seq_len=16,
        hidden_dim=16,
        attn_backend=None,
    )
    Vocab = Axis("vocab", 32)
    base_key, wrong_base_key, adapter_key, wrong_adapter_key = jrandom.split(jrandom.PRNGKey(0), 4)

    adapter = LoraAdaptorConfig(r=4, a_init_mode="random")
    trained_model = adapter.apply(config.build(Vocab, key=base_key), key=adapter_key)
    wrong_resume_skeleton = adapter.apply(config.build(Vocab, key=wrong_base_key), key=wrong_adapter_key)
    correct_source_skeleton = adapter.apply(config.build(Vocab, key=base_key), key=wrong_adapter_key)
    trainable_filter = adapter.trainable_filter(trained_model)

    checkpointed_trainables = trainables_only(trained_model, trainable_filter)
    wrong_resumed_model = eqx.combine(checkpointed_trainables, wrong_resume_skeleton)
    restored_model = train_lm._restore_lm_model_from_partial_checkpoint(
        wrong_resumed_model,
        correct_source_skeleton,
        trainable_filter,
    )

    assert_trees_all_close(_array_leaves(restored_model), _array_leaves(trained_model))


def test_train_lm_direct_dataset():
    with tempfile.TemporaryDirectory() as tmpdir:
        vocab_size = 128
        seq_len = 64
        data = []
        for i in range(8):
            tokens = jnp.full((seq_len,), i % vocab_size, dtype=jnp.int32)
            data.append(GrugLmExample.causal(tokens))
        dataset = ListAsyncDataset(data)

        component = DirectDatasetComponent(datasets={"train": dataset})
        data_config = LmDataConfig(components={"direct": component}, vocab_size=vocab_size, tokenizer="passthrough")

        config = train_lm.TrainLmConfig(
            data=data_config,
            model=train_lm.LlamaConfig(
                reference_checkpoint=None,
                num_layers=2,
                num_heads=2,
                num_kv_heads=2,
                max_seq_len=seq_len,
                hidden_dim=32,
                attn_backend=None,
            ),
            trainer=train_lm.TrainerConfig(
                num_train_steps=2,
                train_batch_size=len(jax.devices()),
                max_eval_batches=1,
                tracker=JsonFileTrackerConfig(output_path=tmpdir),
                checkpointer=CheckpointerConfig(base_path=os.path.join(tmpdir, "checkpoints")),
                require_accelerator=False,
                distributed=DistributedConfig(initialize_jax_distributed=False),
            ),
        )
        train_lm.main(config)
        _assert_training_recorded(tmpdir)


@pytest.mark.multidevice
def test_train_lm_native_rounds_odd_vocab_for_tensor_parallelism_and_resumes(tmp_path):
    if len(jax.devices()) != 4:
        pytest.skip("Requires four devices for DP2/TP2 placement")

    vocab_size = 31
    seq_len = 16
    examples = [GrugLmExample.causal((jnp.arange(seq_len) + i) % vocab_size) for i in range(12)]
    component = DirectDatasetComponent(datasets={"train": ListAsyncDataset(examples)})
    config = train_lm.TrainLmConfig(
        data=LmDataConfig(components={"direct": component}, vocab_size=vocab_size, tokenizer="passthrough"),
        model=NativeLlamaLmConfig(
            hidden_dim=16,
            intermediate_dim=24,
            num_layers=1,
            num_heads=2,
            num_kv_heads=2,
            max_seq_len=seq_len,
            attn_backend=AttentionBackend.VANILLA,
        ),
        trainer=train_lm.TrainerConfig(
            id="native-odd-vocab",
            num_train_steps=1,
            train_batch_size=4,
            mesh=MeshConfig(axes={"data": 2, "model": 2}),
            tracker=JsonFileTrackerConfig(output_path=str(tmp_path)),
            checkpointer=CheckpointerConfig(base_path=str(tmp_path / "checkpoints"), append_run_id_to_base_path=False),
            require_accelerator=False,
            distributed=DistributedConfig(initialize_jax_distributed=False),
            log_dir=tmp_path / "logs",
        ),
    )
    train_lm.main(config)
    first = latest_checkpoint_path(tmp_path / "checkpoints")
    metadata = load_checkpoint_metadata(first)
    assert config.model.checkpoint_vocab_size(metadata) == 32
    assert len(config.data.the_tokenizer) == vocab_size

    resumed = dataclasses.replace(
        config,
        trainer=dataclasses.replace(
            config.trainer, num_train_steps=2, load_checkpoint=True, load_checkpoint_path=first
        ),
    )
    train_lm.main(resumed)
    latest = latest_checkpoint_path(tmp_path / "checkpoints")
    metadata_after_resume = load_checkpoint_metadata(latest)
    assert metadata_after_resume["step"] == metadata["step"] + 1
    assert config.model.checkpoint_vocab_size(metadata_after_resume) == 32
    _assert_training_recorded(str(tmp_path))

    eval_output = tmp_path / "evaluation"
    eval_lm.main(
        eval_lm.EvalLmConfig(
            checkpoint_path=latest,
            trainer=dataclasses.replace(
                resumed.trainer,
                tracker=JsonFileTrackerConfig(output_path=str(eval_output)),
                max_eval_batches=1,
            ),
            data=resumed.data,
            model=resumed.model,
            max_eval_length=seq_len,
            eval_on_train=True,
        )
    )
    metrics = json.loads((eval_output / "eval_results.json").read_text())
    assert math.isfinite(metrics["eval/loss"])


def _frozen_lm_config(tmpdir, data_config, *, out, seed, init_from=None, ckpt_base=None):
    """A tiny one-step ``TrainLmConfig`` with LR 0 (weights frozen) and a fixed data order.

    Freezing the weights (LR 0) and pinning ``data_seed`` makes the single logged ``train/loss`` a
    deterministic function of the initial model and the data alone — so two runs log the same loss
    iff they start from the same weights, regardless of the trainer ``seed`` that would otherwise
    change the random init.
    """
    # Always base the checkpointer under tmpdir (never the default relative "checkpoints/", which would
    # pollute the cwd). The step policy saves every step so the run leaves a discoverable checkpoint;
    # append_run_id_to_base_path=False keeps it at a stable <base>/step-0 address for init_from.
    checkpointer = CheckpointerConfig(
        base_path=ckpt_base or os.path.join(out, "ckpts"),
        save_interval=datetime.timedelta(minutes=30),
        keep=[dict(every=1)],
        append_run_id_to_base_path=False,
    )
    return train_lm.TrainLmConfig(
        data=data_config,
        model=train_lm.LlamaConfig(
            reference_checkpoint=None,
            num_layers=2,
            num_heads=2,
            num_kv_heads=2,
            max_seq_len=64,
            hidden_dim=32,
            attn_backend=None,
        ),
        optimizer=AdamConfig(learning_rate=0.0),
        data_seed=0,
        initialize_model_from_checkpoint_path=init_from,
        trainer=train_lm.TrainerConfig(
            num_train_steps=1,
            train_batch_size=len(jax.devices()),
            max_eval_batches=1,
            tracker=JsonFileTrackerConfig(output_path=out),
            require_accelerator=False,
            seed=seed,
            checkpointer=checkpointer,
            distributed=DistributedConfig(initialize_jax_distributed=False),
        ),
    )


def _logged_loss(output_path: str) -> float:
    with open(os.path.join(output_path, "eval_results.json")) as f:
        return json.load(f)["train/loss"]


def test_train_lm_token_weighted_accumulation_matches_full_batch(tmp_path):
    device_count = jax.device_count()
    tokens = jnp.arange(64, dtype=jnp.int32)
    # A last-position weight cannot supervise a next token, leaving the first microbatch fully masked.
    last_position_only = jnp.zeros_like(tokens, dtype=jnp.float32).at[-1].set(1.0)
    masked = GrugLmExample(tokens, last_position_only)
    # Two supervised microbatches with different total weight and different mean loss, so the batch
    # total cannot cancel against a single nonzero microbatch weight.
    lightly_supervised = GrugLmExample(tokens, jnp.where(tokens < 8, 0.25, 0.0))
    supervised = GrugLmExample(tokens, jnp.where(tokens < 8, 0.25, 1.0))
    examples = [masked, lightly_supervised, supervised]
    dataset = ListAsyncDataset([example for example in examples for _ in range(device_count)])
    component = DirectDatasetComponent(datasets={"train": dataset})
    data = LmDataConfig(components={"direct": component}, vocab_size=128, tokenizer="passthrough", shuffle=False)

    full_batch = str(tmp_path / "full_batch")
    microbatched = str(tmp_path / "microbatched")
    for output, parallelism, weighted in [(full_batch, len(examples), False), (microbatched, 1, True)]:
        config = _frozen_lm_config(str(tmp_path), data, out=output, seed=0)
        trainer = replace(
            config.trainer, train_batch_size=len(examples) * device_count, per_device_parallelism=parallelism
        )
        train_lm.main(replace(config, trainer=trainer, token_weighted_accumulation=weighted))

    assert _logged_loss(microbatched) == pytest.approx(_logged_loss(full_batch), abs=1e-4)


def test_train_lm_initialize_model_from_checkpoint(local_gpt2_tokenizer_path):
    """initialize_model_from_checkpoint_path restores the model weights (fresh optimizer, step 0).

    Run once from scratch (seed 0) saving a checkpoint, then again initializing weights-only from it
    with a different trainer seed. With LR 0 and a fixed data order, the second run logs the first
    run's loss iff the weights were actually loaded; a control run from scratch with the second seed
    logs a different loss, proving the assertion is sensitive to which weights the model started from.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        data_config, _ = tiny_corpus.construct_small_data_cache(tmpdir, tokenizer=local_gpt2_tokenizer_path)

        ref_base = os.path.join(tmpdir, "ref_ckpts")
        out_ref = os.path.join(tmpdir, "ref")
        train_lm.main(_frozen_lm_config(tmpdir, data_config, out=out_ref, seed=0, ckpt_base=ref_base))
        loss_ref = _logged_loss(out_ref)

        out_init = os.path.join(tmpdir, "init")
        train_lm.main(
            _frozen_lm_config(tmpdir, data_config, out=out_init, seed=999, init_from=latest_checkpoint_path(ref_base))
        )
        loss_init = _logged_loss(out_init)

        out_ctrl = os.path.join(tmpdir, "ctrl")
        train_lm.main(_frozen_lm_config(tmpdir, data_config, out=out_ctrl, seed=999))
        loss_ctrl = _logged_loss(out_ctrl)

        assert loss_init == pytest.approx(loss_ref, abs=1e-4), "weights were not restored from the checkpoint"
        assert abs(loss_ctrl - loss_ref) > 1e-4, "control run coincidentally matched; test is not sensitive"


def test_train_lm_rejects_multiple_init_sources(local_gpt2_tokenizer_path):
    """The three weight-init sources are mutually exclusive."""
    with tempfile.TemporaryDirectory() as tmpdir:
        data_config, _ = tiny_corpus.construct_small_data_cache(tmpdir, tokenizer=local_gpt2_tokenizer_path)
        config = train_lm.TrainLmConfig(
            data=data_config,
            model=train_lm.LlamaConfig(num_layers=2, num_heads=2, num_kv_heads=2, max_seq_len=64, hidden_dim=32),
            initialize_from_checkpoint_path="/some/full/checkpoint",
            initialize_model_from_checkpoint_path="/some/model/checkpoint",
            trainer=train_lm.TrainerConfig(
                num_train_steps=1,
                train_batch_size=len(jax.devices()),
                require_accelerator=False,
                distributed=DistributedConfig(initialize_jax_distributed=False),
            ),
        )
        with pytest.raises(ValueError, match="at most one of"):
            train_lm.main(config)


def test_train_lm_rejects_weights_only_init_with_trainer_initialize_from(local_gpt2_tokenizer_path):
    """trainer.initialize_from is a full-state resume; combined with the weights-only field it would
    restore step > 0 and silently skip the weights-only init, so reject the combination."""
    with tempfile.TemporaryDirectory() as tmpdir:
        data_config, _ = tiny_corpus.construct_small_data_cache(tmpdir, tokenizer=local_gpt2_tokenizer_path)
        config = train_lm.TrainLmConfig(
            data=data_config,
            model=train_lm.LlamaConfig(num_layers=2, num_heads=2, num_kv_heads=2, max_seq_len=64, hidden_dim=32),
            initialize_model_from_checkpoint_path="/some/model/checkpoint",
            trainer=train_lm.TrainerConfig(
                num_train_steps=1,
                train_batch_size=len(jax.devices()),
                initialize_from="/some/full/checkpoint",
                require_accelerator=False,
                distributed=DistributedConfig(initialize_jax_distributed=False),
            ),
        )
        with pytest.raises(ValueError, match="trainer.initialize_from"):
            train_lm.main(config)
