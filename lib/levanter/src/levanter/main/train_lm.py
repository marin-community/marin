# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import functools
import json
import logging
import os
from dataclasses import dataclass, field, replace
from typing import Any, Optional

import equinox as eqx
import haliax as hax
import jax
import jax.numpy as jnp
import jax.random as jrandom
import optax
from haliax import Axis
from haliax.partitioning import named_jit, round_axis_for_partitioning

import levanter
import levanter.analysis
import levanter.config
import levanter.tracker
import levanter.callbacks
import levanter.eval
import levanter.eval_harness
from levanter import callbacks
from levanter.callbacks._iris_status import iris_status_reporter
from levanter.callbacks.labeled_eval import LabeledLmEvalConfig, add_labeled_lm_eval_callbacks
from levanter.adaptor import AdaptorConfig, AdaptorExportConfig, NoAdaptorConfig
from levanter.callbacks.tensorstore_callbacks import install_tensorstore_metrics_hook_if_enabled
from levanter.checkpoint import latest_checkpoint_path, load_checkpoint
from levanter.compat.hf_checkpoints import HFCompatConfig, build_generation_config
from levanter.data.mixture import MixtureDataset
from levanter.data.text.datasets import LmDataConfig
from levanter.eval import TaggedEvaluator, eval_model, lm_eval_loss
from levanter.eval_audit import (
    EVAL_LOSS_METRIC,
    InitialEvalMatchConfig,
    evaluation_input_audit,
    initial_eval_match,
    write_evaluation_result,
)
from levanter.eval_harness import LmEvalHarnessConfig
from levanter.field_dtype_overrides import hf_load_dtype
from levanter.models.llama import LlamaConfig
from levanter.models.lm_model import LmConfig, LmExample, LmHeadModel, split_activations
from levanter.models.snowball import SnowballConfig, SnowballLMHeadModel
from levanter.models.snowball_sft import (
    SnowballSftConfig,
    reseed_snowball_head,
    snowball_batch_metrics,
    snowball_loss_with_dispatch_drops,
    snowball_update_transform,
)
from levanter.store.jagged_array import set_jagged_array_read_cache_bytes
from levanter.optim.config import AdamConfig, OptimizerConfig
from levanter.trainer import Trainer, TrainerConfig
from levanter.trainer_state import trainables_only
from levanter.training_control import TrainingDashboard
from levanter.utils.jax_utils import parameter_count
from rigging.filesystem.storage_path import StoragePath

logger = logging.getLogger(__name__)

INITIAL_EVAL_RAW_STAGE = "initial-eval-raw"
"""The pre-reseed gate's stage name; its match receipt is read back on the post-reseed stage."""
INITIAL_EVAL_STAGE = "initial-eval"


@dataclass
class TrainLmConfig:
    data: LmDataConfig = field(default_factory=LmDataConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    model: LmConfig = field(default_factory=LlamaConfig)
    train_seq_len: int | None = None
    optimizer: OptimizerConfig = field(default_factory=AdamConfig)

    # config related to continued pretraining
    initialize_from_hf: bool | str = False
    """if provided, this will override the model config in the config. if true, use the default hf checkpoint for this model class"""
    use_hf_model_config: bool = False  # if true, replace the model config with the hf config from the checkpoint
    pad_tokenizer_to_match_model: bool = False
    """If True, pad the tokenizer's vocab to match the model's vocab size by adding dummy tokens.
    Useful when the model checkpoint has a larger vocab than the tokenizer (e.g., Qwen models
    pad their vocab to be divisible by 4 for TPU efficiency)."""

    # TODO: atm we don't support loading from a checkpoint that has a different tokenizer. this is a bit annoying
    # TODO: atm you have to at least specify a levanter model config with the same type as the hf checkpoint

    z_loss_weight: float = 0.0
    global_gradient_clip: float | None = field(default=None, metadata={"fingerprint_omit_value": None})
    token_weighted_accumulation: bool = field(default=False, metadata={"fingerprint_omit_value": False})
    """Sum each microbatch's loss and normalize by the full batch's loss weight instead of averaging."""
    tensorstore_cache_bytes: int | None = field(default=None, metadata={"fingerprint_omit_value": None})
    """Per-process jagged-cache limit, applied before loading data or model weights."""
    snowball_sft: SnowballSftConfig | None = field(default=None, metadata={"fingerprint_omit_value": None})
    initial_eval_match: InitialEvalMatchConfig | None = field(default=None, metadata={"fingerprint_omit_value": None})

    hf_save_path: Optional[str] = None
    hf_upload: Optional[str] = None
    hf_save_steps: int = 10000
    hf_save_dtype: Optional[str] = None
    hf_save_chat_template: Optional[str] = None
    """Chat template embedded in the HF export's tokenizer instead of the tokenizer's own."""
    hf_generation_eos_token_ids: Optional[list[int]] = None
    hf_generation_config_defaults: dict[str, Any] | None = None

    adapter: AdaptorConfig = field(default_factory=NoAdaptorConfig)
    peft_save_path: Optional[str] = None
    peft_hf_upload: Optional[str] = None
    merged_hf_save_path: Optional[str] = None
    merged_hf_upload: Optional[str] = None

    data_seed: Optional[int] = None  # if provided, will override the data seed from the trainer
    initialize_from_checkpoint_path: Optional[str] = None
    """
    If provided, will initialize from this checkpoint, used for llama style ablation. This resets the data loader.
    Note that this differs from --trainer.initialize_from, which does not reset the data loader.
    """
    initialize_model_from_checkpoint_path: Optional[str] = None
    """
    If provided, initialize only the model weights from the ``model`` subtree of this native Levanter
    checkpoint, leaving a fresh optimizer state and step 0 (the same init as ``initialize_from_hf``, from a
    native checkpoint). Unlike ``initialize_from_checkpoint_path`` (a full-state restore) it never reads the
    checkpoint's optimizer state or step. The load is strict: every model leaf must be present. ``config.model``
    must be the architecture the checkpoint was saved with.
    """
    eval_harness: Optional[LmEvalHarnessConfig] = None
    eval_harness_steps: int = 10000
    labeled_eval: LabeledLmEvalConfig | None = None

    # TODO: really need to add callback framework
    log_entropy: bool = False


def _restore_lm_model_from_partial_checkpoint(
    checkpointed_model: LmHeadModel,
    source_model: LmHeadModel,
    trainable_filter,
) -> LmHeadModel:
    checkpointed_trainables = trainables_only(checkpointed_model, trainable_filter)
    return eqx.combine(checkpointed_trainables, source_model)


def preserve_hf_runtime_settings(reloaded: LmConfig, requested: LmConfig) -> LmConfig:
    """Reapply the requested Snowball runtime settings after an HF config reload.

    HF metadata supplies architecture fields. Keep the requested runtime settings,
    reference checkpoint, and tokenizer.
    """
    if not isinstance(requested, SnowballConfig):
        return reloaded
    if not isinstance(reloaded, SnowballConfig):
        raise ValueError("HF reload changed the Snowball model type")
    return replace(
        reloaded,
        router_dot_fp32=requested.router_dot_fp32,
        router_combine_fp32=requested.router_combine_fp32,
        attention_implementation=requested.attention_implementation,
        moe_implementation=requested.moe_implementation,
        moe_capacity_factor=requested.moe_capacity_factor,
        expert_weight_sharding=requested.expert_weight_sharding,
        fp32_activations=requested.fp32_activations,
        reference_checkpoint=requested.reference_checkpoint,
        tokenizer=requested.tokenizer,
    )


def check_initial_evaluation(
    model: LmHeadModel,
    gate: InitialEvalMatchConfig,
    trainer: Trainer,
    reference_path: str | None,
    output_root: StoragePath | None,
    stage: str,
) -> dict:
    """Compare audited initial loss, writing evidence when an output root is supplied.

    A ``None`` reference records the audited loss without gating on one. The post-reseed stage
    pairs its loss with the raw gate's receipt: it always records the intentional reseed shift,
    and the reference shift only when it gated on its own reference.
    """
    batch = trainer.config.EvalBatch
    evaluator = TaggedEvaluator(
        EvalBatch=batch,
        tagged_eval_sets=gate.data.tagged_eval_sets(model.Pos.resize(gate.sequence_length)),
        loss_fn=functools.partial(lm_eval_loss, EvalBatch=batch, mp=trainer.mp),
        tokenizer=gate.data.the_tokenizer,
        device_mesh=trainer.device_mesh,
        axis_mapping=trainer.compute_axis_mapping,
        max_examples_per_dataset=gate.max_examples_per_dataset,
    )
    metrics = eval_model(evaluator, model, prefix="eval")
    audit = evaluation_input_audit(evaluator, gate.special_token_ids)
    if output_root is not None:
        write_evaluation_result(str(output_root / f"{stage}-result.json"), metrics, audit)
    match: dict = {"initial_loss": metrics[EVAL_LOSS_METRIC], "audit": audit}
    if reference_path is not None:
        reference = json.loads(StoragePath(reference_path).read_text())
        match = initial_eval_match(reference, metrics, audit, gate.absolute_tolerance)
        match["reference_path"] = reference_path
    prefix = stage.replace("-", "_")
    logged = {f"{prefix}/loss": match["initial_loss"]}
    if "delta" in match:
        logged[f"{prefix}/delta"] = match["delta"]
    levanter.tracker.log(logged, step=0)
    if gate.pre_reseed_reference_path is not None and stage == INITIAL_EVAL_STAGE and output_root is not None:
        raw_match = json.loads((output_root / f"{INITIAL_EVAL_RAW_STAGE}-match.json").read_text())
        match["raw_match"] = raw_match
        match["raw_loss"] = raw_match["initial_loss"]
        match["post_reseed_loss"] = match["initial_loss"]
        match["intentional_reseed_delta"] = match["initial_loss"] - raw_match["initial_loss"]
        logged_deltas = {"initial_eval/intentional_reseed_delta": match["intentional_reseed_delta"]}
        if "reference_loss" in match:
            # Only a post-reseed stage that gated on its own reference can compare references.
            match["reference_reseed_delta"] = match["reference_loss"] - raw_match["reference_loss"]
            logged_deltas["initial_eval/reference_reseed_delta"] = match["reference_reseed_delta"]
        levanter.tracker.log(logged_deltas, step=0)
    if output_root is not None and jax.process_index() == 0:
        (output_root / f"{stage}-match.json").write_text(json.dumps(match, indent=2))
    return match


def _load_lm_model_from_configured_source(
    *,
    config: TrainLmConfig,
    converter,
    Vocab: Axis,
    model_key,
    adapter_key,
    parameter_axis_mapping,
    trainer: Trainer,
) -> LmHeadModel:
    if config.initialize_from_hf:
        assert converter is not None
        model = converter.load_pretrained(
            config.model.model_type,
            # main already resolved HF architecture and reapplied runtime-only settings.
            # Passing None here would reload a second time and discard those settings.
            config=config.model,
            axis_mapping=parameter_axis_mapping,
            dtype=hf_load_dtype(trainer.mp),
        )
        model = named_jit(trainer.mp.cast_to_param, parameter_axis_mapping)(model)
    elif (
        config.initialize_from_checkpoint_path is not None or config.initialize_model_from_checkpoint_path is not None
    ):
        # Both load the checkpoint's `model` subtree into an abstract template. They differ
        # only in how main() uses the loaded weights.
        source = config.initialize_from_checkpoint_path or config.initialize_model_from_checkpoint_path
        checkpoint_path = latest_checkpoint_path(source)
        model = eqx.filter_eval_shape(config.model.build, Vocab, key=model_key)
        model = load_checkpoint(model, checkpoint_path, subpath="model", axis_mapping=parameter_axis_mapping)
        model = hax.shard(model, parameter_axis_mapping)
        model = named_jit(trainer.mp.cast_to_param, parameter_axis_mapping)(model)
    else:
        model = config.model.build(Vocab, key=model_key)

    gate = config.initial_eval_match
    if gate is not None and gate.pre_reseed_reference_path is not None:
        check_initial_evaluation(
            model,
            gate,
            trainer,
            gate.pre_reseed_reference_path,
            StoragePath(config.hf_save_path).parent if config.hf_save_path is not None else None,
            INITIAL_EVAL_RAW_STAGE,
        )
    if config.snowball_sft is not None:
        model = reseed_snowball_head(model, config.snowball_sft)

    if not isinstance(config.adapter, NoAdaptorConfig):
        model = config.adapter.apply(model, key=adapter_key, axis_mapping=parameter_axis_mapping)

    return model


def main(config: TrainLmConfig):
    if config.tensorstore_cache_bytes is not None:
        set_jagged_array_read_cache_bytes(config.tensorstore_cache_bytes)
    if isinstance(config.model, SnowballConfig) and config.model.router_dot_fp32:
        if config.trainer.field_dtype_overrides.get("router_bias") != jnp.dtype("float32"):
            raise ValueError("FP32 router dot requires trainer.field_dtype_overrides to map router_bias to float32")
    tokenizer = config.data.the_tokenizer

    # The three weight-init sources are mutually exclusive: HF conversion, native full-state restore, and
    # native weights-only init.
    _init_sources = [
        config.initialize_from_hf,
        config.initialize_from_checkpoint_path is not None,
        config.initialize_model_from_checkpoint_path is not None,
    ]
    if sum(bool(s) for s in _init_sources) > 1:
        raise ValueError(
            "Specify at most one of initialize_from_hf, initialize_from_checkpoint_path, "
            "initialize_model_from_checkpoint_path."
        )
    # trainer.initialize_from is a full-state resume that restores step > 0, which would skip the
    # step-0 weights-only init below and silently use the resumed checkpoint instead. Reject the combo,
    # matching how initialize_from_hf rejects it.
    if config.initialize_model_from_checkpoint_path is not None and config.trainer.initialize_from is not None:
        raise ValueError("Cannot specify both initialize_model_from_checkpoint_path and trainer.initialize_from")

    # this is some unpleasant code to allow us to initialize from a hf checkpoint. If this is your first read through,
    # I recommend skipping it for now
    if config.initialize_from_hf:
        if config.trainer.initialize_from is not None:
            raise ValueError("Cannot specify both initialize_from_hf and initialize_from")

        assert isinstance(config.model, HFCompatConfig)
        converter = config.model.hf_checkpoint_converter()
        converter.warn_if_tokenizer_mismatch(tokenizer)

        if isinstance(config.initialize_from_hf, str):
            converter = converter.replaced(reference_checkpoint=config.initialize_from_hf, tokenizer=tokenizer)
        else:
            converter = converter.replaced(tokenizer=tokenizer)

        if config.pad_tokenizer_to_match_model:
            converter = converter.with_tokenizer_padded_to_match_model()

        if config.use_hf_model_config:
            # TODO: log diff of old and new config
            # NB: gross mutability
            config.model = preserve_hf_runtime_settings(
                converter.config_from_hf_config(converter.default_hf_config),
                config.model,
            )
    elif isinstance(config.model, HFCompatConfig):
        converter = config.model.hf_checkpoint_converter()
        converter = converter.replaced(tokenizer=tokenizer)
        if config.pad_tokenizer_to_match_model:
            converter = converter.with_tokenizer_padded_to_match_model()
    else:
        converter = None

    levanter.trainer.initialize(config)
    optimizer = config.optimizer.build(config.trainer.num_train_steps)
    if config.global_gradient_clip is not None:
        optimizer = optax.chain(optax.clip_by_global_norm(config.global_gradient_clip), optimizer)
    if config.snowball_sft is not None:
        if not isinstance(config.model, SnowballConfig):
            raise ValueError("Snowball SFT controls require a Snowball model")
        optimizer = optax.chain(optimizer, snowball_update_transform(config.snowball_sft))
    reduction = hax.sum if config.token_weighted_accumulation else hax.mean

    def loss_function(model: LmHeadModel, example: LmExample, *, key=None):
        if config.snowball_sft is not None and config.snowball_sft.record_dispatch_counts:
            if not isinstance(model, SnowballLMHeadModel):
                raise ValueError("Dispatch counts require a Snowball model")
            loss, metrics = snowball_loss_with_dispatch_drops(
                model, example, z_loss_weight=config.z_loss_weight, reduction=reduction
            )
        else:
            loss, metrics = model.next_token_loss_and_metrics(
                example, key=key, logsumexp_weight=config.z_loss_weight, reduction=reduction
            )
        if config.snowball_sft is not None:
            metrics.update(snowball_batch_metrics(example))
        return loss, metrics

    def loss_weight(example: LmExample, *, key=None):
        del key
        return hax.sum(example.loss_weight).scalar()

    # Using the trainer as a context manager does 3 things:
    # 1. Sets the device mesh
    # 2. Sets the axis mapping (for fsdp)
    # 3. Sets the global metrics tracker
    with (
        Trainer(
            config.trainer,
            optimizer,
            loss_function,
            loss_weight_fn=loss_weight if config.token_weighted_accumulation else None,
        ) as trainer,
        TrainingDashboard(config, trainer.request_checkpoint, config.trainer.id or "unknown"),
    ):
        # randomness in jax is tightly controlled by "keys" which are the states of the random number generators
        # this makes deterministic training pretty easy
        seed = config.trainer.seed
        data_key, loader_key, model_key, training_key = jrandom.split(jrandom.PRNGKey(seed), 4)

        if config.data_seed is not None:
            logger.info(f"Overriding data seed with {config.data_seed}")
            data_key = jrandom.PRNGKey(config.data_seed)

        # We have two axis_mappings: one for storing the model and optimizer states, and one for compute
        # This allows Zero-3-style parameter sharding, where we shard the parameters and optimizer state across the mesh
        compute_axis_mapping = trainer.compute_axis_mapping
        parameter_axis_mapping = trainer.parameter_axis_mapping

        # some axes we need
        EvalBatch = config.trainer.EvalBatch
        model_max_seq_len = config.model.max_seq_len
        train_length = config.train_seq_len
        if train_length is None:
            train_length = model_max_seq_len

        if train_length <= 0:
            raise ValueError(f"train_length must be positive, got {train_length}")

        if train_length > model_max_seq_len:
            raise ValueError(f"train_length ({train_length}) cannot exceed model max_seq_len ({model_max_seq_len}).")

        if train_length != model_max_seq_len:
            logger.info(f"Training with sequence length {train_length} (model supports {model_max_seq_len}).")

        Pos = config.model.max_Pos.resize(train_length)

        # to do partitioning, our dimensions have to be divisible by the size of the physical axes they're mapped to
        # For most things, we just insist you specify the config right, but tokenizers often have strange numbers of
        # tokens: gpt-2 has 50257, for example. So we round up.
        vocab_size = len(tokenizer)
        Vocab = round_axis_for_partitioning(Axis("vocab", vocab_size), parameter_axis_mapping)
        if vocab_size != Vocab.size:
            logger.info(f"Rounding vocab size from {vocab_size} to {Vocab.size} for partitioning")

        # Get the training dataset
        train_dataset = config.data.train_set(
            Pos,
            config.trainer.batch_schedule,
            key=data_key,
        )
        install_tensorstore_metrics_hook_if_enabled(trainer)

        # Get the tagged evaluation datasets
        tagged_eval_datasets = [] if config.trainer.max_eval_batches == 0 else config.data.tagged_eval_sets(Pos)

        adapter_key = jrandom.fold_in(model_key, ord("a"))
        load_source_model = functools.partial(
            _load_lm_model_from_configured_source,
            config=config,
            converter=converter,
            Vocab=Vocab,
            model_key=model_key,
            adapter_key=adapter_key,
            parameter_axis_mapping=parameter_axis_mapping,
            trainer=trainer,
        )
        _, resuming = trainer.checkpoint_load_plan()
        weight_source = config.initialize_from_hf or config.initialize_model_from_checkpoint_path is not None
        if weight_source and not resuming:
            logger.info("Initializing trainer state directly from pretrained weights")
            initial_model = load_source_model()
            state = trainer.initial_state(
                training_key,
                model=initial_model,
                is_trainable=config.adapter.trainable_filter(initial_model),
            )
        elif isinstance(config.adapter, NoAdaptorConfig):
            state = trainer.initial_state(training_key, model_init=lambda: config.model.build(Vocab, key=model_key))
        else:
            initial_model = config.adapter.apply(
                config.model.build(Vocab, key=model_key),
                key=adapter_key,
                axis_mapping=parameter_axis_mapping,
            )
            state = trainer.initial_state(
                training_key,
                model=initial_model,
                is_trainable=config.adapter.trainable_filter(initial_model),
            )

        if not resuming and config.initialize_from_checkpoint_path is not None:
            checkpoint_path = latest_checkpoint_path(config.initialize_from_checkpoint_path)
            state = load_checkpoint(state, checkpoint_path)
            # reset to step 0, we're just initializing weights here
            state = dataclasses.replace(state, step=jnp.array(0))

        if resuming and not isinstance(config.adapter, NoAdaptorConfig):
            logger.info(
                "Adapter checkpoints only store trainable weights. Reconstructing the base LM model from the "
                "configured source before overlaying resumed adapter parameters."
            )
            source_model = load_source_model()
            state = dataclasses.replace(
                state,
                model=_restore_lm_model_from_partial_checkpoint(
                    state.model,
                    source_model,
                    config.adapter.trainable_filter(source_model),
                ),
            )

        levanter.tracker.log_summary({"parameter_count": parameter_count(state.model)})
        if config.initial_eval_match is not None and not resuming:
            gate = config.initial_eval_match
            check_initial_evaluation(
                state.eval_model,
                gate,
                trainer,
                gate.reference_path,
                StoragePath(config.hf_save_path).parent if config.hf_save_path is not None else None,
                INITIAL_EVAL_STAGE,
            )

        max_eval_examples_per_ds = config.trainer.max_eval_batches
        if max_eval_examples_per_ds is not None:
            max_eval_examples_per_ds *= config.trainer.eval_batch_size

        if len(tagged_eval_datasets) == 0:
            logger.warning("No evaluation datasets provided.")
        else:
            # Write eval metrics to the same directory as checkpoints
            checkpoint_path = None
            if config.trainer.checkpointer is not None:
                checkpoint_path = config.trainer.checkpointer.expanded_path(trainer.run_id)

            cb = levanter.eval.cb_tagged_lm_evaluate(
                EvalBatch,
                tagged_eval_datasets,
                tokenizer,
                trainer.device_mesh,
                compute_axis_mapping,
                max_eval_examples_per_ds,
                mp=trainer.mp,
                checkpoint_path=checkpoint_path,
            )
            trainer.add_hook(cb, every=config.trainer.steps_per_eval)

        if config.labeled_eval is not None:
            add_labeled_lm_eval_callbacks(
                trainer,
                labeled_eval_config=config.labeled_eval,
                data_config=config.data,
                trainer_config=config.trainer,
                EvalBatch=EvalBatch,
                Pos=Pos,
                tokenizer=tokenizer,
                device_mesh=trainer.device_mesh,
                axis_mapping=compute_axis_mapping,
                max_eval_examples_per_dataset=max_eval_examples_per_ds,
            )

        flops_per_token = config.model.flops_per_token(vocab_size, Pos.size)
        flops_per_example = 3 * flops_per_token * Pos.size if flops_per_token is not None else None
        trainer.add_hook(
            callbacks.log_performance_stats(Pos.size, trainer.config.batch_schedule, flops_per_example), every=1
        )
        trainer.add_hook(
            iris_status_reporter(
                Pos.size, trainer.config.batch_schedule, trainer.config.num_train_steps, flops_per_example
            ),
            every=10,
        )

        if isinstance(train_dataset, MixtureDataset):
            trainer.add_hook(
                callbacks.mixture_weight_logging_hook(trainer.config.batch_schedule, train_dataset), every=1
            )

        config.adapter.install_export_hooks(
            trainer=trainer,
            converter=converter,
            tokenizer=tokenizer,
            export=AdaptorExportConfig(
                hf_save_path=config.hf_save_path,
                hf_upload=config.hf_upload,
                hf_save_steps=config.hf_save_steps,
                hf_save_dtype=config.hf_save_dtype,
                generation_config=build_generation_config(tokenizer, config.hf_generation_eos_token_ids),
                generation_config_defaults=config.hf_generation_config_defaults,
                chat_template=config.hf_save_chat_template,
                peft_save_path=config.peft_save_path,
                peft_hf_upload=config.peft_hf_upload,
                merged_hf_save_path=config.merged_hf_save_path,
                merged_hf_upload=config.merged_hf_upload,
            ),
        )

        if config.eval_harness is not None:
            eval_harness = config.eval_harness
            trainer.add_hook(
                levanter.eval_harness.lm_eval_harness(
                    eval_harness, tokenizer, EvalBatch, compute_axis_mapping, trainer.mp
                ),
                every=config.eval_harness_steps,
            )

        @named_jit(axis_resources=compute_axis_mapping)
        def compute_logits(model: LmHeadModel, example: LmExample):
            model = trainer.mp.cast_to_compute(model)
            activations, _ = split_activations(
                model.activations(example.tokens, key=None, attn_mask=example.attn_mask)
            )
            head = model.get_lm_head()
            logits = hax.dot(activations, head, axis=model.Embed)
            return logits

        if config.log_entropy:
            for name, dataset in config.data.validation_sets(Pos).items():
                trainer.add_hook(
                    levanter.analysis.cb_compute_entropies(
                        compute_logits,
                        Vocab,
                        dataset,
                        prefix=os.path.join("analysis", name) if name else "analysis",
                        batch_size=EvalBatch.size,
                        mapping=compute_axis_mapping,
                    ),
                    every=config.trainer.steps_per_eval,
                )

        train_loader = trainer.data_loader(train_dataset)
        if state.step > 0:
            logger.info(f"Resuming training from step {state.step}")
            train_loader = train_loader.iter_from_step(state.step)
        else:
            train_loader = train_loader.iter_from_step(0)

        ## OK, actually run training!
        trainer.train(state, train_loader)

    # This isn't necessary except when Levanter is run in a subprocess (as happens under Iris/Fray)
    trainer.tracker.finish()


if __name__ == "__main__":
    levanter.config.main(main)()
