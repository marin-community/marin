# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import functools
import json
import logging
import os
import posixpath
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any, Optional

import equinox as eqx
import fsspec
import haliax as hax
import jax.numpy as jnp
import jax.random as jrandom
from haliax import Axis
from haliax.partitioning import named_jit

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
from levanter.checkpoint import latest_checkpoint_path, load_checkpoint, resolve_checkpoint
from levanter.compat.hf_checkpoints import HFCompatConfig, build_generation_config
from levanter.data.mixture import MixtureDataset
from levanter.data.text.datasets import LmDataConfig
from levanter.data.text.examples import GrugLmExample
from levanter.eval_harness import LmEvalHarnessConfig
from levanter.field_dtype_overrides import hf_load_dtype
from levanter.models.llama import LlamaConfig
from levanter.main.model_init import prepare_model_init_context
from levanter.model_loading import load_hf_checkpoint, load_levanter_checkpoint
from jax.sharding import PartitionSpec as P
from levanter.models.lm_model import ArrayLmLoss, LmConfig, LmExample, LmHeadModel, ModelPlacement, split_activations
from levanter.models.loss import next_token_loss_weight
from levanter.models.snowball import SnowballConfig
from levanter.optim.config import AdamConfig, OptimizerConfig
from levanter.trainer import ExplicitTrainingLayout, Trainer, TrainerConfig
from levanter.trainer_state import trainables_only
from levanter.training_control import TrainingDashboard
from levanter.utils.jax_utils import parameter_count
from levanter.utils.types import LossAux

logger = logging.getLogger(__name__)


def _write_initial_state_evidence(
    path: str,
    *,
    checkpoint_search_paths: list[str],
    run_id: str,
    state_step: int,
) -> None:
    """Persist the initialized trainer step for an operational recovery audit."""
    expected = {
        "checkpoint_search_paths": checkpoint_search_paths,
        "run_id": run_id,
        "state_step": state_step,
    }
    evidence = {**expected, "written_at": datetime.now(UTC).isoformat()}
    payload = (json.dumps(evidence, sort_keys=True) + "\n").encode()
    fs, plain_path = fsspec.core.url_to_fs(path)
    parent = posixpath.dirname(plain_path)
    if parent:
        fs.makedirs(parent, exist_ok=True)
    try:
        with fs.open(plain_path, "xb") as handle:
            handle.write(payload)
    except FileExistsError as error:
        with fs.open(plain_path, "rb") as handle:
            existing = json.load(handle)
            if {key: existing.get(key) for key in expected} != expected or not existing.get("written_at"):
                raise RuntimeError(f"Initial-state evidence path is already claimed: {path}") from error
        return
    with fs.open(plain_path, "rb") as handle:
        if handle.read() != payload:
            raise RuntimeError(f"Initial-state evidence did not persist exactly: {path}")


@dataclass
class TrainLmConfig:
    data: LmDataConfig = field(default_factory=LmDataConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    model: LmConfig = field(default_factory=LlamaConfig)
    train_seq_len: int | None = None
    optimizer: OptimizerConfig = field(default_factory=AdamConfig)
    optimizer_schedule_num_train_steps: int | None = None
    """Build the optimizer schedule for this horizon while allowing a shorter exact-state continuation."""
    initial_state_evidence_path: str | None = None
    """Optional create-only JSON evidence for the trainer state after checkpoint initialization."""
    minimum_initial_step: int | None = None
    """Fail before training if checkpoint restoration starts before this completed-update count."""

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
    token_weighted_accumulation: bool = field(default=False, metadata={"fingerprint_omit_value": False})
    """Weight each microbatch by its loss-weighted token count when accumulating gradients, so the step
    optimizes the token-weighted mean over the full batch. By default each microbatch counts equally.
    Use this with next-token objectives. Auxiliary losses such as MoE router loss are also scaled
    by the supervised-token weight."""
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


def _validate_minimum_initial_step(initial_step: int, minimum_initial_step: int | None) -> None:
    if minimum_initial_step is not None and initial_step < minimum_initial_step:
        raise ValueError(f"Initial trainer step {initial_step} is below required minimum {minimum_initial_step}")


def _optimizer_schedule_steps(config: TrainLmConfig) -> int:
    schedule_steps = config.optimizer_schedule_num_train_steps
    if schedule_steps is None:
        return config.trainer.num_train_steps
    if schedule_steps < config.trainer.num_train_steps:
        raise ValueError(
            "optimizer_schedule_num_train_steps must be at least trainer.num_train_steps, got "
            f"{schedule_steps} < {config.trainer.num_train_steps}"
        )
    return schedule_steps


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
        fp32_activations=requested.fp32_activations,
        reference_checkpoint=requested.reference_checkpoint,
        tokenizer=requested.tokenizer,
    )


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
    if config.model.owns_parameter_placement:
        if config.initialize_from_hf:
            assert converter is not None
            model = load_hf_checkpoint(
                config.model,
                str(converter.reference_checkpoint),
                axis_mapping=parameter_axis_mapping,
                tokenizer=converter.tokenizer,
                compute_dtype=hf_load_dtype(trainer.mp),
            )
        else:
            assert config.initialize_model_from_checkpoint_path is not None
            model = load_levanter_checkpoint(
                config.model,
                config.initialize_model_from_checkpoint_path,
                Vocab=Vocab,
                axis_mapping=parameter_axis_mapping,
                key=model_key,
            )
        return trainer.mp.cast_to_param(model)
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

    if not isinstance(config.adapter, NoAdaptorConfig):
        model = config.adapter.apply(model, key=adapter_key, axis_mapping=parameter_axis_mapping)

    return model


def main(config: TrainLmConfig):
    explicit = config.model.owns_parameter_placement
    explicit_layout = None
    if explicit:
        if config.trainer.quantization is not None or not isinstance(config.adapter, NoAdaptorConfig):
            raise ValueError("llama_native currently supports unquantized models without adapters")
        if config.pad_tokenizer_to_match_model:
            raise ValueError("llama_native requires an unchanged tokenizer")
        if any(
            (
                config.hf_save_path,
                config.hf_upload,
                config.peft_save_path,
                config.peft_hf_upload,
                config.merged_hf_save_path,
                config.merged_hf_upload,
            )
        ):
            raise ValueError("llama_native HF export is not yet supported by this entrypoint")
        if config.log_entropy or config.eval_harness is not None:
            raise ValueError("llama_native optional entropy/harness callbacks are not yet supported")
        config = dataclasses.replace(
            config,
            trainer=dataclasses.replace(
                config.trainer, use_explicit_mesh_axes=config.model.requires_explicit_mesh_axes
            ),
        )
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

    if config.initialize_from_hf and config.trainer.initialize_from is not None:
        raise ValueError("Cannot specify both initialize_from_hf and initialize_from")

    # this is some unpleasant code to allow us to initialize from a hf checkpoint. If this is your first read through,
    # I recommend skipping it for now
    if explicit:
        context = prepare_model_init_context(
            config.model,
            tokenizer=tokenizer,
            initialize_from_hf=config.initialize_from_hf,
            use_hf_model_config=config.use_hf_model_config,
        )
        config = dataclasses.replace(config, model=context.model)
        converter = context.converter
    elif config.initialize_from_hf:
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
        converter = config.model.hf_checkpoint_converter_for_source(None, tokenizer)
        if config.pad_tokenizer_to_match_model:
            converter = converter.with_tokenizer_padded_to_match_model()
    else:
        converter = None

    levanter.trainer.initialize(config)
    placement = ModelPlacement(
        config.trainer.parameter_axis_mapping, config.trainer.compute_axis_mapping, config.trainer.batch_axis_name
    )
    if explicit:
        explicit_layout = ExplicitTrainingLayout(config.trainer.device_mesh, P(placement.batch_axes, None))
    optimizer = config.optimizer.build(_optimizer_schedule_steps(config))

    def loss_function(model: LmHeadModel, example: LmExample | GrugLmExample, *, key=None):
        if isinstance(example, GrugLmExample):
            assert isinstance(model, ArrayLmLoss)
            loss = model.raw_loss(example, key=key, logsumexp_weight=config.z_loss_weight)
            if config.token_weighted_accumulation:
                return loss, LossAux({}, jnp.sum(example.loss_weight[:, :-1], dtype=loss.dtype))
            return loss, {}
        loss, metrics = model.next_token_loss_and_metrics(example, key=key, logsumexp_weight=config.z_loss_weight)
        if config.token_weighted_accumulation:
            Pos = example.tokens.resolve_axis(model.Pos.name)
            weights = next_token_loss_weight(Pos, example.loss_weight).broadcast_to(example.tokens.axes)
            return loss, LossAux(metrics, hax.sum(weights.astype(loss.dtype)).scalar())
        return loss, metrics

    # Using the trainer as a context manager does 3 things:
    # 1. Sets the device mesh
    # 2. Sets the axis mapping (for fsdp)
    # 3. Sets the global metrics tracker
    with (
        Trainer(
            config.trainer,
            optimizer,
            loss_function,
            layout=explicit_layout,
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

        if explicit:
            compute_axis_mapping = placement.evaluation_mapping(trainer.device_mesh)
            parameter_axis_mapping = {}
        else:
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
        Vocab = config.model.vocab_axis_for_mesh(Axis("vocab", vocab_size), placement)
        if vocab_size != Vocab.size:
            logger.info(f"Rounding vocab size from {vocab_size} to {Vocab.size} for partitioning")

        checkpoint = trainer.checkpoint_to_load
        if explicit:
            if checkpoint is not None:
                Vocab = config.model.checkpoint_vocab(Vocab, checkpoint.metadata)
            elif config.initialize_from_checkpoint_path is not None:
                source = resolve_checkpoint(config.initialize_from_checkpoint_path)
                Vocab = config.model.checkpoint_vocab(Vocab, source.metadata)
                config = replace(config, initialize_from_checkpoint_path=source.path)

        # Get the training dataset
        build_train = config.data.train_mixture if explicit else config.data.train_set
        train_dataset = build_train(
            Pos,
            config.trainer.batch_schedule,
            key=data_key,
        )
        install_tensorstore_metrics_hook_if_enabled(trainer)

        # Get the tagged evaluation datasets
        tagged_eval_datasets = config.data.raw_tagged_eval_sets(Pos) if explicit else config.data.tagged_eval_sets(Pos)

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
        resuming = checkpoint is not None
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
            state = trainer.initial_state(
                training_key,
                model_init=lambda: config.model.build(Vocab, key=model_key),
            )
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
            state = load_checkpoint(state, checkpoint_path, **({"mesh": trainer.device_mesh} if explicit else {}))
            # reset to step 0, we're just initializing weights here
            state = dataclasses.replace(state, step=jnp.array(0))

        _validate_minimum_initial_step(int(state.step), config.minimum_initial_step)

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

        if config.initial_state_evidence_path is not None:
            _write_initial_state_evidence(
                config.initial_state_evidence_path,
                checkpoint_search_paths=trainer.checkpoint_search_paths,
                run_id=trainer.run_id,
                state_step=int(state.step),
            )

        levanter.tracker.log_summary({"parameter_count": parameter_count(state.model)})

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
            if os.environ.get("LEVANTER_SKIP_EVAL_HARNESS"):
                logger.info("Skipping lm-eval harness (LEVANTER_SKIP_EVAL_HARNESS is set)")
            else:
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
