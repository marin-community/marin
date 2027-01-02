# Copyright The Levanter Authors
# SPDX-License-Identifier: Apache-2.0

"""Training and validation shared by the array and named LM entry points."""

import logging

import levanter.eval
import levanter.tracker
from levanter import callbacks
from levanter.callbacks._iris_status import iris_status_reporter
from levanter.callbacks.labeled_eval import LabeledLmEvalConfig, add_labeled_lm_eval_callbacks
from levanter.data.dataset import AsyncDataset
from levanter.data.mixture import MixtureDataset
from levanter.data.text.datasets import LmDataConfig
from levanter.data.text.examples import LmExample
from levanter.trainer import Trainer
from levanter.trainer_state import TrainerState
from levanter.utils.jax_utils import parameter_count

logger = logging.getLogger(__name__)


def add_lm_hooks(
    trainer: Trainer,
    state: TrainerState,
    train_dataset: AsyncDataset[LmExample],
    data: LmDataConfig,
    seq_len: int,
    *,
    flops_per_token: float | None,
    labeled_eval: LabeledLmEvalConfig | None = None,
) -> None:
    """Register validation, mixture, and performance reporting for LM training."""
    tokenizer = data.the_tokenizer
    tagged_eval_datasets = data.tagged_eval_sets(seq_len)
    levanter.tracker.log_summary({"parameter_count": parameter_count(state.model)})

    max_eval_examples_per_ds = trainer.config.max_eval_batches
    if max_eval_examples_per_ds is not None:
        max_eval_examples_per_ds *= trainer.config.eval_batch_size

    if len(tagged_eval_datasets) == 0:
        logger.warning("No evaluation datasets provided.")
    else:
        # Write eval metrics to the same directory as checkpoints
        checkpoint_path = None
        if trainer.config.checkpointer is not None:
            checkpoint_path = trainer.config.checkpointer.expanded_path(trainer.run_id)

        cb = levanter.eval.cb_tagged_lm_evaluate(
            trainer.eval_batch_size,
            tagged_eval_datasets,
            batch_sharding=trainer.layout.batch_sharding,
            tokenizer=tokenizer,
            max_examples_per_dataset=max_eval_examples_per_ds,
            mp=trainer.mp,
            checkpoint_path=checkpoint_path,
        )
        trainer.add_eval_callback(cb, every=trainer.config.steps_per_eval)

    if labeled_eval is not None:
        add_labeled_lm_eval_callbacks(
            trainer,
            labeled_eval_config=labeled_eval,
            data_config=data,
            seq_len=seq_len,
            tokenizer=tokenizer,
            max_eval_examples_per_dataset=max_eval_examples_per_ds,
        )

    flops_per_example = 3 * flops_per_token * seq_len if flops_per_token is not None else None
    trainer.add_hook(
        callbacks.log_performance_stats(seq_len, trainer.config.batch_schedule, flops_per_example), every=1
    )
    trainer.add_hook(
        iris_status_reporter(
            seq_len, trainer.config.batch_schedule, trainer.config.num_train_steps, flops_per_example
        ),
        every=10,
    )

    if isinstance(train_dataset, MixtureDataset):
        trainer.add_hook(callbacks.mixture_weight_logging_hook(trainer.config.batch_schedule, train_dataset), every=1)


def train_from_step(trainer: Trainer, state: TrainerState, train_dataset: AsyncDataset[LmExample]) -> None:
    """Start the loader at the restored step so a resumed run consumes the next batch."""
    if state.step > 0:
        logger.info(f"Resuming training from step {state.step}")
    trainer.train(state, trainer.data_loader(train_dataset).iter_from_step(state.step))
