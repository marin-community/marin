# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import importlib
import logging
import os
from dataclasses import replace
from typing import TypeVar, cast

from draccus.utils import DataclassInstance
from fray.types import CpuConfig, ResourceConfig, TpuConfig
from levanter.infra import cli_helpers
from levanter.main.train_native_lm import TrainNativeLmConfig, train_native_lm
from rigging.filesystem.cluster_config import check_gcs_paths_same_region
from rigging.filesystem.storage_path import prefix_join

from marin.inference.generation_config import MARIN_GENERATION_CONFIG_DEFAULTS
from marin.training.launch import resolve_checkpointer_output_path, resolve_training_env
from marin.training.training import (
    DEFAULT_HF_CHECKPOINTS_PATH,
    TrainLmOnPodConfig,
    checkpoint_resume_paths,
)

logger = logging.getLogger(__name__)

TrainConfigT = TypeVar("TrainConfigT", bound=DataclassInstance)


def apply_output_path(train_config: TrainConfigT, output_path: str) -> TrainConfigT:
    """Set every run-scoped path on ``train_config`` from ``output_path``.

    All runs save Levanter checkpoints under ``output_path``. Named LM and DPO runs
    also export to ``<output_path>/hf`` with Marin's generation defaults unless overridden.
    Adapter LM/DPO exports PEFT rather than a merged HF model, so for those the merged ``hf_save_path``
    is cleared and ``peft_save_path`` takes the HF location.
    """
    load_checkpoint_path = train_config.trainer.load_checkpoint_path
    if load_checkpoint_path is None:
        load_checkpoint_path = checkpoint_resume_paths(output_path)
    config = replace(
        train_config,
        trainer=replace(
            train_config.trainer,
            checkpointer=resolve_checkpointer_output_path(train_config.trainer.checkpointer, output_path),
            load_checkpoint_path=load_checkpoint_path,
        ),
    )
    if isinstance(config, TrainNativeLmConfig):
        return config

    from levanter.adaptor import NoAdaptorConfig  # noqa: PLC0415 - named LM and DPO export

    config = replace(config, hf_save_path=prefix_join(output_path, DEFAULT_HF_CHECKPOINTS_PATH))
    if config.hf_generation_config_defaults is None:
        config = replace(config, hf_generation_config_defaults=dict(MARIN_GENERATION_CONFIG_DEFAULTS))

    if not isinstance(config.adapter, NoAdaptorConfig):
        peft_save_path = config.peft_save_path
        if peft_save_path is None and config.hf_save_steps is not None:
            peft_save_path = config.hf_save_path
        config = replace(config, hf_save_path=None, peft_save_path=peft_save_path)

    return config


def _resolve_run_id(
    train_config: TrainConfigT, *, output_path: str | None, env_run_id: str | None
) -> tuple[TrainConfigT, str]:
    """Pick a stable run id and stamp it into ``train_config.trainer.id``.

    A stable id is required so a run resumes into the same W&B run and checkpoint directory after
    preemption. Priority: ``trainer.id`` already set by the caller, then ``env_run_id`` (from
    ``env_vars["RUN_ID"]``), then the ``RUN_ID`` environment variable, then ``basename(output_path)``,
    and finally a random UID as a last resort.
    """
    run_id = train_config.trainer.id or env_run_id or os.environ.get("RUN_ID")
    if run_id is None and output_path is not None:
        run_id = os.path.basename(output_path.rstrip("/"))
        logger.info("Imputing run ID from output path: %s", run_id)
    if not run_id:
        run_id = cli_helpers.default_run_id()
        logger.warning("Run ID not set. Using default: %s", run_id)
    updated = replace(train_config, trainer=replace(train_config.trainer, id=run_id))
    return updated, run_id


def _maybe_override_auto_build_caches(config: TrainConfigT, auto_build: bool) -> TrainConfigT:
    data = config.data
    if data.auto_build_caches != auto_build:
        logger.info("Overriding auto_build_caches to %s", auto_build)
        data = dataclasses.replace(cast(DataclassInstance, data), auto_build_caches=auto_build)
        config = replace(config, data=data)
    return config


def _prepare_training_run(
    config: TrainLmOnPodConfig,
) -> tuple[TrainLmOnPodConfig, object, dict[str, str]]:
    """Prepare the LM training config and environment for Levanter.

    Returns the updated pod config, the ready-to-use train config, and the
    environment dict that callers should merge into ``os.environ`` before
    invoking the Levanter main.
    """
    train_config = cast(DataclassInstance, config.train_config)
    if config.output_path is not None:
        logger.info(f"Using output path: {config.output_path}")
        train_config = apply_output_path(train_config, config.output_path)

    train_config, run_id = _resolve_run_id(
        train_config,
        output_path=config.output_path,
        env_run_id=(config.env_vars or {}).get("RUN_ID"),
    )
    logger.info(f"Using run ID: {run_id}")
    config = replace(config, train_config=train_config)

    env = resolve_training_env(config.env_vars, config.resources)

    train_config = _maybe_override_auto_build_caches(train_config, config.auto_build_caches)

    # disable accelerator requirement when running without GPU/TPU resources
    if config.resources.device.kind == "cpu":
        trainer = replace(train_config.trainer, require_accelerator=False)
        train_config = replace(train_config, trainer=trainer)

    if not isinstance(config.resources.device, CpuConfig):
        doublecheck_paths(config)

    return config, train_config, env


def _apply_env_to_process(env: dict[str, str]) -> None:
    """Apply training env vars to ``os.environ`` so Levanter's main reads them.

    Uses ``setdefault`` so ambient env (set by Iris from the parent
    JobRequest) wins on conflict; only missing keys are filled in.
    """
    for key, value in env.items():
        os.environ.setdefault(key, value)


def run_levanter_train_lm(config: TrainLmOnPodConfig):
    """Run the Levanter LM training main function in the current process.

    Expects the following env vars (in the process env or ``config.env_vars``):

    - WANDB_API_KEY: The API key for Weights and Biases.
    - RUN_ID: (Optional) The run ID for this training run. Will default to a random UID if not set.
    - GIT_COMMIT: (Optional) The git commit hash of the current codebase. Will attempt to fetch it if not set.

    This function makes a number of changes to the config and ensures a few things are set:
    - The run ID is set, or sets a default if not.
    - WANDB_API_KEY is set.
    - It checks that configured GCS paths are in the same region as the VM (except train/validation source URLs).
    """
    config, train_config, env = _prepare_training_run(config)

    _apply_env_to_process(env)
    if isinstance(train_config, TrainNativeLmConfig):
        train_native_lm(train_config)
        return

    model_config = train_config.model
    logger.info(
        "Model config: type=%s seq_len=%d hidden=%d batch=%s device=%s",
        type(model_config).__name__,
        model_config.max_seq_len,
        model_config.Embed.size,
        train_config.trainer.train_batch_size,
        config.resources.device,
    )

    importlib.import_module("levanter.main.train_lm").main(train_config)


def check_train_config_paths(train_config: object, resources: ResourceConfig) -> None:
    """Check that all GCS paths in ``train_config`` are in the same region as the VM.

    Skips the check if ``resources.device`` is a CPU (local paths are always OK
    on CPU workers, and there is no region to match against).

    Args:
        train_config: The inner Levanter train config (e.g. ``TrainLmConfig``).
        resources: The resource config used for the training job.
    """
    if isinstance(resources.device, CpuConfig):
        return
    local_ok = not isinstance(resources.device, TpuConfig)
    check_gcs_paths_same_region(train_config, local_ok=local_ok)


def doublecheck_paths(config: TrainLmOnPodConfig) -> TrainLmOnPodConfig:
    """Check GCS path regions for a full ``TrainLmOnPodConfig``.

    Delegates to ``check_train_config_paths`` after extracting the inner config
    and resource config. Returns the config unchanged (for easy chaining).
    """
    check_train_config_paths(config.train_config, config.resources)
    return config
