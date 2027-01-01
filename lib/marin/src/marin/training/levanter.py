# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import importlib
import logging
import os
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
from typing import TypeVar, cast

from draccus.utils import DataclassInstance
from fray.types import CpuConfig, GpuConfig, ResourceConfig, TpuConfig
from levanter.adaptor import NoAdaptorConfig
from levanter.checkpoint import CheckpointerConfig
from levanter.main.train_dpo import TrainDpoConfig
from levanter.main.train_lm import TrainLmConfig
from mergedeep import mergedeep
from rigging.filesystem.cluster_config import (
    check_gcs_paths_same_region,
    marin_temp_bucket,
)
from rigging.filesystem.storage_path import prefix_join

from marin.inference.generation_config import MARIN_GENERATION_CONFIG_DEFAULTS
from marin.training.run_environment import add_run_env_variables
from marin.training.training import (
    DEFAULT_CHECKPOINTS_PATH,
    DEFAULT_HF_CHECKPOINTS_PATH,
    TrainLmOnPodConfig,
    checkpoint_resume_paths,
    temporary_checkpoint_base_path,
)

logger = logging.getLogger(__name__)

TrainConfigT = TypeVar("TrainConfigT")


def _cli_helpers_module():
    return importlib.import_module("levanter.infra.cli_helpers")


def resolve_checkpointer_output_path(checkpointer: CheckpointerConfig, output_path: str) -> CheckpointerConfig:
    """Point ``checkpointer`` at ``output_path``: rolling checkpoints under ``<output_path>/checkpoints``
    and time-policy (temporary) checkpoints in configured scratch storage keyed by ``output_path``.

    ``append_run_id_to_base_path`` is ``False`` because ``output_path`` already encodes the run's
    identity, so a run id suffix would double it up. Every other checkpointer field is preserved.
    """
    return replace(
        checkpointer,
        base_path=prefix_join(output_path, DEFAULT_CHECKPOINTS_PATH),
        temporary_base_path=temporary_checkpoint_base_path(output_path),
        append_run_id_to_base_path=False,
    )


def apply_output_path(train_config: TrainConfigT, output_path: str) -> TrainConfigT:
    """Set every run-scoped path on ``train_config`` from ``output_path``.

    Points the checkpointer at ``output_path``, sets ``hf_save_path`` to ``<output_path>/hf``, and applies
    Marin's generation defaults when LM or DPO callers did not provide their own.
    Adapter LM/DPO exports PEFT rather than a merged HF model, so for those the merged ``hf_save_path``
    is cleared and ``peft_save_path`` takes the HF location.
    """
    load_checkpoint_path = train_config.trainer.load_checkpoint_path
    if load_checkpoint_path is None:
        load_checkpoint_path = checkpoint_resume_paths(output_path)
    config = replace(  # type: ignore[bad-specialization]
        train_config,
        trainer=replace(
            train_config.trainer,
            checkpointer=resolve_checkpointer_output_path(train_config.trainer.checkpointer, output_path),
            load_checkpoint_path=load_checkpoint_path,
        ),
        hf_save_path=prefix_join(output_path, DEFAULT_HF_CHECKPOINTS_PATH),
    )

    if isinstance(config, (TrainDpoConfig, TrainLmConfig)) and config.hf_generation_config_defaults is None:
        config = replace(config, hf_generation_config_defaults=dict(MARIN_GENERATION_CONFIG_DEFAULTS))

    if isinstance(config, (TrainDpoConfig, TrainLmConfig)) and not isinstance(config.adapter, NoAdaptorConfig):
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
        run_id = _cli_helpers_module().default_run_id()
        logger.warning("Run ID not set. Using default: %s", run_id)
    updated = replace(train_config, trainer=replace(train_config.trainer, id=run_id))  # type: ignore[bad-specialization]
    return updated, run_id


def _maybe_override_auto_build_caches(config: TrainConfigT, auto_build: bool) -> TrainConfigT:
    data = config.data
    if data.auto_build_caches != auto_build:
        logger.info("Overriding auto_build_caches to %s", auto_build)
        data = dataclasses.replace(cast(DataclassInstance, data), auto_build_caches=auto_build)
        config = cast(TrainConfigT, replace(cast(DataclassInstance, config), data=data))
    return config


def _normalize_jax_compilation_cache_dir(path: str) -> str:
    """Normalize cache dir to a form accepted by JAX's compilation cache.

    JAX's ``LRUCache`` delegates I/O to ``etils.epath.Path`` which supports
    local paths, ``gs://`` (via gcsfs), and ``s3://`` (via s3fs/fsspec).
    The only scheme that causes problems is ``file://`` which raises during
    initialization.
    """
    if path.startswith("file://"):
        return path.removeprefix("file://")
    return path


def _disable_xla_autotune_subcache(env: dict) -> None:
    """Disable XLA's per-fusion autotune sub-cache for remote compilation caches.

    JAX automatically places XLA sub-caches (autotune, kernel cache) as
    subdirectories of the compilation cache dir.  The autotune cache uses
    XLA's C++ ``tsl::Env`` which only supports local paths, so it cannot follow
    the compilation cache onto ``gs://`` or ``s3://``.

    This covers backends that never reach Iris's JAX init, which applies the
    same guard and redirects the autotune cache to node-local disk.
    """
    cache_dir = env.get("JAX_COMPILATION_CACHE_DIR", "")
    if "://" not in cache_dir:
        return
    if "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES" in env:
        return
    env["JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES"] = "none"
    logger.info("XLA sub-caches disabled (compilation cache is remote: %s)", cache_dir)


# XLA disables the NCCL collective watchdog by default (-1). A positive value
# makes XLA abort the communicators and raise TimeoutError once a collective is
# stuck that long, so a hung collective becomes a process crash Iris can retry
# instead of a silent mesh-wide hang.
GPU_NCCL_TERMINATION_TIMEOUT_FLAG = "xla_gpu_nccl_termination_timeout_seconds"
# Counts only time spent inside a collective, so it does not fire during compile
# or data loading. Set above the longest legitimate collective (cross-rank skew on
# a cold start, checkpoint/eval barriers). Override per run via XLA_FLAGS.
DEFAULT_GPU_NCCL_TERMINATION_TIMEOUT = 600
TENSORSTORE_CURL_LOW_SPEED_TIME_ENV = "TENSORSTORE_CURL_LOW_SPEED_TIME_SECONDS"
TENSORSTORE_CURL_LOW_SPEED_LIMIT_ENV = "TENSORSTORE_CURL_LOW_SPEED_LIMIT_BYTES"
DEFAULT_TENSORSTORE_CURL_LOW_SPEED_TIME = "60"
# TensorStore passes this decimal bytes-per-second value directly to libcurl: 1 Mbit/s.
DEFAULT_TENSORSTORE_CURL_LOW_SPEED_LIMIT = "125000"


def _add_gpu_collective_watchdog_env(env: dict[str, str]) -> None:
    """Set the NCCL collective-watchdog timeout in ``env`` (in place).

    Defers to an explicit termination timeout already in ``XLA_FLAGS``.
    """
    xla_flags = env.get("XLA_FLAGS", "")
    if GPU_NCCL_TERMINATION_TIMEOUT_FLAG not in xla_flags:
        flag = f"--{GPU_NCCL_TERMINATION_TIMEOUT_FLAG}={DEFAULT_GPU_NCCL_TERMINATION_TIMEOUT}"
        env["XLA_FLAGS"] = f"{xla_flags} {flag}".strip()


def resolve_training_env(
    base_env: dict[str, str] | None,
    resources: ResourceConfig,
) -> dict[str, str]:
    """Build the training-side environment dict.

    Combines the base env from the user (typically ``train_config.env_vars``)
    with hardware-specific defaults from ``levanter.infra.cli_helpers``, run
    metadata (GIT_COMMIT, FERRY_DATE, etc. via ``add_run_env_variables``), a
    JAX compilation cache pointing at ``marin_temp_bucket``, a TensorStore
    stalled-request watchdog, and a guard against XLA's autotune subcache when
    the cache lives on remote storage.
    """
    default_launch_config = _cli_helpers_module().load_config()

    env = _add_default_env_variables(
        base_env or {},
        default_launch_config.env_for_accel(resources.device.variant),
    )
    env = add_run_env_variables(env)

    if isinstance(resources.device, GpuConfig):
        _add_gpu_collective_watchdog_env(env)

    # TensorStore's S3 retry policy only activates after curl reports an error. Without this
    # watchdog, a dead connection has no request deadline and can remain in flight until the
    # operating system times it out.
    env.setdefault(TENSORSTORE_CURL_LOW_SPEED_TIME_ENV, DEFAULT_TENSORSTORE_CURL_LOW_SPEED_TIME)
    env.setdefault(TENSORSTORE_CURL_LOW_SPEED_LIMIT_ENV, DEFAULT_TENSORSTORE_CURL_LOW_SPEED_LIMIT)

    if "JAX_COMPILATION_CACHE_DIR" not in env:
        env["JAX_COMPILATION_CACHE_DIR"] = _normalize_jax_compilation_cache_dir(
            marin_temp_bucket(ttl_days=30, prefix="compilation-cache")
        )
        logger.info("JAX compilation cache: %s", env["JAX_COMPILATION_CACHE_DIR"])
    _disable_xla_autotune_subcache(env)

    return env


def _prepare_training_run(
    config: TrainLmOnPodConfig,
) -> tuple[TrainLmOnPodConfig, object, dict[str, str]]:
    """Prepare the LM training config and environment for Levanter.

    Returns the updated pod config, the ready-to-use train config, and the
    environment dict that callers should merge into ``os.environ`` before
    invoking the Levanter main.
    """
    train_config = config.train_config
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
        train_config = replace(cast(DataclassInstance, train_config), trainer=trainer)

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

    model_config = train_config.model
    logger.info(
        "Model config: type=%s seq_len=%d hidden=%d batch=%s device=%s",
        type(model_config).__name__,
        model_config.max_seq_len,
        model_config.Embed.size,
        train_config.trainer.train_batch_size,
        config.resources.device,
    )

    _apply_env_to_process(env)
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


def _add_default_env_variables(env: dict, default_env: dict | None) -> dict:
    merged: Mapping = env
    if default_env is not None:
        merged = mergedeep.merge(deepcopy(default_env), env)

    # Task environment values are serialized as strings.
    return {str(k): str(v) for k, v in merged.items()}
