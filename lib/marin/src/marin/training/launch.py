# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import logging
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace

from fray.types import GpuConfig, ResourceConfig
from levanter.checkpoint import CheckpointerConfig
from levanter.infra import cli_helpers
from mergedeep import mergedeep
from rigging.filesystem.cluster_config import marin_temp_bucket
from rigging.filesystem.storage_path import prefix_join

from marin.training.run_environment import add_run_env_variables
from marin.training.training import DEFAULT_CHECKPOINTS_PATH, temporary_checkpoint_base_path

logger = logging.getLogger(__name__)


def _add_default_env_variables(env: dict, default_env: dict | None) -> dict:
    merged: Mapping = env
    if default_env is not None:
        merged = mergedeep.merge(deepcopy(default_env), env)

    # Task environment values are serialized as strings.
    return {str(k): str(v) for k, v in merged.items()}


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
    default_launch_config = cli_helpers.load_config()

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
